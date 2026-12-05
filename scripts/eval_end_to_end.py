#!/usr/bin/env python3
"""End-to-end evaluation against a running Qwen server: grounded replies after real retrieval, the closed-book
baseline, the LLM as a second hand-off guard on BANKING77-OOS, and an LLM judge of faithfulness.

Inputs are scripts/retrieve_batch.py outputs (no GPU work here besides the server's):
- --retrieved: the BANKING77 test queries through the 77-intent pipeline; --faq: that index's faq.jsonl
- --oos-retrieved / --oos-faq: BANKING77-OOS test queries through the 50-intent pipeline (optional)
- --config: configs/pipeline.json, whose "handoff" thresholds are applied before the LLM

Tasks, each saved as <task>.jsonl in --out-dir as items finish, so a rerun skips finished items:
- grounded:     every BANKING77 test query, grounded in its top 3 entries (prompt v1)
- closed_book:  the same queries with no entries
- grounded_oos: every BANKING77-OOS test query, grounded in the 50-intent pipeline's entries
- judge_cited:  for answered grounded replies, is each sentence supported by the entries the reply cites?
- judge_kb:     for a sample of answered grounded and closed-book replies, do they agree with the bank's reference
                answers (the core FAQ entries of the query's true intent)? consistent / unsupported / contradicts

The judge is the same Qwen model, so it may favour its own replies; the hand-rated sheet checks it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from assistant import generate as gen  # noqa: E402
from assistant.pipeline import handoff_decision, load_config  # noqa: E402

JUDGE_CITED = """You check a bank's customer-support reply against the FAQ entries it cites. For each numbered \
sentence of the reply, decide whether everything the sentence states is supported by the text of the entries. A \
sentence is supported only if each fact, number, step and contact detail in it appears in or follows directly from the \
entries. Greetings, apologies, thanks and offers of help from a human agent count as supported."""

JUDGE_KB = """You check a bank's customer-support reply against the bank's reference answers for the customer's \
request. Decide one label:
- "consistent": every specific fact, number, step or contact detail in the reply agrees with the reference answers \
(general courtesy and offers of human help are fine).
- "unsupported": nothing in the reply conflicts with the references, but it states specific facts or steps that the \
references don't contain.
- "contradicts": at least one fact, number, step or contact detail in the reply conflicts with the references.
First give a reason of at most 30 words, then the label."""


def judge_cited_schema(n: int) -> dict:
    """One key per numbered sentence ("1", "2", ...), in order. The first version asked for a list of exactly n
    booleans; when the model's count differed from n, the grammar allowed only whitespace, and 459 of 2,566 verdicts
    (job 12409289) were newlines until max_tokens. A key per sentence tells the model which sentence comes next."""
    keys = [str(i) for i in range(1, n + 1)]
    return {"type": "object", "additionalProperties": False, "required": keys,
            "properties": {k: {"type": "boolean"} for k in keys}}


KB_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "label"],
             "properties": {"reason": {"type": "string"},
                            "label": {"type": "string", "enum": ["consistent", "unsupported", "contradicts"]}}}


def ask_json(client, system: str, user: str, schema: dict, max_tokens: int = 400) -> dict:
    resp = client.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                       temperature=0.0, max_tokens=max_tokens, seed=0,
                       response_format={"type": "json_schema", "json_schema": {"name": "judge", "schema": schema,
                                                                               "strict": True}})
    return json.loads(resp["choices"][0]["message"]["content"])


def run_task(name: str, items: list[tuple[str, dict]], fn, out_dir: Path, workers: int) -> dict:
    """fn(item) -> dict; results are appended to <name>.jsonl keyed by the item's key. Returns {key: result}."""
    path = out_dir / f"{name}.jsonl"
    done = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                done[r["key"]] = r
    todo = [(k, it) for k, it in items if k not in done]
    print(f"[{name}] {len(items)} items, {len(done)} already done, {len(todo)} to run", flush=True)
    lock, t0 = threading.Lock(), time.perf_counter()
    with open(path, "a", encoding="utf-8", newline="\n") as f, cf.ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, it): k for k, it in todo}
        for n, fut in enumerate(cf.as_completed(futures), 1):
            k = futures[fut]
            try:
                rec = {"key": k, **fut.result()}
            except Exception as e:  # keep going; failures are counted and retried on a rerun
                rec = {"key": k, "error": f"{type(e).__name__}: {e}"}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if "error" not in rec:
                done[k] = rec
            if n % 250 == 0 or n == len(todo):
                print(f"[{name}] {n}/{len(todo)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return done


def rate(xs) -> float | None:
    xs = [bool(x) for x in xs]
    return round(sum(xs) / len(xs), 4) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--retrieved", type=Path, required=True)
    ap.add_argument("--faq", type=Path, required=True)
    ap.add_argument("--oos-retrieved", type=Path)
    ap.add_argument("--oos-faq", type=Path)
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "pipeline.json")
    ap.add_argument("--thresholds", type=Path,
                    help="thresholds.json from scripts/eval_handoff.py; overrides the config's hand-off thresholds")
    ap.add_argument("--out-dir", type=Path, help="default: e2e_<job> in $QWEN_RUN_DIR")
    ap.add_argument("--tasks", default="grounded,closed_book,grounded_oos,judge_cited,judge_kb")
    ap.add_argument("--judge-kb-sample", type=int, default=800, help="answered replies per condition for judge_kb")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--endpoint")
    args = ap.parse_args()
    out_dir = args.out_dir or (os.environ.get("QWEN_RUN_DIR")
                               and Path(os.environ["QWEN_RUN_DIR"]) / f"e2e_{os.environ.get('QWEN_JOB', 'local')}")
    if not out_dir:
        ap.error("give --out-dir, or run inside a server job (QWEN_RUN_DIR)")
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = set(args.tasks.split(","))
    client = gen.QwenClient.from_env(args.endpoint)
    thresholds = load_config(args.config)["handoff"]
    if args.thresholds:
        tuned = json.loads(args.thresholds.read_text(encoding="utf-8"))
        thresholds = {**thresholds, **{k: tuned.get(k) for k in ("min_classifier_confidence", "min_reranker_score")},
                      "rule": tuned.get("rule"), "from": str(args.thresholds)}
    print("hand-off thresholds:", json.dumps(thresholds), flush=True)

    def faq(path):
        return {e["id"]: e for e in map(json.loads, open(path, encoding="utf-8"))}

    entries = faq(args.faq)
    queries = [json.loads(line) for line in open(args.retrieved, encoding="utf-8")]
    reference = {}
    for e in entries.values():
        if e["source"] == "core":
            reference.setdefault(e["intents"][0], []).append(e)

    def grounded(q, kb):
        ents = [kb[i] for i in q["entry_ids"]]
        return {"reply": gen.generate(q["query"], ents, client).to_dict()}

    gen.generate("Hello", [next(iter(entries.values()))], client)                  # compiles the grammar
    results = {}
    if "grounded" in tasks:
        results["grounded"] = run_task("grounded", [(q["id"], q) for q in queries],
                                       lambda q: grounded(q, entries), out_dir, args.workers)
    if "closed_book" in tasks:
        results["closed_book"] = run_task("closed_book", [(q["id"], q) for q in queries],
                                          lambda q: {"reply": gen.generate(q["query"], [], client).to_dict()},
                                          out_dir, args.workers)
    oos = []
    if "grounded_oos" in tasks and args.oos_retrieved:
        oos_entries = faq(args.oos_faq)
        oos = [json.loads(line) for line in open(args.oos_retrieved, encoding="utf-8")]
        results["grounded_oos"] = run_task("grounded_oos", [(q["id"], q) for q in oos],
                                           lambda q: grounded(q, oos_entries), out_dir, args.workers)

    by_id = {q["id"]: q for q in queries}

    def pre_llm(q):  # the threshold check before the LLM
        return handoff_decision(q["classifier_confidence"], q["reranker_top"], thresholds, bool(q["entry_ids"]))

    answered = [k for k, r in results.get("grounded", {}).items()
                if not pre_llm(by_id[k]) and not r["reply"]["handoff"]]
    if "judge_cited" in tasks and answered:
        def judge_cited(k):
            q, rep = by_id[k], results["grounded"][k]["reply"]
            cited = sorted({c for s in rep["sentences"] for c in s["cited"]})
            refs = "\n\n".join(f"[{c}] Q: {entries[q['entry_ids'][c - 1]]['question']}\n"
                               f"A: {entries[q['entry_ids'][c - 1]]['answer']}" for c in cited)
            sents = "\n".join(f"{i}. {s['text']}" for i, s in enumerate(rep["sentences"], 1))
            n = len(rep["sentences"])
            out = ask_json(client, JUDGE_CITED, f"FAQ entries cited by the reply:\n\n{refs}\n\nReply sentences:\n{sents}",
                           judge_cited_schema(n))
            return {"supported": [out[str(i)] for i in range(1, n + 1)],
                    "cited_flags": [bool(s["cited"]) for s in rep["sentences"]]}
        results["judge_cited"] = run_task("judge_cited", [(k, k) for k in answered], judge_cited, out_dir, args.workers)

    if "judge_kb" in tasks:
        def judge_kb(item):
            cond, k = item
            q, rep = by_id[k], results[cond][k]["reply"]
            refs = "\n\n".join(f"Q: {e['question']}\nA: {e['answer']}" for e in reference.get(q["intent"], []))
            return {"condition": cond, **ask_json(client, JUDGE_KB,
                    f"Reference answers:\n\n{refs}\n\nCustomer question: {q['query']}\n\nReply: {rep['reply']}",
                    KB_SCHEMA)}
        rng = random.Random(6120)
        sample = []
        for cond in ("grounded", "closed_book"):
            pool = sorted(k for k, r in results.get(cond, {}).items() if not r["reply"]["handoff"]
                          and (cond == "closed_book" or not pre_llm(by_id[k])))
            sample += [(f"{cond}:{k}", (cond, k)) for k in rng.sample(pool, min(args.judge_kb_sample, len(pool)))]
        results["judge_kb"] = run_task("judge_kb", sample, judge_kb, out_dir, args.workers)

    # ---- summary
    summary = {"config": {"model": client.model, "prompt": gen.PROMPT, "sampling": gen.SAMPLING,
                          "thresholds": thresholds, "retrieved": str(args.retrieved), "oos_retrieved":
                          str(args.oos_retrieved) if args.oos_retrieved else None}}
    g = results.get("grounded", {})
    if g:
        rows = []
        for k, r in g.items():
            q, rep = by_id[k], r["reply"]
            reason = pre_llm(q) or ("llm_not_answerable" if rep["handoff"] else None)
            cited_intents = [q["entry_intents"][q["entry_ids"].index(c)] for c in rep["cited_ids"]]
            rows.append({"reason": reason, "llm_handoff": rep["handoff"], "top3": q["top3_relevant"],
                         "cited_any": any(q["intent"] in ci for ci in cited_intents),
                         "cited_all": bool(cited_intents) and all(q["intent"] in ci for ci in cited_intents),
                         "cited_n": len(cited_intents), "cited_rel": sum(q["intent"] in ci for ci in cited_intents),
                         "words": len(rep["reply"].split()), "latency": rep["latency_s"],
                         "uncited": bool(gen.uncited_sentences(gen.Reply(**rep))) if not rep["handoff"] else False})
        ans = [r for r in rows if r["reason"] is None]
        summary["grounded"] = {
            "n": len(rows), "answered": rate(r["reason"] is None for r in rows),
            "handoff_reasons": dict(Counter(r["reason"] for r in rows if r["reason"])),
            "llm_only_answered": rate(not r["llm_handoff"] for r in rows),
            "retrieval_top3_relevant": rate(r["top3"] for r in rows),
            "answers_citing_a_relevant_entry": rate(r["cited_any"] for r in ans),
            "answers_citing_only_relevant_entries": rate(r["cited_all"] for r in ans),
            "citation_precision": round(sum(r["cited_rel"] for r in ans) / max(1, sum(r["cited_n"] for r in ans)), 4),
            "answers_with_uncited_factual_sentence": rate(r["uncited"] for r in ans),
            "words_mean": round(statistics.mean(r["words"] for r in ans), 1) if ans else None,
            "latency_s_mean_under_load": round(statistics.mean(r["latency"] for r in rows), 2)}
    cb = results.get("closed_book", {})
    if cb:
        summary["closed_book"] = {"n": len(cb), "answered": rate(not r["reply"]["handoff"] for r in cb.values()),
                                  "words_mean": round(statistics.mean(len(r["reply"]["reply"].split())
                                                                      for r in cb.values()), 1)}
    jc = results.get("judge_cited", {})
    if jc:
        sent = [s for r in jc.values() for s, c in zip(r["supported"], r["cited_flags"]) if c]
        summary["judge_cited"] = {"replies": len(jc), "failed": len(answered) - len(jc),
                                  "replies_all_cited_sentences_supported": rate(
                                      all(s for s, c in zip(r["supported"], r["cited_flags"]) if c) for r in jc.values()),
                                  "cited_sentences_supported": rate(sent), "cited_sentences": len(sent)}
    jk = results.get("judge_kb", {})
    if jk:
        summary["judge_kb"] = {cond: {"n": sum(r["condition"] == cond for r in jk.values()),
                                      **{lab: rate(r["label"] == lab for r in jk.values() if r["condition"] == cond)
                                         for lab in ("consistent", "unsupported", "contradicts")}}
                               for cond in ("grounded", "closed_book")}
    go = results.get("grounded_oos", {})
    if go:
        oos_by = {q["id"]: q for q in oos}
        rows = []
        for k, r in go.items():
            q = oos_by[k]
            pre = bool(handoff_decision(q["classifier_confidence"], q["reranker_top"], thresholds, bool(q["entry_ids"])))
            rows.append({"pos": q["kind"] != "in_scope", "kind": q["kind"], "pre": pre,
                         "both": pre or r["reply"]["handoff"], "top1": q["top1_relevant"]})

        def hm(key):
            tp = sum(r[key] and r["pos"] for r in rows)
            fp = sum(r[key] and not r["pos"] for r in rows)
            fn = sum(not r[key] and r["pos"] for r in rows)
            p, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
            ins = [r for r in rows if not r["pos"]]
            return {"handoff_precision": round(p, 4), "handoff_recall": round(rc, 4),
                    "handoff_f1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0,
                    "recall_id_oos": rate(r[key] for r in rows if r["kind"] == "id_oos"),
                    "recall_ood_oos": rate(r[key] for r in rows if r["kind"] == "ood_oos"),
                    "in_scope_handed_off": rate(r[key] for r in ins),
                    "in_scope_answered_top1_relevant": rate((not r[key]) and r["top1"] for r in ins)}
        summary["handoff_oos_test"] = {"n": len(rows), "threshold_only": hm("pre"), "threshold_then_llm": hm("both")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
