#!/usr/bin/env python3
"""Batch evaluation of grounded reply generation on the test set from scripts/build_gen_testset.py.

Runs every item through assistant.generate against a running Qwen server and reports, per condition:

- gold: how often the model answers, cites the gold entry, and cites only the gold entry; how often an answer has a
  sentence that looks factual but cites nothing, or cites an entry on a courtesy sentence; gold citation by the gold
  entry's position (position bias) and by intent.
- no_gold: how often it hands off, by intent; when it answers anyway, which entries' intents it cited.
- closed_book: how often it answers, and how long the replies are.
- all: failed requests, unusable outputs (bad JSON, truncated), entry numbers written in the text, latency, tokens;
  for screened prompts (v3), answers handed off because no entry was on topic, and answers citing an entry the model
  didn't list as on topic.

"Answers" are replies that aren't handed off (`Reply.handoff`), which is what the pipeline acts on.

Writes replies.jsonl (every item with its reply), summary.json, and handrate.csv: 30 answered items with the entries'
text for rating by hand, 20 gold items (faithfulness, helpfulness) and 10 no_gold items (are near-miss answers still
acceptable?), spread evenly over the intents. The sample is drawn in a fixed order of items, so runs with different
prompts mostly sample the same items. Needs pandas (the rag env) for the entries.

    # on Explorer, as a batch job (starts Qwen, runs this, stops); results in /scratch/$USER/cs6120/run/gen_eval_<job>/
    RUN_CMD='python scripts/eval_generation.py' bash slurm/submit_qwen.sh h200 run
    # results in gen_eval_<job>_<items file>_<prompt>/, for example gen_eval_12254638_items_v1/
    # against a running server, e.g. through the SSH tunnel, on the first 30 items:
    python scripts/eval_generation.py --limit 30 --out-dir results/try
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from assistant import generate as gen  # noqa: E402
from assistant.faq import bitext_entries  # noqa: E402


def rate(flags) -> float | None:
    flags = [bool(x) for x in flags]
    return round(sum(flags) / len(flags), 3) if flags else None


COURTESY = tuple(w for w in gen.COURTESY if w != "agent")   # "contact an agent at ..." can be a fact from an entry


def summarize(recs: list[dict], wall: float) -> dict:
    ok = [r for r in recs if "error" not in r]
    by = defaultdict(list)
    for r in ok:
        by[r["condition"]].append(r)
    lat = sorted(r["latency_s"] for r in ok)
    out = {"all": {
        "items": len(recs), "failed_requests": len(recs) - len(ok),
        "unusable": sum(any(p.startswith(("bad_json", "finish_reason")) for p in r["problems"]) for r in ok),
        "entry_numbers_in_text": sum(any(p.startswith("marker_out_of_range") for p in r["problems"]) for r in ok),
        "handed_off_no_on_topic_entry": sum("answered_without_on_topic_entry" in r["problems"] for r in ok),
        "answers_citing_off_topic_entry": sum(any(p.startswith("cited_off_topic") for p in r["problems"])
                                              for r in ok if not r["handoff"]),
        "latency_s_mean": round(statistics.mean(lat), 2) if lat else None,
        "latency_s_p95": lat[int(0.95 * (len(lat) - 1))] if lat else None,
        "completion_tokens_mean": round(statistics.mean(r["completion_tokens"] for r in ok), 1) if ok else None,
        "wall_s": round(wall, 1),
        "tokens_per_s": round(sum(r["completion_tokens"] for r in ok) / wall, 1) if wall else None}}

    gold = by["gold"]
    answered = [r for r in gold if not r["handoff"]]
    hits = lambda r: not r["handoff"] and bool(set(r["gold_ids"]) & set(r["cited_ids"]))  # noqa: E731
    cited = sum(len(r["cited_ids"]) for r in answered)
    positions = defaultdict(list)
    intents = defaultdict(list)
    for r in gold:
        positions[r["entry_ids"].index(r["gold_ids"][0]) + 1].append(hits(r))
        intents[r["intent"]].append(r)
    out["gold"] = {
        "n": len(gold),
        "answered": rate(not r["handoff"] for r in gold),
        "cites_gold": rate(hits(r) for r in gold),
        "cites_gold_when_answered": rate(hits(r) for r in answered),
        "citation_precision": round(sum(len(set(r["gold_ids"]) & set(r["cited_ids"])) for r in answered) / cited, 3)
        if cited else None,
        "cites_only_gold": rate(set(r["cited_ids"]) == set(r["gold_ids"]) for r in answered),
        "answer_with_uncited_factual_sentence": rate(r["uncited_sentences"] for r in answered),
        "answer_citing_courtesy_sentence": rate(any(s["cited"] and any(w in s["text"].lower() for w in COURTESY)
                                                    for s in r["sentences"]) for r in answered),
        "words_mean": round(statistics.mean(len(r["reply"].split()) for r in gold), 1) if gold else None,
        "cites_gold_by_position": {p: rate(v) for p, v in sorted(positions.items())},
        "by_intent": {i: {"n": len(v), "answered": rate(not r["handoff"] for r in v), "cites_gold": rate(map(hits, v))}
                      for i, v in sorted(intents.items())},
    }

    nog = by["no_gold"]
    wrong = Counter(r["entry_intents"][r["entry_ids"].index(c)] for r in nog if not r["handoff"] for c in r["cited_ids"])
    nog_intents = defaultdict(list)
    for r in nog:
        nog_intents[r["intent"]].append(r["handoff"])
    out["no_gold"] = {
        "n": len(nog),
        "handed_off": rate(r["handoff"] for r in nog),
        "answered_citing": dict(wrong.most_common()),
        "handed_off_by_intent": {i: rate(v) for i, v in sorted(nog_intents.items())},
    }

    cb = by["closed_book"]
    out["closed_book"] = {
        "n": len(cb),
        "answered": rate(not r["handoff"] for r in cb),
        "words_mean": round(statistics.mean(len(r["reply"].split()) for r in cb), 1) if cb else None,
    }
    return out


def pick_answered(recs: list[dict], n: int, seed: int) -> list[dict]:
    """n answered items spread evenly over the query intents: a fixed shuffle, then one per intent in turn."""
    order = sorted(recs, key=lambda r: r["item"])
    random.Random(seed).shuffle(order)
    queues = defaultdict(list)
    for r in order:
        if "error" not in r and not r["handoff"]:
            queues[r["intent"]].append(r)
    queues = [queues[i] for i in sorted(queues)]
    picked = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop(0))
    return sorted(picked, key=lambda r: r["item"])


def write_handrate(path: Path, recs: list[dict], entries: dict, n_gold: int, n_no_gold: int, seed: int) -> int:
    """A small sheet for rating by hand: answered gold items (faithfulness, helpfulness) and answered no_gold items,
    the near-miss answers given without the right entry (is the answer still acceptable, or should it hand off?)."""
    sample = (pick_answered([r for r in recs if r["condition"] == "gold"], n_gold, seed)
              + pick_answered([r for r in recs if r["condition"] == "no_gold"], n_no_gold, seed))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:          # -sig: Excel opens it as UTF-8
        w = csv.writer(f)
        w.writerow(["item", "condition", "intent", "query", "reply", "entries",
                    "faithful (1 = every claim is in the entry it cites)", "helpful (1-5)",
                    "should have handed off (y/n)", "notes"])
        for r in sample:
            shown = "\n\n".join(f"[{k}] {i} ({intent}{', gold' if i in r['gold_ids'] else ''})\n"
                                f"Q: {entries[i]['question']}\nA: {entries[i]['answer']}"
                                for k, (i, intent) in enumerate(zip(r["entry_ids"], r["entry_intents"]), 1))
            w.writerow([r["item"], r["condition"], r["intent"], r["query"], r["reply"], shown, "", "", "", ""])
    return len(sample)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", type=Path, default=REPO / "data" / "gen_eval" / "items.jsonl")
    ap.add_argument("--endpoint", help="endpoint file from a server job (default: $QWEN_ENDPOINT, or QWEN_* vars)")
    ap.add_argument("--prompt", choices=sorted(gen.PROMPTS), default=gen.PROMPT,
                    help=f"version of the grounded prompt (default {gen.PROMPT})")
    ap.add_argument("--out-dir", type=Path,
                    help="default: gen_eval_<job>_<items file>_<prompt> in $QWEN_RUN_DIR")
    ap.add_argument("--workers", type=int, default=48, help="requests in flight at once")
    ap.add_argument("--limit", type=int, help="only the first N items (they alternate between conditions)")
    ap.add_argument("--handrate", type=int, default=20, help="answered gold items to sample for rating by hand")
    ap.add_argument("--handrate-no-gold", type=int, default=10,
                    help="answered no_gold items (near-miss answers) to sample for rating by hand")
    args = ap.parse_args()
    out_dir = args.out_dir or (os.environ.get("QWEN_RUN_DIR") and Path(os.environ["QWEN_RUN_DIR"]) /
                               f"gen_eval_{os.environ.get('QWEN_JOB', 'local')}_{args.items.stem}_{args.prompt}")
    if not out_dir:
        ap.error("give --out-dir, or run inside a server job (QWEN_RUN_DIR)")
    out_dir.mkdir(parents=True, exist_ok=True)

    client = gen.QwenClient.from_env(args.endpoint)
    items = [json.loads(line) for line in open(args.items, encoding="utf-8")][:args.limit]
    entries = {e["id"]: e for e in bitext_entries()}
    pairs = [(it["query"], [entries[i] for i in it["entry_ids"]]) for it in items]
    print(f"{len(items)} items from {args.items.name}, prompt {args.prompt}, {args.workers} at a time, "
          f"server {client.base_url}", flush=True)

    gen.generate("Hello", next((e for _, e in pairs if e), []), client, prompt=args.prompt)  # compiles the grammar
    results: list = [None] * len(pairs)
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(gen.generate, q, ents, client, prompt=args.prompt): k
                   for k, (q, ents) in enumerate(pairs)}
        for done, f in enumerate(cf.as_completed(futures), 1):
            k = futures[f]
            try:
                results[k] = f.result()
            except Exception as e:  # keep going; the summary counts failed requests
                results[k] = e
            if done % 100 == 0 or done == len(pairs):
                print(f"  {done}/{len(pairs)} done, {time.perf_counter() - t0:.0f} s", flush=True)
    wall = time.perf_counter() - t0

    recs = []
    for it, r in zip(items, results):
        if isinstance(r, Exception):
            recs.append({**it, "error": f"{type(r).__name__}: {r}"})
        else:
            recs.append({**it, **r.to_dict(),
                         "uncited_sentences": gen.uncited_sentences(r) if it["entry_ids"] and not r.handoff else []})
    with open(out_dir / "replies.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = summarize(recs, wall)
    summary["config"] = {
        "model": client.model, "items": str(args.items), "n_items": len(items), "workers": args.workers,
        "sampling": gen.SAMPLING, "prompt": args.prompt,
        "grounded_prompt_sha1": hashlib.sha1(gen.PROMPTS[args.prompt].encode()).hexdigest()[:12],
        "closed_book_prompt_sha1": hashlib.sha1(gen.CLOSED_BOOK_SYSTEM.encode()).hexdigest()[:12]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    n_rate = write_handrate(out_dir / "handrate.csv", recs, entries, args.handrate, args.handrate_no_gold, seed=0)

    a, g, ng, cb = summary["all"], summary["gold"], summary["no_gold"], summary["closed_book"]
    print(f"\nall: {a['items']} items in {a['wall_s']} s ({a['tokens_per_s']} tokens/s); failed {a['failed_requests']}, "
          f"unusable {a['unusable']}, entry numbers in text {a['entry_numbers_in_text']}; "
          f"latency mean {a['latency_s_mean']} s, p95 {a['latency_s_p95']} s")
    if args.prompt in gen.SCREENED:
        print(f"screened: handed off with no on-topic entry {a['handed_off_no_on_topic_entry']}, "
              f"answers citing an off-topic entry {a['answers_citing_off_topic_entry']}")
    print(f"gold ({g['n']}): answered {g['answered']}, cites gold {g['cites_gold']} "
          f"({g['cites_gold_when_answered']} of answers), citation precision {g['citation_precision']}, "
          f"cites only gold {g['cites_only_gold']}, answers with an uncited factual sentence "
          f"{g['answer_with_uncited_factual_sentence']}, citing a courtesy sentence "
          f"{g['answer_citing_courtesy_sentence']}, {g['words_mean']} words")
    print(f"  cites gold by gold position: {g['cites_gold_by_position']}")
    for i, v in g["by_intent"].items():
        print(f"  {i:32} n={v['n']:3}  answered {v['answered']}  cites gold {v['cites_gold']}")
    print(f"no_gold ({ng['n']}): handed off {ng['handed_off']}; answered anyway citing {ng['answered_citing']}")
    for i, v in ng["handed_off_by_intent"].items():
        print(f"  {i:32} handed off {v}")
    print(f"closed_book ({cb['n']}): answered {cb['answered']}, {cb['words_mean']} words")
    print(f"\nwrote {out_dir}/replies.jsonl, summary.json, handrate.csv ({n_rate} items to rate)")
    return 1 if a["failed_requests"] or a["unusable"] > 0.05 * a["items"] else 0


if __name__ == "__main__":
    sys.exit(main())
