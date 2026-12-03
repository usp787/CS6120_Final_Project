#!/usr/bin/env python3
"""Evaluate an unfiltered index on a fixed query split (dev by default).

All queries are searched against the entire FAQ index, including untagged
distractors. Report both all-query and covered-query metrics. No LLM is called.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as md
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from assistant.retrieval import FAQRetriever
from assistant.retrieval_data import (DEFAULT_DATA, new_output_dir, read_jsonl, sha256_file,
                                     verify_artifact, write_json, write_manifest)
from assistant.retrieval_metrics import query_metrics, summarize


def evaluate(index: Path, data: Path, out: Path, *, split: str = "dev", device: str = "auto",
             batch_size: int = 32, candidate_k: int = 50, limit: int | None = None,
             offline: bool = False, model_path: Path | None = None) -> dict:
    if batch_size < 1 or candidate_k < 10 or (limit is not None and limit < 1):
        raise ValueError("Require batch_size > 0, candidate_k >= 10, and a positive limit if supplied")
    data_manifest = verify_artifact(data, "retrieval_data")
    queries = read_jsonl(data / f"{split}.jsonl")
    if limit is not None:
        queries = queries[:limit]
    if not queries or len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Query split must be nonempty with unique IDs")
    relevance = json.loads((data / "relevance.json").read_text(encoding="utf-8"))
    if any(q["intent"] not in relevance for q in queries):
        raise ValueError("A query intent is missing from the relevance map")
    relevant_sets = {intent: set(ids) for intent, ids in relevance.items()}
    retriever = FAQRetriever(index, device=device, model_path=model_path, offline=offline, batch_size=batch_size)
    if retriever.kb_version != data_manifest["kb_version"]:
        raise ValueError("Evaluation data and index use different FAQ snapshots")
    new_output_dir(out)
    retriever.search(queries[0]["query"], candidate_k=candidate_k)  # warm-up, excluded from throughput
    by_intent = defaultdict(list)
    all_metrics = []
    search_seconds = 0.0
    ks = tuple(sorted({1, 3, 10, candidate_k}))
    with (out / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            t0 = time.perf_counter()
            results = retriever.search_many([q["query"] for q in batch], candidate_k=candidate_k)
            search_seconds += time.perf_counter() - t0
            for q, result in zip(batch, results):
                ranked = [hit["id"] for hit in result.ranked_hits]
                metrics = query_metrics(ranked, relevant_sets[q["intent"]], ks)
                all_metrics.append(metrics)
                by_intent[q["intent"]].append(metrics)
                record = {**q, "metrics": metrics, "selected_ids": [e["id"] for e in result.entries],
                          "ranked_hits": result.ranked_hits, "timings_ms": result.timings_ms,
                          "timing_mode": result.timing_mode}
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if start == 0 or start // batch_size % 10 == 0 or start + batch_size >= len(queries):
                print(f"Evaluated {min(start + batch_size, len(queries))}/{len(queries)} queries", flush=True)
    report = {"backend": retriever.backend_name, "split": split, "limit": limit, "filter_mode": "none",
              "kb_version": retriever.kb_version, "corpus_entries": retriever.manifest["n_entries"],
              "candidate_k": candidate_k, "metrics": summarize(all_metrics),
              "relevance_rule": "query.intent in entry.intents; no classifier predictions are used",
              "timing": {"device": retriever.device, "batch_size": batch_size,
                         "search_seconds": round(search_seconds, 3),
                         "queries_per_second": len(queries) / search_seconds,
                         "note": "Warm batched throughput; excludes load/warm-up/output I/O. Not interactive p95 latency."},
              "index_manifest_sha256": sha256_file(index / "manifest.json"),
              "data_manifest_sha256": sha256_file(data / "manifest.json"),
              "query_file_sha256": sha256_file(data / f"{split}.jsonl"),
              "runtime_packages": {name: md.version(name) for name in retriever.manifest["packages"]},
              "faiss_isolated_process": sys.platform == "darwin" and retriever.backend_name != "bm25",
              "index_configuration": retriever.manifest}
    write_json(out / "metrics.json", report)
    with (out / "per_intent.csv").open("w", encoding="utf-8", newline="") as f:
        columns = ["intent", "queries", "covered_queries", "hit@1", "hit@3", "hit@10", "recall@3", "recall@10", "mrr@10"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for intent, rows in sorted(by_intent.items()):
            summary = summarize(rows)
            writer.writerow({"intent": intent, "queries": len(rows), "covered_queries": summary["queries_with_relevant_faq"],
                             **{key: summary["covered_queries"][key] for key in columns[3:]}})
    write_manifest(out, {"kind": "retrieval_evaluation", "kb_version": retriever.kb_version,
                         "implementation_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in
                             [Path(__file__), REPO / "assistant/retrieval.py", REPO / "assistant/retrieval_metrics.py",
                              REPO / "assistant/retrieval_backends.py", REPO / "assistant/faiss_worker.py"]}},
                   ["metrics.json", "per_query.jsonl", "per_intent.csv"])
    retriever.close()
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--candidate-k", type=int, default=50)
    p.add_argument("--limit", type=int, help="Debug only; report records the limit explicitly")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--model-path", type=Path)
    args = p.parse_args()
    try:
        report = evaluate(args.index, args.data, args.out, split=args.split, device=args.device,
                          batch_size=args.batch_size, candidate_k=args.candidate_k, limit=args.limit,
                          offline=args.offline, model_path=args.model_path)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    print(json.dumps({key: report[key] for key in ["backend", "split", "corpus_entries", "metrics", "timing"]}, indent=2))


if __name__ == "__main__":
    main()
