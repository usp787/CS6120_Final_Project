#!/usr/bin/env python3
"""Evaluate retrieval, optional intent filtering and BGE reranking; never call an LLM.

Gold intents define relevance. Only --filter-mode oracle uses them for retrieval,
and that mode is explicitly marked as a diagnostic rather than classifier results.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as md
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from assistant.reranker import BGEReranker, DEFAULT_RERANK_CONFIG
from assistant.retrieval import FAQRetriever
from assistant.retrieval_data import (DEFAULT_DATA, json_hash, new_output_dir, read_jsonl, sha256_file,
                                     verify_artifact, write_json, write_manifest)
from assistant.retrieval_filters import IntentFilter, IntentPrediction, load_predictions
from assistant.retrieval_metrics import query_metrics, summarize


def evaluate(index: Path, data: Path, out: Path, *, split: str = "dev", device: str = "auto",
             batch_size: int = 32, candidate_k: int = 50, limit: int | None = None,
             offline: bool = False, model_path: Path | None = None, query_scope: str = "all",
             rerank: bool = False, reranker_config: Path = DEFAULT_RERANK_CONFIG,
             reranker_model_path: Path | None = None, reranker_batch_size: int | None = None,
             filter_mode: str = "none", predictions_file: Path | None = None,
             intent_top_k: int = 3, min_intent_confidence: float = 0.0,
             intent_fallback: str = "unfiltered") -> dict:
    if batch_size < 1 or candidate_k < 10 or (limit is not None and limit < 1):
        raise ValueError("Require batch_size > 0, candidate_k >= 10, and a positive limit if supplied")
    if split not in {"dev", "test"} or query_scope not in {"all", "covered"}:
        raise ValueError("Invalid evaluation split or query scope")
    if filter_mode not in {"none", "predicted", "oracle"}:
        raise ValueError("Invalid intent filter mode")
    if (filter_mode == "predicted") != (predictions_file is not None):
        raise ValueError("Only predicted filtering requires --predictions; never supply it in none/oracle mode")
    data_manifest = verify_artifact(data, "retrieval_data")
    all_queries = read_jsonl(data / f"{split}.jsonl")
    if not all_queries or len({q["id"] for q in all_queries}) != len(all_queries):
        raise ValueError("Query split must be nonempty with unique IDs")
    relevance = json.loads((data / "relevance.json").read_text(encoding="utf-8"))
    if any(q["intent"] not in relevance for q in all_queries):
        raise ValueError("A query intent is missing from the relevance map")
    relevant_sets = {intent: set(ids) for intent, ids in relevance.items()}
    predictions, prediction_metadata = None, None
    if predictions_file is not None:
        predictions, prediction_metadata = load_predictions(
            predictions_file, all_queries, set(data_manifest["intent_names"]),
            query_file_sha256=sha256_file(data / f"{split}.jsonl"),
            train_query_file_sha256=sha256_file(data / "train.jsonl"))
    elif filter_mode == "oracle":
        predictions = {q["id"]: IntentPrediction(((q["intent"], 1.0),)) for q in all_queries}
    queries = [q for q in all_queries if query_scope == "all" or relevant_sets[q["intent"]]]
    if limit is not None:
        queries = queries[:limit]
    if not queries:
        raise ValueError("No queries in the requested evaluation scope")
    policy = None if filter_mode == "none" else IntentFilter(
        mode=filter_mode, top_k=intent_top_k, min_confidence=min_intent_confidence, fallback=intent_fallback)
    new_output_dir(out)
    reranker = None
    try:
        if rerank:
            reranker = BGEReranker(config_path=reranker_config, device=device,
                                   model_path=reranker_model_path, offline=offline, batch_size=reranker_batch_size)
        with FAQRetriever(index, device=device, model_path=model_path, offline=offline, batch_size=batch_size,
                          intent_filter=policy, reranker=reranker) as retriever:
            if retriever.kb_version != data_manifest["kb_version"]:
                raise ValueError("Evaluation data and index use different FAQ snapshots")
            retriever.search(queries[0]["query"], candidate_k=candidate_k,
                             prediction=None if predictions is None else predictions[queries[0]["id"]])
            by_intent = defaultdict(list)
            all_metrics, initial_metrics = [], []
            filter_counts = Counter()
            search_seconds = 0.0
            ks = tuple(sorted({1, 3, 10, candidate_k}))
            with (out / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for start in range(0, len(queries), batch_size):
                    batch = queries[start:start + batch_size]
                    t0 = time.perf_counter()
                    results = retriever.search_many([q["query"] for q in batch], candidate_k=candidate_k,
                        predictions=None if predictions is None else [predictions[q["id"]] for q in batch])
                    search_seconds += time.perf_counter() - t0
                    for q, result in zip(batch, results):
                        ranked = [hit["id"] for hit in result.ranked_hits]
                        initial = [hit["id"] for hit in sorted(result.ranked_hits, key=lambda hit: hit["initial_rank"])]
                        metrics = query_metrics(ranked, relevant_sets[q["intent"]], ks)
                        before = query_metrics(initial, relevant_sets[q["intent"]], ks)
                        all_metrics.append(metrics)
                        initial_metrics.append(before)
                        by_intent[q["intent"]].append(metrics)
                        filter_counts["applied"] += bool(result.filter_info.get("applied"))
                        if result.filter_info.get("fallback_reason"):
                            filter_counts[result.filter_info["fallback_reason"]] += 1
                        filter_counts["handoffs"] += result.handoff
                        record = {**q, "metrics": metrics, "initial_metrics": before,
                                  "selected_ids": [e["id"] for e in result.entries], "ranked_hits": result.ranked_hits,
                                  "filter_info": result.filter_info, "handoff": result.handoff,
                                  "handoff_reason": result.handoff_reason, "timings_ms": result.timings_ms,
                                  "timing_mode": result.timing_mode}
                        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    f.flush()
                    print(f"Evaluated {min(start + batch_size, len(queries))}/{len(queries)} queries "
                          f"({search_seconds:.1f}s search/rerank)", flush=True)
            report = {
                "backend": retriever.backend_name, "split": split, "limit": limit, "query_scope": query_scope,
                "full_split_queries": len(all_queries), "selected_query_ids_sha256": json_hash([q["id"] for q in queries]),
                "filter_mode": filter_mode, "filter_configuration": None if policy is None else policy.metadata,
                "filter_counts": dict(filter_counts), "prediction_metadata": prediction_metadata,
                "oracle_is_diagnostic": filter_mode == "oracle",
                "reranker": {"enabled": False} if reranker is None else reranker.metadata,
                "kb_version": retriever.kb_version, "corpus_entries": retriever.manifest["n_entries"],
                "candidate_k": candidate_k, "metrics": summarize(all_metrics),
                "initial_retrieval_metrics": summarize(initial_metrics),
                "relevance_rule": "query.intent in entry.intents; a label proxy, not human answerability",
                "timing": {"device": retriever.device, "batch_size": batch_size,
                           "search_seconds": round(search_seconds, 3),
                           "queries_per_second": len(queries) / search_seconds,
                           "note": "Warm batched throughput including reranking; excludes load/warm-up/output I/O. Not p95 latency."},
                "index_manifest_sha256": sha256_file(index / "manifest.json"),
                "data_manifest_sha256": sha256_file(data / "manifest.json"),
                "query_file_sha256": sha256_file(data / f"{split}.jsonl"),
                "runtime_packages": {name: md.version(name) for name in retriever.manifest["packages"]},
                "faiss_isolated_process": sys.platform == "darwin" and retriever.backend_name != "bm25",
                "index_configuration": retriever.manifest}
            write_json(out / "metrics.json", report)
            with (out / "per_intent.csv").open("w", encoding="utf-8", newline="") as f:
                columns = ["intent", "queries", "covered_queries", "hit@1", "hit@3", "hit@10", "recall@3", "recall@10", "mrr@10"]
                writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                for intent, rows in sorted(by_intent.items()):
                    summary = summarize(rows)
                    writer.writerow({"intent": intent, "queries": len(rows), "covered_queries": summary["queries_with_relevant_faq"],
                                     **{key: summary["covered_queries"][key] for key in columns[3:]}})
            implementation = [Path(__file__), *[REPO / "assistant" / name for name in (
                "retrieval.py", "retrieval_metrics.py", "retrieval_backends.py", "faiss_worker.py",
                "reranker.py", "retrieval_filters.py", "retrieval_data.py")]]
            write_manifest(out, {"kind": "retrieval_evaluation", "kb_version": retriever.kb_version,
                                 "implementation_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in implementation}},
                           ["metrics.json", "per_query.jsonl", "per_intent.csv"])
            return report
    finally:
        if reranker is not None:
            reranker.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--query-scope", choices=["all", "covered"], default="all",
                   help="covered explicitly evaluates only queries with label-matched FAQs")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--candidate-k", type=int, default=50)
    p.add_argument("--limit", type=int, help="Debug only; report records the limit explicitly")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--model-path", type=Path)
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--reranker-config", type=Path, default=DEFAULT_RERANK_CONFIG)
    p.add_argument("--reranker-model-path", type=Path)
    p.add_argument("--reranker-batch-size", type=int)
    p.add_argument("--filter-mode", choices=["none", "predicted", "oracle"], default="none")
    p.add_argument("--predictions", type=Path, dest="predictions_file")
    p.add_argument("--intent-top-k", type=int, default=3)
    p.add_argument("--min-intent-confidence", type=float, default=0.0,
                   help="Optional classifier gate, disabled by default; must be calibrated separately")
    p.add_argument("--intent-fallback", choices=["unfiltered", "handoff"], default="unfiltered")
    args = vars(p.parse_args())
    try:
        report = evaluate(**args)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    print(json.dumps({key: report[key] for key in ["backend", "split", "query_scope", "filter_mode",
                                                  "corpus_entries", "metrics", "initial_retrieval_metrics", "timing"]}, indent=2))


if __name__ == "__main__":
    main()
