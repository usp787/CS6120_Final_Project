#!/usr/bin/env python3
"""Run the pipeline up to the LLM over a file of queries, and save what the hand-off check and the generator need.

For each query (a JSONL line with `id` and `query`; other fields such as `intent` and `kind` are kept): the
classifier's top intents and confidence, the top entries after filtering and reranking with their scores, and whether
an entry tagged with the query's own intent is among them. No hand-off threshold is applied here; scripts/eval_handoff.py
tunes them on these files and scripts/eval_end_to_end.py applies them.

    python scripts/retrieve_batch.py --index IDX/qwen --classifier CKPT --queries DATA/test.jsonl --out test.jsonl \
        --embed-model-path MODELS/Qwen3-Embedding-0.6B --reranker-model-path MODELS/bge-reranker-v2-m3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from assistant.pipeline import DEFAULT_CONFIG, Pipeline  # noqa: E402
from assistant.retrieval_data import read_jsonl, sha256_file  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--classifier", type=Path, required=True, help="DistilBERT checkpoint folder")
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--embed-model-path", type=Path)
    p.add_argument("--reranker-model-path", type=Path)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new --out")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    queries = read_jsonl(args.queries)
    pipe = Pipeline.from_paths(args.index, args.classifier, embed_model_path=args.embed_model_path,
                               reranker_model_path=args.reranker_model_path, device=args.device,
                               config_path=args.config)
    pipe.retrieve([queries[0]["query"]], thresholds={})                  # warm-up
    t0 = time.perf_counter()
    tmp = args.out.with_suffix(".partial")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for start in range(0, len(queries), args.batch_size):
            batch = queries[start:start + args.batch_size]
            for q, d in zip(batch, pipe.retrieve([q["query"] for q in batch], thresholds={})):
                intent = q.get("intent") or None
                rec = {**q, "intents": d["intents"], "classifier_confidence": d["classifier_confidence"],
                       "reranker_top": d["reranker_top"], "retrieval_top": d["retrieval_top"],
                       "entry_ids": [e["id"] for e in d["entries"]],
                       "entry_intents": [e["intents"] for e in d["entries"]],
                       "entry_retrieval_scores": [e["retrieval_score"] for e in d["entries"]],
                       "entry_reranker_scores": [e["reranker_score"] for e in d["entries"]],
                       "filter_applied": d["filter_info"].get("applied"),
                       "filter_fallback": d["filter_info"].get("fallback_reason"),
                       "top1_relevant": bool(intent and d["entries"] and intent in d["entries"][0]["intents"]),
                       "top3_relevant": bool(intent and any(intent in e["intents"] for e in d["entries"]))}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{min(start + args.batch_size, len(queries))}/{len(queries)} ({time.perf_counter() - t0:.0f} s)",
                  flush=True)
    seconds = time.perf_counter() - t0
    tmp.rename(args.out)
    meta = {"queries_file": str(args.queries), "queries_sha256": sha256_file(args.queries), "n": len(queries),
            "index": str(args.index), "index_manifest_sha256": sha256_file(args.index / "manifest.json"),
            "kb_version": pipe.retriever.kb_version, "classifier": str(args.classifier),
            "config": pipe.config, "device": pipe.retriever.device, "seconds": round(seconds, 1),
            "queries_per_second": round(len(queries) / seconds, 2)}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    pipe.close()
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
