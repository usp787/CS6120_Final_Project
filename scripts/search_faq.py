#!/usr/bin/env python3
"""Query a saved FAQ index with optional BGE reranking and supplied intent predictions."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from assistant.retrieval import FAQRetriever
from assistant.reranker import BGEReranker, DEFAULT_RERANK_CONFIG
from assistant.retrieval_filters import IntentFilter, IntentPrediction


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--candidate-k", type=int)
    p.add_argument("--device", default="auto")
    p.add_argument("--model-path", type=Path, help="Relocate a model; its fingerprint must still match")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--reranker-config", type=Path, default=DEFAULT_RERANK_CONFIG)
    p.add_argument("--reranker-model-path", type=Path)
    p.add_argument("--reranker-batch-size", type=int)
    p.add_argument("--intent", action="append", metavar="NAME=PROBABILITY",
                   help="Supply ranked classifier predictions, one flag per intent; no classifier is run")
    p.add_argument("--intent-top-k", type=int, default=3)
    p.add_argument("--min-intent-confidence", type=float, default=0.0)
    p.add_argument("--intent-fallback", choices=["unfiltered", "handoff"], default="unfiltered")
    p.add_argument("--json", action="store_true", help="Include full FAQ answers and the candidate ranking")
    args = p.parse_args()
    reranker = None
    try:
        policy, prediction = None, None
        if args.intent:
            pairs = [item.rsplit("=", 1) for item in args.intent]
            if any(len(pair) != 2 for pair in pairs):
                raise ValueError("--intent must be NAME=PROBABILITY")
            prediction = IntentPrediction(tuple((name, float(probability)) for name, probability in pairs))
            policy = IntentFilter(top_k=args.intent_top_k, min_confidence=args.min_intent_confidence,
                                  fallback=args.intent_fallback)
        if args.rerank:
            reranker = BGEReranker(config_path=args.reranker_config, device=args.device, offline=args.offline,
                                   model_path=args.reranker_model_path, batch_size=args.reranker_batch_size)
        with FAQRetriever(args.index, device=args.device, model_path=args.model_path, offline=args.offline,
                          intent_filter=policy, reranker=reranker) as retriever:
            result = retriever.search(args.query, top_k=args.top_k, candidate_k=args.candidate_k, prediction=prediction)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    finally:
        if reranker is not None:
            reranker.close()
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"{result.backend}, {result.filter_info['eligible_count']} FAQs, kb={result.kb_version[:12]}")
        for e in result.entries:
            print(f"{e['final_rank']}. {e['id']}  {e['retrieval_score_type']}={e['retrieval_score']:.5f}")
            if e["reranker_score"] is not None:
                print(f"   reranker_logit={e['reranker_score']:.5f}  initial_rank={e['initial_rank']}")
            print(f"   {e['question']}")
            print(f"   intents={e['intents']}  source={e['source']}")
        if result.filter_info["mode"] != "none":
            print(f"Intent filter: {json.dumps(result.filter_info)}")
        if result.handoff:
            print(f"Hand off: {result.handoff_reason}")
        print(f"Query timings (model/index loading excluded): {result.timings_ms} ms")


if __name__ == "__main__":
    main()
