#!/usr/bin/env python3
"""Query one saved FAQ index; no classifier, reranker or LLM is called."""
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--candidate-k", type=int)
    p.add_argument("--device", default="auto")
    p.add_argument("--model-path", type=Path, help="Relocate a model; its fingerprint must still match")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--json", action="store_true", help="Include full FAQ answers and the candidate ranking")
    args = p.parse_args()
    try:
        with FAQRetriever(args.index, device=args.device, model_path=args.model_path, offline=args.offline) as retriever:
            result = retriever.search(args.query, top_k=args.top_k, candidate_k=args.candidate_k)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"{result.backend}, {result.filter_info['eligible_count']} FAQs, kb={result.kb_version[:12]}")
        for e in result.entries:
            print(f"{e['final_rank']}. {e['id']}  {e['retrieval_score_type']}={e['retrieval_score']:.5f}")
            print(f"   {e['question']}")
            print(f"   intents={e['intents']}  source={e['source']}")
        print(f"Query timings (model/index loading excluded): {result.timings_ms} ms")


if __name__ == "__main__":
    main()
