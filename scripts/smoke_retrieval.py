#!/usr/bin/env python3
"""Exercise real BGE reranking and filtering on each saved index.

Intent inputs are deliberately hand-supplied fixtures, not classifier predictions
or classification accuracy measurements. No classifier or LLM is called.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from assistant.reranker import BGEReranker
from assistant.retrieval import FAQRetriever
from assistant.retrieval_data import new_output_dir, sha256_file, write_json, write_manifest
from assistant.retrieval_filters import IntentFilter, IntentPrediction


def smoke(index_root: Path, out: Path, *, device: str = "auto", offline: bool = False) -> dict:
    new_output_dir(out)
    cases = [("The ATM kept my card. How can I get it back?", "card_swallowed"),
             ("I forgot the password to my bank account.", "passcode_forgotten")]
    results = []
    reranker = BGEReranker(device=device, offline=offline)
    try:
        for backend in ("bm25", "minilm", "qwen"):
            with FAQRetriever(index_root / backend, device=device, offline=offline, reranker=reranker) as retriever:
                unfiltered = [retriever.search(q) for q, _ in cases]
                for result, (_, expected_intent) in zip(unfiltered, cases):
                    if len(result.entries) != 3 or len(result.ranked_hits) != 50:
                        raise AssertionError(f"{backend}: unexpected candidate/selection count")
                    if any(a["reranker_score"] < b["reranker_score"]
                           for a, b in zip(result.ranked_hits, result.ranked_hits[1:])):
                        raise AssertionError(f"{backend}: reranker scores are not ordered")
                    if any(e["answer"] != retriever.get_entry(e["id"])["answer"] for e in result.entries):
                        raise AssertionError("Selected answer differs from the frozen FAQ snapshot")
            with FAQRetriever(index_root / backend, device=device, offline=offline, reranker=reranker,
                              intent_filter=IntentFilter(top_k=1)) as retriever:
                filtered = retriever.search(cases[0][0], prediction=IntentPrediction((("card_swallowed", 0.9),)))
                if not filtered.entries or any("card_swallowed" not in e["intents"] for e in filtered.entries):
                    raise AssertionError(f"{backend}: filtered search escaped its eligible FAQ set")
                # A valid BANKING77 intent with no FAQ must record the full-corpus fallback.
                fallback = retriever.search(cases[0][0], prediction=IntentPrediction((("card_arrival", 0.9),)))
                if (fallback.filter_info["fallback_reason"] != "no_matching_faqs"
                        or [e["id"] for e in fallback.entries] != [e["id"] for e in unfiltered[0].entries]):
                    raise AssertionError(f"{backend}: no-FAQ fallback changed the unfiltered result")
            output_cases = [("unfiltered", r, expected) for r, (_, expected) in zip(unfiltered, cases)]
            output_cases += [("manual_filter", filtered, None), ("fallback", fallback, None)]
            for mode, result, expected_intent in output_cases:
                results.append({"backend": backend, "case": mode, "query": result.query,
                                "expected_intent": expected_intent,
                                "label_hit_at_3": (any(expected_intent in e["intents"] for e in result.entries)
                                                   if expected_intent is not None else None),
                                "kb_version": result.kb_version, "filter_info": result.filter_info,
                                "timings_ms": result.timings_ms,
                                "entries": [{key: entry[key] for key in ("id", "intents", "retrieval_score",
                                            "reranker_score", "initial_rank", "final_rank")} for entry in result.entries]})
            if sys.platform == "darwin" and "faiss" in sys.modules:
                raise AssertionError("FAISS must stay outside the PyTorch process on macOS")
            hits = sum(r["label_hit_at_3"] for r in results if r["backend"] == backend and r["case"] == "unfiltered")
            print(f"{backend}: structural/routing checks passed; unfiltered label Hit@3={hits}/{len(cases)}", flush=True)
        unfiltered_cases = [r for r in results if r["case"] == "unfiltered"]
        report = {"intent_input": "Manually supplied fixtures, not classifier measurements",
                  "reranker": reranker.metadata, "cases": results,
                  "unfiltered_label_hits_at_3": sum(r["label_hit_at_3"] for r in unfiltered_cases),
                  "unfiltered_queries": len(unfiltered_cases),
                  "semantic_misses": [{"backend": r["backend"], "query": r["query"],
                                       "expected_intent": r["expected_intent"]} for r in unfiltered_cases if not r["label_hit_at_3"]],
                  "macos_faiss_isolation_checked": sys.platform == "darwin"}
        write_json(out / "smoke.json", report)
        write_manifest(out, {"kind": "retrieval_smoke", "implementation_sha256": {
            "scripts/smoke_retrieval.py": sha256_file(Path(__file__))}}, ["smoke.json"])
        return report
    finally:
        reranker.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-root", type=Path, default=REPO / "artifacts/retrieval/indexes")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    try:
        report = smoke(args.index_root, args.out, device=args.device, offline=args.offline)
    except (ValueError, OSError, RuntimeError, AssertionError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    print(json.dumps({"structural_cases_passed": len(report["cases"]),
                      "unfiltered_label_hits_at_3": report["unfiltered_label_hits_at_3"],
                      "unfiltered_queries": report["unfiltered_queries"],
                      "semantic_misses": report["semantic_misses"]}, indent=2))


if __name__ == "__main__":
    main()
