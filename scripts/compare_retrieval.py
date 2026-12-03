#!/usr/bin/env python3
"""Compare verified runs on exactly the same queries and FAQ snapshot."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from assistant.retrieval_data import (json_hash, new_output_dir, read_jsonl, sha256_file,
                                     verify_artifact, write_json, write_manifest)
from assistant.retrieval_metrics import summarize


def compare(runs: list[Path], out: Path, *, covered_only: bool = False) -> dict:
    if len(runs) < 2:
        raise ValueError("Compare at least two evaluation runs")
    expected, rows = None, []
    for run in runs:
        verify_artifact(run, "retrieval_evaluation")
        report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        queries = read_jsonl(run / "per_query.jsonl")
        if covered_only:
            queries = [q for q in queries if q["metrics"]["has_relevant_faq"]]
        if not queries or len({q["id"] for q in queries}) != len(queries):
            raise ValueError("Comparison needs nonempty, unique query IDs")
        ids = [q["id"] for q in queries]
        signature = {key: report[key] for key in ("kb_version", "split", "query_file_sha256",
                                                  "data_manifest_sha256", "candidate_k")}
        signature["selected_query_ids_sha256"] = json_hash(ids)
        if expected is not None and signature != expected:
            raise ValueError("Runs must use the same FAQ/data/split, candidate depth and query IDs; "
                             "use --covered-only to compare covered queries across full/covered runs")
        expected = signature
        summary = summarize([q["metrics"] for q in queries])
        rows.append({"run": run.name, "backend": report["backend"], "filter_mode": report["filter_mode"],
                     "rerank": report.get("reranker", {}).get("enabled", False),
                     "oracle_is_diagnostic": report.get("oracle_is_diagnostic", False),
                     "metrics": summary, "source_manifest_sha256": sha256_file(run / "manifest.json")})
    result = {"comparison_scope": "covered" if covered_only else "all supplied queries",
              "configuration": expected, "runs": rows,
              "note": "Intent-label relevance only. Oracle filtering is a diagnostic, not classifier performance."}
    new_output_dir(out)
    write_json(out / "comparison.json", result)
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        columns = ["run", "backend", "filter_mode", "rerank", "oracle_is_diagnostic", "queries", "covered_queries",
                   "all_hit@3", "covered_hit@1", "covered_hit@3", "covered_hit@10", "covered_recall@3", "covered_mrr@10"]
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            metrics = row["metrics"]
            writer.writerow({**{key: row[key] for key in columns[:5]}, "queries": metrics["queries"],
                             "covered_queries": metrics["queries_with_relevant_faq"],
                             "all_hit@3": metrics["all_queries"]["hit@3"],
                             **{f"covered_{key}": metrics["covered_queries"][key]
                                for key in ("hit@1", "hit@3", "hit@10", "recall@3", "mrr@10")}})
    write_manifest(out, {"kind": "retrieval_comparison", "configuration": expected,
                         "implementation_sha256": {"scripts/compare_retrieval.py": sha256_file(Path(__file__))}},
                   ["comparison.json", "comparison.csv"])
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--covered-only", action="store_true")
    args = p.parse_args()
    try:
        result = compare(args.runs, args.out, covered_only=args.covered_only)
    except (ValueError, OSError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    for row in result["runs"]:
        print(row["run"], json.dumps(row["metrics"]["covered_queries"]))


if __name__ == "__main__":
    main()
