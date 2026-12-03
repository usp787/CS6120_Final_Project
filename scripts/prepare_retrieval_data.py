#!/usr/bin/env python3
"""Prepare an immutable FAQ snapshot and BANKING77 retrieval query splits.

Keeps every non-offensive Bitext entry, including untagged distractors. Optional
core FAQ JSONL must use id/question/answer/source/intents. Does not invent FAQs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from assistant.retrieval_data import (DEFAULT_DATA, coverage_report, new_output_dir, read_jsonl,
                                     sha256_file, split_queries, validate_entries, write_json,
                                     write_jsonl, write_manifest)


def prepare(out: Path, core_faq: Path | None, dev_fraction: float, seed: int,
            require_all_intents: bool = False) -> dict:
    import pandas as pd
    from assistant.faq import bitext_entries

    data = REPO / "data"
    labels = pd.read_csv(data / "banking77" / "labels.csv")
    names = dict(zip(labels.label, labels.intent))
    entries = list(bitext_entries())
    if core_faq is not None:
        entries.extend(read_jsonl(core_faq))
    entries = validate_entries(entries, set(names.values()))
    queries = {}
    for split in ("train", "test"):
        frame = pd.read_parquet(data / "banking77" / f"{split}.parquet")
        queries[split] = []
        for row, q in enumerate(frame.itertuples(index=False)):
            if q.label not in names or not isinstance(q.text, str) or not q.text.strip():
                raise ValueError(f"Invalid BANKING77 {split} row {row}")
            queries[split].append({"id": f"banking77-{split}-{row:05d}", "query": q.text,
                                   "label": int(q.label), "intent": names[q.label]})
    partitions, split_report = split_queries(queries["train"], queries["test"], dev_fraction, seed)
    coverage, relevance = coverage_report(entries, list(names.values()), partitions)
    if require_all_intents and coverage["missing_intents"]:
        raise ValueError(f"Incomplete FAQ coverage: {len(coverage['missing_intents'])} intents missing. "
                         "Add reviewed core FAQs before running a full-coverage experiment.")

    new_output_dir(out)
    write_jsonl(out / "faq.jsonl", entries)
    for split, rows in partitions.items():
        write_jsonl(out / f"{split}.jsonl", rows)
    write_json(out / "relevance.json", relevance)
    write_json(out / "coverage.json", coverage)
    write_json(out / "splits.json", split_report)
    sources = [data / "banking77" / name for name in ("train.parquet", "test.parquet", "labels.csv")]
    sources += [data / "bitext_banking" / name for name in ("bitext_retail_banking.parquet", "intent_map.csv")]
    source_hashes = {str(p.relative_to(REPO)): sha256_file(p) for p in sources}
    if core_faq is not None:
        source_hashes["core_faq"] = sha256_file(core_faq)
    filenames = ["faq.jsonl", "train.jsonl", "dev.jsonl", "test.jsonl", "relevance.json", "coverage.json", "splits.json"]
    manifest = write_manifest(out, {"kind": "retrieval_data", "kb_version": sha256_file(out / "faq.jsonl"),
                                    "n_entries": len(entries), "intent_names": list(names.values()),
                                    "source_sha256": source_hashes, "split": split_report,
                                    "implementation_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in
                                        [Path(__file__), REPO / "assistant/retrieval_data.py", REPO / "assistant/faq.py"]}},
                              filenames)
    return {"output": str(out.resolve()), "kb_version": manifest["kb_version"],
            "entries": len(entries), "covered_intents": len(coverage["covered_intents"]),
            "missing_intents": len(coverage["missing_intents"]), "split_sizes": split_report["sizes"],
            "query_coverage": coverage["query_coverage"]}


def main() -> None:
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_DATA)
    p.add_argument("--core-faq", type=Path, help="Optional reviewed FAQ JSONL; not required for initial 7-intent coverage")
    p.add_argument("--dev-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=6120)
    p.add_argument("--require-all-intents", action="store_true", help="Fail before writing if any of 77 intents lacks FAQs")
    args = p.parse_args()
    try:
        report = prepare(args.out, args.core_faq, args.dev_fraction, args.seed, args.require_all_intents)
    except (ValueError, OSError) as exc:
        p.exit(1, f"ERROR: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
