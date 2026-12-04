#!/usr/bin/env python3
"""Prepare the hand-off test: retrieval data for a system that knows only BANKING77-OOS's 50 in-scope intents.

From a prepared full data folder (scripts/prepare_retrieval_data.py), writes a new retrieval_data folder:
- faq.jsonl: the full FAQ minus every entry tagged with one of the 27 held-out intents (core and Bitext alike);
  untagged distractors stay.
- train/dev/test.jsonl: BANKING77-OOS's in-scope queries of train/valid/test, for training the 50-intent classifier
  (scripts/train_intent_distilbert.py reads these; labels are BANKING77 ids).
- handoff_valid.jsonl, handoff_test.jsonl: every valid/test query with its kind (in_scope, id_oos, ood_oos); the
  pipeline should hand off the two out-of-scope kinds and answer the in-scope ones.
Rows with empty text (16 in the source: 10 train, 2 valid, 4 test) are dropped; ids keep the source row numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from assistant.retrieval_data import (coverage_report, new_output_dir, read_jsonl, sha256_file, validate_entries,
                                     verify_artifact, write_json, write_jsonl, write_manifest)


def main() -> None:
    import pandas as pd

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--full-data", type=Path, required=True, help="prepared data folder with the full FAQ")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    full = verify_artifact(args.full_data, "retrieval_data")
    labels = pd.read_csv(REPO / "data" / "banking77" / "labels.csv")
    ids = dict(zip(labels.intent, labels.label))
    oos = REPO / "data" / "banking77_oos"
    frames = {s: pd.read_parquet(oos / f"{s}.parquet") for s in ("train", "valid", "test")}
    in_scope = sorted(set(frames["train"].loc[frames["train"].kind == "in_scope", "intent"]))
    held_out = sorted(set(frames["test"].loc[frames["test"].kind == "id_oos", "intent"]))
    if len(in_scope) != 50 or len(held_out) != 27 or set(in_scope) & set(held_out):
        raise SystemExit(f"Unexpected BANKING77-OOS intents: {len(in_scope)} in scope, {len(held_out)} held out")

    entries = read_jsonl(args.full_data / "faq.jsonl")
    kept = [e for e in entries if not set(e["intents"]) & set(held_out)]
    kept = validate_entries(kept, set(full["intent_names"]))

    def rows(frame, split, only_in_scope):
        out = []
        for row, r in enumerate(frame.itertuples(index=False)):
            if only_in_scope and r.kind != "in_scope":
                continue
            if not isinstance(r.text, str) or not r.text.strip():   # the source has 16 empty rows; ids keep row numbers
                continue
            intent = r.intent if isinstance(r.intent, str) else ""      # general out-of-scope rows have no intent (NaN)
            rec = {"id": f"oos-{split}-{row:05d}", "query": r.text, "kind": r.kind, "intent": intent}
            if r.kind == "in_scope":
                rec["label"] = int(ids[intent])
            out.append(rec)
        return out

    partitions = {"train": rows(frames["train"], "train", True), "dev": rows(frames["valid"], "valid", True),
                  "test": rows(frames["test"], "test", True)}
    handoff = {"valid": rows(frames["valid"], "valid", False), "test": rows(frames["test"], "test", False)}
    coverage, relevance = coverage_report(kept, list(full["intent_names"]), partitions)
    missing_in_scope = sorted(set(in_scope) - set(coverage["covered_intents"]))
    if missing_in_scope:
        raise SystemExit(f"In-scope intents without FAQ entries: {missing_in_scope}")

    new_output_dir(args.out)
    write_jsonl(args.out / "faq.jsonl", kept)
    for split, recs in partitions.items():
        write_jsonl(args.out / f"{split}.jsonl", recs)
    for split, recs in handoff.items():
        write_jsonl(args.out / f"handoff_{split}.jsonl", recs)
    write_json(args.out / "relevance.json", relevance)
    write_json(args.out / "coverage.json", coverage)
    split_report = {"source": "BANKING77-OOS", "in_scope_intents": in_scope, "held_out_intents": held_out,
                    "removed_faq_entries": len(entries) - len(kept),
                    "empty_queries_dropped": {s: int((~f.text.fillna("").str.strip().astype(bool)).sum())
                                              for s, f in frames.items()},
                    "sizes": {k: len(v) for k, v in partitions.items()},
                    "handoff_sizes": {s: {k: sum(r["kind"] == k for r in recs) for k in ("in_scope", "id_oos", "ood_oos")}
                                      for s, recs in handoff.items()}}
    write_json(args.out / "splits.json", split_report)
    files = ["faq.jsonl", "train.jsonl", "dev.jsonl", "test.jsonl", "handoff_valid.jsonl", "handoff_test.jsonl",
             "relevance.json", "coverage.json", "splits.json"]
    write_manifest(args.out, {"kind": "retrieval_data", "kb_version": sha256_file(args.out / "faq.jsonl"),
                              "n_entries": len(kept), "intent_names": full["intent_names"],
                              "source_data_manifest_sha256": sha256_file(args.full_data / "manifest.json"),
                              "source_sha256": {f"data/banking77_oos/{s}.parquet": sha256_file(oos / f"{s}.parquet")
                                                for s in frames},
                              "split": split_report}, files)
    print(json.dumps({"out": str(args.out), "entries": len(kept), **split_report}, indent=2)[:2000])


if __name__ == "__main__":
    main()
