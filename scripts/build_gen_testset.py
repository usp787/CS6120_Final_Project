#!/usr/bin/env python3
"""Build the generation test set: BANKING77 test queries paired with FAQ entries, without waiting for retrieval.

The queries are all 280 BANKING77 test queries from the 7 intents that Bitext covers (data/bitext_banking/
intent_map.csv). With --split train, it builds a development set the same way from 40 BANKING77 training queries per
intent instead (none of them also a test query), for trying out prompts without tuning them on the test set. Each
query appears in three conditions:

- gold: three Bitext entries, one of them from the query's intent (the gold entry) and two from other intents, with
  the gold entry's position drawn at random. The reply should answer from the gold entry and cite it.
- no_gold: three entries from other intents only. The reply should hand off to a human agent.
- closed_book: no entries, the no-retrieval baseline.

Entries are picked the way a simple retriever would: by TF-IDF similarity between the query and the entries'
questions. The gold entry is the most similar entry of the query's intent; the distractors are the most similar
entries of the most similar other intents, one entry per intent, so they are hard but not near-copies of each
other. Items store entry ids only; assistant.faq resolves them. Needs pandas and scikit-learn (the rag env):

    python scripts/build_gen_testset.py                  # writes data/gen_eval/items.jsonl
    python scripts/build_gen_testset.py --split train    # writes data/gen_eval/dev.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from assistant.faq import bitext_entries  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--per-intent", type=int, default=40, help="train split: queries per intent")
    ap.add_argument("--out", type=Path, help="default: data/gen_eval/items.jsonl (test) or dev.jsonl (train)")
    ap.add_argument("--seed", type=int, default=6120)
    args = ap.parse_args()
    args.out = args.out or REPO / "data" / "gen_eval" / ("items.jsonl" if args.split == "test" else "dev.jsonl")

    entries = list(bitext_entries())
    labels = pd.read_csv(REPO / "data" / "banking77" / "labels.csv")
    test = pd.read_parquet(REPO / "data" / "banking77" / "test.parquet").merge(labels, on="label")
    gold_of = {i: e["bitext_intent"] for e in entries for i in e["intents"]}       # BANKING77 -> Bitext intent
    queries = test[test.intent.isin(gold_of)].reset_index(drop=True)
    prefix = ""
    if args.split == "train":
        train = pd.read_parquet(REPO / "data" / "banking77" / "train.parquet").merge(labels, on="label")
        seen = set(test.text.str.strip().str.lower())
        train = train[train.intent.isin(gold_of) & ~train.text.str.strip().str.lower().isin(seen)]
        train = train.drop_duplicates("text")
        queries = (train.groupby("intent").sample(n=args.per_intent, random_state=args.seed)
                   .sort_index().reset_index(drop=True))
        prefix = "dev-"

    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
    E = vec.fit_transform([e["question"] for e in entries])
    sims = (vec.transform(queries.text) @ E.T).toarray()                          # queries x entries, cosine
    bitext_intent = np.array([e["bitext_intent"] for e in entries])
    n_intents = len(set(bitext_intent))

    rng = random.Random(args.seed)
    items, n = [], 0
    for qi, q in queries.iterrows():
        gold_intent = gold_of[q.intent]
        s = sims[qi]
        best = {}                                                                 # Bitext intent -> best entry
        for j in np.argsort(-s, kind="stable"):
            best.setdefault(bitext_intent[j], j)
            if len(best) == n_intents:
                break
        others = [j for it, j in sorted(best.items(), key=lambda kv: -s[kv[1]]) if it != gold_intent][:3]
        gold = best[gold_intent]
        with_gold = others[:2]
        pos = rng.randrange(3)
        with_gold.insert(pos, gold)
        n += 1
        base = {"query": q.text, "intent": q.intent}
        for cond, js in (("gold", with_gold), ("no_gold", others), ("closed_book", [])):
            items.append({"item": f"{prefix}{cond}-{n:03d}", "condition": cond, **base,
                          "entry_ids": [entries[j]["id"] for j in js],
                          "entry_intents": [str(bitext_intent[j]) for j in js],
                          "entry_similarity": [round(float(s[j]), 3) for j in js],
                          "gold_ids": [entries[gold]["id"]] if cond == "gold" else []})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    golds = [it for it in items if it["condition"] == "gold"]
    print(f"{len(items)} items ({n} queries x 3 conditions) -> {args.out}")
    print("queries per intent:", dict(Counter(queries.intent)))
    print("gold position:", dict(sorted(Counter(it["entry_ids"].index(it["gold_ids"][0]) + 1 for it in golds).items())))
    print("gold entry ranked first by TF-IDF:",
          sum(it["entry_similarity"][it["entry_ids"].index(it["gold_ids"][0])] >= max(it["entry_similarity"])
              for it in golds), "of", len(golds))
    print("most common distractor intents:",
          Counter(i for it in items if it["condition"] == "no_gold" for i in it["entry_intents"]).most_common(8))
    return 0


if __name__ == "__main__":
    sys.exit(main())
