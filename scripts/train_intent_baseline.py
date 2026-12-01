#!/usr/bin/env python3
"""Train a CPU TF-IDF + logistic regression baseline on BANKING77."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "intent_baseline")
    args = parser.parse_args()

    data = REPO / "data" / "banking77"
    train = pd.read_parquet(data / "train.parquet")
    test = pd.read_parquet(data / "test.parquet")
    labels = pd.read_csv(data / "labels.csv").sort_values("label")
    label_ids = labels["label"].tolist()
    intent_names = labels["intent"].tolist()

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=4.0, max_iter=1000),
    )
    model.fit(train["text"], train["label"])
    predictions = model.predict(test["text"])

    scores = {
        "model": "TF-IDF + Logistic Regression",
        "tfidf": {"ngram_range": [1, 2], "sublinear_tf": True},
        "logistic_regression": {"C": 4.0, "max_iter": 1000},
        "scikit_learn_version": sklearn.__version__,
        "train_examples": len(train),
        "test_examples": len(test),
        "accuracy": accuracy_score(test["label"], predictions),
        "macro_f1": f1_score(test["label"], predictions, labels=label_ids, average="macro"),
    }
    matrix = pd.DataFrame(
        confusion_matrix(test["label"], predictions, labels=label_ids),
        index=intent_names,
        columns=intent_names,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(args.out / "confusion_matrix.csv", index_label="true_intent")
    report = json.dumps(scores, indent=2)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
