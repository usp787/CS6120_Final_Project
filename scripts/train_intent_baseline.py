#!/usr/bin/env python3
"""Train a CPU TF-IDF + logistic regression baseline on BANKING77.

By default it trains on the official training split and scores the official test split. With --data (a folder from
scripts/prepare_retrieval_data.py) it trains on the shared retrieval train split instead, the same one DistilBERT uses,
and also exports top-k predictions for dev and test in the intent_predictions format that eval_retrieval.py reads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

REPO = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype={"query": str, "label": int, "id": str, "intent": str})


def export_predictions(path: Path, frame: pd.DataFrame, probs: np.ndarray, classes: list[int], names: list[str],
                       model_id: str, query_sha: str, train_sha: str, top_k: int) -> None:
    predictions = []
    for (_, row), p in zip(frame.iterrows(), probs):
        order = np.argsort(-p, kind="stable")[:top_k]
        predictions.append({"id": row["id"], "query": row["query"],
                            "intents": [{"intent": names[classes[i]], "probability": float(p[i])} for i in order]})
    payload = {"schema_version": 1, "kind": "intent_predictions", "model_id": model_id,
               "query_file_sha256": query_sha, "train_query_file_sha256": train_sha, "predictions": predictions}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=None,
                        help="default: results/intent_baseline, or results/intent_baseline_shared with --data")
    parser.add_argument("--data", type=Path, help="prepared retrieval data folder: train on its train split")
    parser.add_argument("--top-k", type=int, default=5, help="intents per query in the prediction files (--data)")
    args = parser.parse_args()
    out = args.out or REPO / "results" / ("intent_baseline_shared" if args.data else "intent_baseline")

    data = REPO / "data" / "banking77"
    labels = pd.read_csv(data / "labels.csv").sort_values("label")
    label_ids = labels["label"].tolist()
    intent_names = labels["intent"].tolist()
    if args.data:
        splits = {s: read_split(args.data / f"{s}.jsonl") for s in ("train", "dev", "test")}
        train_x, train_y = splits["train"]["query"], splits["train"]["label"]
        evals = {"dev": splits["dev"], "test": splits["test"]}
    else:
        train = pd.read_parquet(data / "train.parquet")
        test = pd.read_parquet(data / "test.parquet").rename(columns={"text": "query"})
        train_x, train_y = train["text"], train["label"]
        evals = {"test": test}

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=4.0, max_iter=1000),
    )
    model.fit(train_x, train_y)

    scores = {
        "model": "TF-IDF + Logistic Regression",
        "tfidf": {"ngram_range": [1, 2], "sublinear_tf": True},
        "logistic_regression": {"C": 4.0, "max_iter": 1000},
        "scikit_learn_version": sklearn.__version__,
        "train_split": "shared retrieval train split" if args.data else "official BANKING77 train split",
        "train_examples": len(train_x),
    }
    out.mkdir(parents=True, exist_ok=True)
    for split, frame in evals.items():
        predictions = model.predict(frame["query"])
        key = ({"examples": "test_examples", "accuracy": "accuracy", "macro_f1": "macro_f1"} if not args.data
               else {k: f"{split}_{k}" for k in ("examples", "accuracy", "macro_f1")})   # default: the original keys
        scores[key["examples"]] = len(frame)
        scores[key["accuracy"]] = accuracy_score(frame["label"], predictions)
        scores[key["macro_f1"]] = f1_score(frame["label"], predictions, labels=label_ids, average="macro")
        if split == "test":
            matrix = pd.DataFrame(confusion_matrix(frame["label"], predictions, labels=label_ids),
                                  index=intent_names, columns=intent_names)
            matrix.to_csv(out / "confusion_matrix.csv", index_label="true_intent")
        if args.data:
            export_predictions(out / f"predictions_{split}.json", frame, model.predict_proba(frame["query"]),
                               list(model.classes_), intent_names, "tfidf-lr-banking77-shared",
                               sha256_file(args.data / f"{split}.jsonl"), sha256_file(args.data / "train.jsonl"),
                               args.top_k)
    if args.data:
        scores["split_sha256"] = {s: sha256_file(args.data / f"{s}.jsonl") for s in ("train", "dev", "test")}
    report = json.dumps(scores, indent=2)
    (out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
