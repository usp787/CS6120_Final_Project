#!/usr/bin/env python3
"""Fine-tune DistilBERT for BANKING77 intent classification on the shared retrieval splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO / "artifacts" / "retrieval" / "data"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(rows, tokenizer, max_length, batch_size, shuffle, seed):
    # Tokenize once up front; pad per batch to the longest query in that batch.
    encoded = tokenizer([r["query"] for r in rows], truncation=True, max_length=max_length)
    items = [
        {"input_ids": encoded["input_ids"][i],
         "attention_mask": encoded["attention_mask"][i],
         "labels": rows[i]["label"]}
        for i in range(len(rows))
    ]

    def collate(batch):
        features = [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch]
        padded = tokenizer.pad(features, return_tensors="pt")
        return {"input_ids": padded["input_ids"],
                "attention_mask": padded["attention_mask"],
                "labels": torch.tensor([b["labels"] for b in batch], dtype=torch.long)}

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=generator)


@torch.no_grad()
def predict_probs(model, loader, device) -> np.ndarray:
    # Returns float64 probabilities, shape (num_queries, num_labels). MPS has no float64, so softmax runs on CPU.
    model.eval()
    chunks = []
    for batch in loader:
        logits = model(input_ids=batch["input_ids"].to(device),
                       attention_mask=batch["attention_mask"].to(device)).logits
        chunks.append(torch.softmax(logits.float().cpu().double(), dim=-1).numpy())
    return np.concatenate(chunks)


def score(rows, probs, label_ids) -> dict:
    gold = [r["label"] for r in rows]
    pred = probs.argmax(axis=1)
    return {"accuracy": float(accuracy_score(gold, pred)),
            "macro_f1": float(f1_score(gold, pred, labels=label_ids, average="macro", zero_division=0))}


def export_predictions(path, rows, probs, intent_names, model_id, query_sha, train_sha, top_k) -> None:
    predictions = []
    for row, p in zip(rows, probs):
        order = np.argsort(-p, kind="stable")[:top_k]
        predictions.append({
            "id": row["id"],
            "query": row["query"],
            "intents": [{"intent": intent_names[i], "probability": float(p[i])} for i in order],
        })
    payload = {
        "schema_version": 1,
        "kind": "intent_predictions",
        "model_id": model_id,
        "query_file_sha256": query_sha,
        "train_query_file_sha256": train_sha,
        "predictions": predictions,
    }
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Prepared retrieval data folder")
    parser.add_argument("--model", default="distilbert-base-uncased", help="Hub id or local model folder")
    parser.add_argument("--revision", default=None, help="Optional Hub revision to pin")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "intent_distilbert")
    parser.add_argument("--checkpoint-dir", type=Path, default=REPO / "artifacts" / "intent_distilbert" / "best")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--top-k", type=int, default=5, help="Intents per query in the prediction files")
    parser.add_argument("--seed", type=int, default=6120)
    parser.add_argument("--train-limit", type=int, default=None, help="Debug only: use the first N training rows")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = parser.parse_args()

    # Never overwrite earlier results, same rule as the retrieval scripts.
    for folder in (args.out, args.checkpoint_dir):
        if folder.exists() and any(folder.iterdir()):
            raise SystemExit(f"Output folder is not empty: {folder}. Choose a new path.")

    set_seed(args.seed)
    device = pick_device(args.device)

    labels = pd.read_csv(REPO / "data" / "banking77" / "labels.csv").sort_values("label")
    label_ids = labels["label"].tolist()
    intent_names = labels["intent"].tolist()

    files = {split: args.data / f"{split}.jsonl" for split in ("train", "dev", "test")}
    rows = {split: read_jsonl(path) for split, path in files.items()}
    hashes = {split: sha256_file(path) for split, path in files.items()}
    for split, split_rows in rows.items():
        for r in split_rows:
            if intent_names[r["label"]] != r["intent"]:
                raise SystemExit(f"Label mismatch in {split}: {r['id']}")
    train_rows = rows["train"][: args.train_limit] if args.train_limit else rows["train"]

    print(f"device={device} train={len(train_rows)} dev={len(rows['dev'])} test={len(rows['test'])}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        revision=args.revision,
        num_labels=len(intent_names),
        id2label=dict(enumerate(intent_names)),
        label2id={name: i for i, name in enumerate(intent_names)},
    ).to(device)

    train_loader = make_loader(train_rows, tokenizer, args.max_length, args.batch_size, True, args.seed)
    eval_loaders = {split: make_loader(rows[split], tokenizer, args.max_length, 128, False, args.seed)
                    for split in ("dev", "test")}

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(args.warmup_ratio * total_steps)

    def lr_lambda(step: int) -> float:
        # Linear warmup, then linear decay to zero.
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = LambdaLR(optimizer, lr_lambda)

    history, best_f1, best_epoch, best_state = [], -1.0, 0, None
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, batches = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_loss += loss.item()
            batches += 1
        dev_scores = score(rows["dev"], predict_probs(model, eval_loaders["dev"], device), label_ids)
        record = {"epoch": epoch, "train_loss": running_loss / batches, **{f"dev_{k}": v for k, v in dev_scores.items()}}
        history.append(record)
        print(json.dumps(record))
        # Keep the epoch with the best dev macro-F1; the test set is never used for selection.
        if dev_scores["macro_f1"] > best_f1:
            best_f1, best_epoch = dev_scores["macro_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.time() - start

    model.load_state_dict(best_state)
    probs = {split: predict_probs(model, eval_loaders[split], device) for split in ("dev", "test")}
    final = {split: score(rows[split], probs[split], label_ids) for split in ("dev", "test")}

    model_id = f"distilbert-banking77-seed{args.seed}-epoch{best_epoch}"
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.checkpoint_dir)
    tokenizer.save_pretrained(args.checkpoint_dir)

    for split in ("dev", "test"):
        export_predictions(args.out / f"predictions_{split}.json", rows[split], probs[split], intent_names,
                           model_id, hashes[split], hashes["train"], args.top_k)

    matrix = pd.DataFrame(
        confusion_matrix([r["label"] for r in rows["test"]], probs["test"].argmax(axis=1), labels=label_ids),
        index=intent_names, columns=intent_names)
    matrix.to_csv(args.out / "confusion_matrix.csv", index_label="true_intent")

    metrics = {
        "model": "Fine-tuned DistilBERT",
        "model_id": model_id,
        "base_model": args.model,
        "revision": args.revision,
        "hyperparameters": {k: getattr(args, k) for k in
                            ("epochs", "lr", "batch_size", "max_length", "warmup_ratio", "weight_decay", "seed")},
        "best_epoch": best_epoch,
        "device": str(device),
        "train_seconds": round(train_seconds, 1),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "scikit_learn": sklearn.__version__},
        "split_sha256": hashes,
        "train_examples": len(train_rows),
        "dev_examples": len(rows["dev"]),
        "test_examples": len(rows["test"]),
        "dev_accuracy": final["dev"]["accuracy"],
        "dev_macro_f1": final["dev"]["macro_f1"],
        "test_accuracy": final["test"]["accuracy"],
        "test_macro_f1": final["test"]["macro_f1"],
        "history": history,
    }
    report = json.dumps(metrics, indent=2)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
