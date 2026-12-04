"""Intent classification at query time: a fine-tuned DistilBERT checkpoint (scripts/train_intent_distilbert.py) gives
each query its most likely BANKING77 intents, in the IntentPrediction form the retrieval filter takes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .retrieval_filters import IntentPrediction


class IntentClassifier:
    def __init__(self, checkpoint: str | Path, *, device: str = "auto", max_length: int = 64, batch_size: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device, self.max_length, self.batch_size = device, max_length, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint), local_files_only=True)
        self.model.to(device).eval()
        labels = self.model.config.id2label
        self.intent_names = [labels[i] for i in range(len(labels))]

    def probabilities(self, queries: list[str]) -> np.ndarray:
        """Softmax over all intents, float64, shape (len(queries), number of intents)."""
        import torch

        chunks = []
        with torch.inference_mode():
            for start in range(0, len(queries), self.batch_size):
                batch = self.tokenizer(queries[start:start + self.batch_size], truncation=True,
                                       max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**batch).logits
                chunks.append(torch.softmax(logits.float().cpu().double(), dim=-1).numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, len(self.intent_names)))

    def predict(self, queries: list[str], top_k: int = 5) -> list[IntentPrediction]:
        out = []
        for p in self.probabilities(queries):
            order = np.argsort(-p, kind="stable")[:top_k]
            out.append(IntentPrediction(tuple((self.intent_names[i], float(p[i])) for i in order)))
        return out
