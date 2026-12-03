"""Pinned BGE cross-encoder. Scores are raw logits, not calibrated confidence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .retrieval_backends import resolve_model
from .retrieval_data import REPO, document_text

DEFAULT_RERANK_CONFIG = REPO / "configs/reranking.json"


def load_rerank_config(path: Path = DEFAULT_RERANK_CONFIG) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1 or cfg.get("repo_id") != "BAAI/bge-reranker-v2-m3":
        raise ValueError("Expected the BGE v2-m3 reranker configuration")
    if not isinstance(cfg.get("revision"), str) or not cfg["revision"].strip():
        raise ValueError("Reranker needs an explicit model revision")
    if cfg.get("document_text") not in {"question", "question_answer"}:
        raise ValueError("Reranker document_text must be question or question_answer")
    for key in ("max_length", "batch_size"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"Reranker {key} must be a positive integer")
    if cfg.get("dtype") not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported reranker dtype")
    return cfg


class BGEReranker:
    def __init__(self, *, config_path: Path = DEFAULT_RERANK_CONFIG, device: str = "auto",
                 model_path: Path | None = None, offline: bool = False, batch_size: int | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.config = load_rerank_config(config_path)
        self.batch_size = self.config["batch_size"] if batch_size is None else batch_size
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("Reranker batch_size must be a positive integer")
        path, record = resolve_model(self.config, model_path, self.config["revision"], offline)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = str(torch.device(device))
        load_device = "cpu" if torch.device(device).type == "mps" else device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, dtype=getattr(torch, self.config["dtype"]))
        self.model.to(load_device)
        if load_device != device:
            self.model.to(device)
        self.model.eval()
        if self.model.config.num_labels != 1:
            raise ValueError("Expected a single relevance logit from the BGE reranker")
        self.metadata = {"enabled": True, "model": record, "config": self.config,
                         "batch_size": self.batch_size, "device": self.device,
                         "score_type": "raw_logit", "calibrated": False}

    def score(self, pairs: list[tuple[str, dict]]) -> list[float]:
        """Score (query, full FAQ entry) pairs, retaining input order."""
        import torch

        if not pairs:
            return []
        texts = [(query, document_text(entry, self.config["document_text"])) for query, entry in pairs]
        scores = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                inputs = self.tokenizer(batch, padding=True, truncation=True,
                                        max_length=self.config["max_length"], return_tensors="pt")
                logits = self.model(**inputs.to(self.device), return_dict=True).logits
                if tuple(logits.shape) != (len(batch), 1):
                    raise ValueError("Unexpected reranker output dimensions")
                scores.extend(logits[:, 0].float().cpu().tolist())
        if not np.isfinite(scores).all():
            raise ValueError("Reranker returned non-finite scores")
        return scores

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
