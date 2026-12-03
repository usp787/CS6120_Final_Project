"""Consume classifier predictions without training or importing a classifier."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .retrieval_data import sha256_file


@dataclass(frozen=True)
class IntentPrediction:
    # Ordered classifier top intents; probabilities need not sum to one for a truncated list.
    ranked: tuple[tuple[str, float], ...]

    def __post_init__(self):
        ranked = tuple(tuple(item) for item in self.ranked)
        if not ranked:
            raise ValueError("Prediction must contain at least one intent")
        names, probabilities = [], []
        for item in ranked:
            if len(item) != 2:
                raise ValueError("Expected (intent, probability) pairs")
            name, probability = item
            if not isinstance(name, str) or not name.strip() or name != name.strip():
                raise ValueError("Prediction needs nonempty, unpadded intent names")
            if (type(probability) not in {int, float} or not math.isfinite(probability)
                    or not 0 <= probability <= 1):
                raise ValueError("Intent probabilities must be finite numbers between 0 and 1")
            names.append(name)
            probabilities.append(float(probability))
        if len(set(names)) != len(names) or probabilities != sorted(probabilities, reverse=True):
            raise ValueError("Predicted intents must be unique and sorted by descending probability")
        if sum(probabilities) > 1 + 1e-6:
            raise ValueError("Top-intent probabilities cannot sum to more than one")
        object.__setattr__(self, "ranked", tuple(zip(names, probabilities)))

    def to_list(self) -> list[dict]:
        return [{"intent": name, "probability": probability} for name, probability in self.ranked]


class IntentFilter:
    def __init__(self, *, mode: str = "predicted", top_k: int = 3, min_confidence: float = 0.0,
                 fallback: str = "unfiltered"):
        if mode not in {"predicted", "oracle"}:
            raise ValueError("Intent filter mode must be predicted or oracle")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("intent_top_k must be a positive integer")
        if (type(min_confidence) not in {int, float} or not math.isfinite(min_confidence)
                or not 0 <= min_confidence <= 1):
            raise ValueError("Intent minimum confidence must be between 0 and 1")
        if fallback not in {"unfiltered", "handoff"}:
            raise ValueError("Intent fallback must be unfiltered or handoff")
        self.metadata = {"mode": mode, "top_k": top_k, "min_confidence": min_confidence,
                         "fallback": fallback, "include_untagged": False,
                         "oracle_is_diagnostic": mode == "oracle"}

    def plan(self, prediction: IntentPrediction, rows_by_intent: dict[str, list[int]],
             corpus_size: int) -> tuple[list[int] | None, dict]:
        if not isinstance(prediction, IntentPrediction):
            raise ValueError("A validated IntentPrediction is required for each filtered query")
        selected = [name for name, _ in prediction.ranked[:self.metadata["top_k"]]]
        confidence = prediction.ranked[0][1]
        eligible = sorted({row for intent in selected for row in rows_by_intent.get(intent, [])})
        reason = ("low_classifier_confidence" if confidence < self.metadata["min_confidence"]
                  else "no_matching_faqs" if not eligible else None)
        fallback = self.metadata["fallback"] if reason else None
        rows = None if fallback == "unfiltered" else [] if fallback == "handoff" else eligible
        info = {**self.metadata, "applied": reason is None, "predictions": prediction.to_list(),
                "selected_intents": selected, "top1_confidence": confidence,
                "matching_count": len(eligible), "eligible_count": corpus_size if rows is None else len(rows),
                "fallback_used": fallback, "fallback_reason": reason}
        return rows, info


def load_predictions(path: Path, queries: list[dict], intent_names: set[str], *,
                     query_file_sha256: str, train_query_file_sha256: str) -> tuple[dict, dict]:
    """Validate a full-split prediction file against the fixed retrieval split.

    The training hash is declared by the exporter, not proof of how a model was trained.
    Gold intents are used only to validate the taxonomy, never to select predictions.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("kind") != "intent_predictions":
        raise ValueError("Expected schema_version=1, kind=intent_predictions")
    if not isinstance(value.get("model_id"), str) or not value["model_id"].strip():
        raise ValueError("Prediction file needs its classifier model_id")
    for key, expected in (("query_file_sha256", query_file_sha256),
                          ("train_query_file_sha256", train_query_file_sha256)):
        if value.get(key) != expected:
            raise ValueError(f"Prediction {key} does not match the prepared retrieval split")
    records = value.get("predictions")
    if not isinstance(records, list):
        raise ValueError("Prediction file must contain a predictions list")
    expected = {q["id"]: q["query"] for q in queries}
    predictions = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError("Each prediction needs a query id")
        key = record["id"]
        if key not in expected or key in predictions or record.get("query") != expected[key]:
            raise ValueError("Prediction query IDs/text must match the split exactly, without duplicates")
        items = record.get("intents")
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise ValueError("Each prediction needs a list of intents with probabilities")
        pred = IntentPrediction(tuple((item.get("intent"), item.get("probability")) for item in items))
        if any(name not in intent_names for name, _ in pred.ranked):
            raise ValueError("Prediction contains an unknown intent label")
        predictions[key] = pred
    if set(predictions) != set(expected):
        raise ValueError("Predictions must cover every query in the selected split")
    metadata = {"model_id": value["model_id"], "file_sha256": sha256_file(path),
                "query_file_sha256": query_file_sha256, "train_query_file_sha256": train_query_file_sha256,
                "training_provenance": "Exporter-declared training split; not independently audited"}
    return predictions, metadata
