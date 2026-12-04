#!/usr/bin/env python3
"""Tune and test the hand-off thresholds on BANKING77-OOS (CPU only).

Reads scripts/retrieve_batch.py outputs for the valid and test queries of the 50-intent system. A query should go to
a human agent when it is out of scope (kind id_oos or ood_oos). Rules compared, each with thresholds chosen on valid
to maximize hand-off F1, then applied unchanged to test:

- classifier: hand off if the classifier's top probability < a
- reranker:   hand off if the best reranker score < b
- either:     hand off if either is below its threshold

Writes summary.json (AUROC of each signal, per-rule thresholds and valid/test metrics, the rule picked on valid) and
thresholds.json, the values for configs/pipeline.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def load(path: Path) -> dict:
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    return {"recs": recs,
            "p": np.array([r["classifier_confidence"] for r in recs]),
            "r": np.array([-np.inf if r["reranker_top"] is None else r["reranker_top"] for r in recs]),
            "pos": np.array([r["kind"] != "in_scope" for r in recs]),
            "kind": np.array([r["kind"] for r in recs]),
            "top1": np.array([r["top1_relevant"] for r in recs]),
            "top3": np.array([r["top3_relevant"] for r in recs])}


def metrics(d: dict, handoff: np.ndarray) -> dict:
    pos, kind = d["pos"], d["kind"]
    tp, fp, fn = int((handoff & pos).sum()), int((handoff & ~pos).sum()), int((~handoff & pos).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    ins = ~pos
    return {"handoff_precision": round(precision, 4), "handoff_recall": round(recall, 4),
            "handoff_f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
            "accuracy": round(float((handoff == pos).mean()), 4),
            "recall_id_oos": round(float(handoff[kind == "id_oos"].mean()), 4),
            "recall_ood_oos": round(float(handoff[kind == "ood_oos"].mean()), 4),
            "in_scope_handed_off": round(float(handoff[ins].mean()), 4),
            "in_scope_answered_top1_relevant": round(float((~handoff & d["top1"])[ins].mean()), 4),
            "in_scope_answered_top3_relevant": round(float((~handoff & d["top3"])[ins].mean()), 4),
            "n": int(len(pos)), "n_out_of_scope": int(pos.sum())}


def candidates(x: np.ndarray) -> np.ndarray:
    finite = x[np.isfinite(x)]
    return np.unique(np.concatenate([[-np.inf], np.quantile(finite, np.linspace(0, 1, 201))])) if len(finite) else \
        np.array([-np.inf])


def auroc(pos: np.ndarray, signal: np.ndarray) -> float:
    """AUROC of "low signal means out of scope"; a missing score (-inf, no candidates) ranks lowest."""
    x = signal.copy()
    finite = x[np.isfinite(x)]
    x[~np.isfinite(x)] = (finite.min() - 1.0) if len(finite) else 0.0
    return round(float(roc_auc_score(pos, -x)), 4)


def f1(handoff: np.ndarray, pos: np.ndarray) -> float:
    tp = (handoff & pos).sum()
    return 2 * tp / (handoff.sum() + pos.sum()) if handoff.sum() + pos.sum() else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--valid", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    va, te = load(args.valid), load(args.test)

    rules = {}
    ca, cb = candidates(va["p"]), candidates(va["r"])
    best = max(((f1(va["p"] < a, va["pos"]), a) for a in ca))
    rules["classifier"] = {"min_classifier_confidence": float(best[1]), "min_reranker_score": None}
    if np.isfinite(va["r"]).any():
        best = max(((f1(va["r"] < b, va["pos"]), b) for b in cb))
        rules["reranker"] = {"min_classifier_confidence": None, "min_reranker_score": float(best[1])}
        grid = [(f1((va["p"] < a) | (va["r"] < b), va["pos"]), a, b) for a in ca for b in cb]
        best = max(grid)
        rules["either"] = {"min_classifier_confidence": float(best[1]), "min_reranker_score": float(best[2])}

    def apply(d, t):
        h = np.zeros(len(d["p"]), dtype=bool)
        if t["min_classifier_confidence"] is not None:
            h |= d["p"] < t["min_classifier_confidence"]
        if t["min_reranker_score"] is not None:
            h |= d["r"] < t["min_reranker_score"]
        return h

    for t in rules.values():   # -inf means "never" for this signal: store null
        for k in ("min_classifier_confidence", "min_reranker_score"):
            if t[k] is not None and not np.isfinite(t[k]):
                t[k] = None
    report = {"auroc": {"classifier_confidence": {s: auroc(d["pos"], d["p"])
                                                  for s, d in (("valid", va), ("test", te))}},
              "rules": {}, "never_hand_off": {"test": metrics(te, np.zeros(len(te["p"]), dtype=bool))}}
    if np.isfinite(va["r"]).any():
        report["auroc"]["reranker_top"] = {s: auroc(d["pos"], d["r"])
                                           for s, d in (("valid", va), ("test", te))}
    for name, t in rules.items():
        report["rules"][name] = {"thresholds": t, "valid": metrics(va, apply(va, t)), "test": metrics(te, apply(te, t))}
    picked = max(report["rules"], key=lambda n: report["rules"][n]["valid"]["handoff_f1"])
    report["picked_on_valid"] = picked
    thresholds = {**rules[picked], "rule": picked, "tuned_on": "BANKING77-OOS valid, hand-off F1",
                  "valid_files": [str(args.valid)]}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"auroc": report["auroc"], "picked": picked, "thresholds": rules[picked],
                      "test": report["rules"][picked]["test"]}, indent=2))


if __name__ == "__main__":
    main()
