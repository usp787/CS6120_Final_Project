"""Ranking metrics with explicit denominators for incomplete FAQ coverage."""
from __future__ import annotations


def query_metrics(ranked_ids: list[str], relevant_ids: set[str], ks: tuple[int, ...] = (1, 3, 10),
                  mrr_k: int = 10) -> dict:
    if not ks or any(k < 1 for k in ks) or mrr_k < 1:
        raise ValueError("Metric cutoffs must be positive")
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("A ranking cannot contain duplicate FAQ IDs")
    metrics = {"has_relevant_faq": bool(relevant_ids), "relevant_count": len(relevant_ids)}
    for k in ks:
        found = len(set(ranked_ids[:k]) & relevant_ids)
        metrics[f"hit@{k}"] = float(found > 0)
        metrics[f"recall@{k}"] = found / len(relevant_ids) if relevant_ids else None
    metrics[f"mrr@{mrr_k}"] = next((1.0 / rank for rank, entry_id in enumerate(ranked_ids[:mrr_k], 1)
                                      if entry_id in relevant_ids), 0.0)
    return metrics


def summarize(rows: list[dict]) -> dict:
    """Recall excludes undefined (zero-positive) queries; all-query hit/MRR keep them as zeros."""
    covered = [row for row in rows if row["has_relevant_faq"]]
    keys = [key for key in rows[0] if key.startswith(("hit@", "recall@", "mrr@"))] if rows else []

    def averages(selected: list[dict], metric_keys: list[str]) -> dict:
        return {key: sum(row[key] for row in selected) / len(selected) if selected else None for key in metric_keys}

    return {"queries": len(rows), "queries_with_relevant_faq": len(covered),
            "queries_without_relevant_faq": len(rows) - len(covered),
            "coverage": len(covered) / len(rows) if rows else None,
            "all_queries": averages(rows, [k for k in keys if not k.startswith("recall@")]),
            "covered_queries": averages(covered, keys)}
