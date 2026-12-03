"""FAQ retrieval with optional intent predictions and an injected reranker.

Does not train/import a classifier or call an LLM. Existing indexes remain usable.
"""
from __future__ import annotations

import copy
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .retrieval_backends import BM25Backend, DenseBackend, TextEncoder, restore_model
from .retrieval_data import read_jsonl, sha256_file, validate_entries, verify_artifact
from .retrieval_filters import IntentFilter, IntentPrediction


@dataclass
class RetrievalResult:
    query: str
    kb_version: str
    backend: str
    entries: list[dict]             # Full Top-k FAQ records, in exactly the order a future generator will see.
    ranked_hits: list[dict]         # Compact candidate ranking; retain enough ranks for retrieval evaluation.
    filter_info: dict
    timings_ms: dict
    timing_mode: str                # Batch timings are amortized, not per-request latency measurements.
    handoff: bool = False           # No score threshold yet; an empty candidate set is the only hand-off.
    handoff_reason: str | None = None
    rerank_info: dict = field(default_factory=lambda: {"enabled": False})

    def to_dict(self) -> dict:
        return asdict(self)


class FAQRetriever:
    def __init__(self, index_dir: str | Path, *, device: str = "auto", model_path: str | Path | None = None,
                 offline: bool = False, batch_size: int | None = None,
                 intent_filter: IntentFilter | None = None, reranker=None):
        directory = Path(index_dir)
        self.intent_filter = intent_filter
        self.reranker = reranker  # Caller-owned: can be shared across multiple retrieval backends.
        self.manifest = verify_artifact(directory, "retrieval_index")
        self.backend_name = self.manifest["backend"]
        self.kb_version = self.manifest["kb_version"]
        self.config = self.manifest["config"]
        if self.manifest.get("filter_mode") != "none":
            raise ValueError("This implementation supports unfiltered indexes only")
        if sha256_file(directory / "faq.jsonl") != self.kb_version:
            raise ValueError("FAQ snapshot does not match kb_version")
        self._entries = validate_entries(read_jsonl(directory / "faq.jsonl"))
        self._by_id = {e["id"]: e for e in self._entries}
        self._rows_by_intent = defaultdict(list)
        for row, entry in enumerate(self._entries):
            for intent in entry["intents"]:
                self._rows_by_intent[intent].append(row)
        row_ids = json.loads((directory / "row_ids.json").read_text(encoding="utf-8"))
        if row_ids != [e["id"] for e in self._entries] or len(row_ids) != self.manifest["n_entries"]:
            raise ValueError("Index row IDs do not match the FAQ snapshot")
        self.batch_size = batch_size if batch_size is not None else self.config["batch_size"]
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.encoder = None
        self.device = "cpu"
        if self.backend_name == "bm25":
            tokens = json.loads((directory / "tokens.json").read_text(encoding="utf-8"))
            if len(tokens) != len(row_ids):
                raise ValueError("BM25 token rows do not match FAQ IDs")
            self.backend = BM25Backend(tokens, self.config["bm25"])
        elif self.backend_name in {"minilm", "qwen"}:
            self.backend = DenseBackend(directory / "index.faiss")
            if self.backend.size != len(row_ids) or self.backend.dimension != self.manifest["dimension"]:
                raise ValueError("FAISS dimensions/row count do not match the manifest")
            override = Path(model_path) if model_path is not None else None
            path = restore_model(self.manifest["model"], override, offline)
            spec = self.config["models"][self.backend_name]
            self.encoder = TextEncoder(path, device, self.config["max_seq_length"], spec["query_prompt_name"])
            if self.encoder.dimension != self.backend.dimension or self.encoder.query_prompt != self.manifest["query_prompt"]:
                raise ValueError("Query encoder dimension/prompt differs from the indexed configuration")
            self.device = self.encoder.device
        else:
            raise ValueError(f"Unknown backend: {self.backend_name}")

    def close(self) -> None:
        if isinstance(self.backend, DenseBackend):
            self.backend.close()
        self.encoder = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def get_entry(self, entry_id: str) -> dict:
        """Resolve a citation against this index's exact FAQ snapshot, not mutable source data."""
        return copy.deepcopy(self._by_id[entry_id])

    def search(self, query: str, *, top_k: int | None = None, candidate_k: int | None = None,
               prediction: IntentPrediction | None = None) -> RetrievalResult:
        predictions = None if prediction is None else [prediction]
        return self.search_many([query], top_k=top_k, candidate_k=candidate_k, predictions=predictions)[0]

    def search_many(self, queries: list[str], *, top_k: int | None = None,
                    candidate_k: int | None = None,
                    predictions: list[IntentPrediction] | None = None) -> list[RetrievalResult]:
        top_k = self.config["top_k"] if top_k is None else top_k
        candidate_k = max(self.config["candidate_k"], top_k) if candidate_k is None else candidate_k
        if type(top_k) is not int or type(candidate_k) is not int or not 1 <= top_k <= candidate_k:
            raise ValueError("Require positive integer top_k <= candidate_k")
        if any(not isinstance(q, str) or not q.strip() for q in queries):
            raise ValueError("Queries must be nonempty strings")
        if self.intent_filter is None and predictions is not None:
            raise ValueError("Predictions supplied but intent filtering is disabled")
        if self.intent_filter is not None and (predictions is None or len(predictions) != len(queries)):
            raise ValueError("Intent filtering requires exactly one prediction per query")
        if not queries:
            return []
        t0 = time.perf_counter()
        plans = [(None, {"mode": "none", "eligible_count": len(self._entries)}) for _ in queries]
        if self.intent_filter is not None:
            plans = [self.intent_filter.plan(pred, self._rows_by_intent, len(self._entries)) for pred in predictions]
        inputs = [q.strip() for q in queries]
        if self.encoder is not None:
            inputs = self.encoder.encode(inputs, self.batch_size, queries=True)
        encoded = time.perf_counter()
        # Queries sharing an eligible set can use a single backend batch. Filtering
        # is inside the search, never a post-filter of the global top-50.
        groups = defaultdict(list)
        for position, (rows, _) in enumerate(plans):
            groups[None if rows is None else tuple(rows)].append(position)
        rankings = [None] * len(queries)
        for rows, positions in groups.items():
            batch = inputs[positions] if self.encoder is not None else [inputs[i] for i in positions]
            found = self.backend.search(batch, candidate_k, allowed_rows=None if rows is None else list(rows))
            if len(found) != len(positions):
                raise ValueError("Backend returned the wrong number of query rankings")
            for position, ranking in zip(positions, found):
                rankings[position] = ranking
        searched = time.perf_counter()
        candidate_hits = []
        pairs = []
        for query, rows in zip(queries, rankings):
            hits = [{"id": self._entries[i]["id"], "retrieval_score": score,
                     "retrieval_score_type": self.backend.score_type, "reranker_score": None,
                     "initial_rank": rank, "final_rank": rank} for rank, (i, score) in enumerate(rows, 1)]
            candidate_hits.append(hits)
            if self.reranker is not None:
                pairs.extend((query.strip(), self._by_id[hit["id"]]) for hit in hits)
        if self.reranker is not None:
            scores = self.reranker.score(pairs)
            if len(scores) != len(pairs) or any(not math.isfinite(score) for score in scores):
                raise ValueError("Reranker returned invalid scores or count")
            offset = 0
            for hits in candidate_hits:
                for hit, score in zip(hits, scores[offset:offset + len(hits)]):
                    hit["reranker_score"] = float(score)
                offset += len(hits)
                hits.sort(key=lambda hit: (-hit["reranker_score"], hit["initial_rank"]))
                for rank, hit in enumerate(hits, 1):
                    hit["final_rank"] = rank
        reranked = time.perf_counter()
        results = []
        for query, hits, (_, filter_info) in zip(queries, candidate_hits, plans):
            entries = [{**self.get_entry(hit["id"]), **hit} for hit in hits[:top_k]]
            results.append(RetrievalResult(query=query, kb_version=self.kb_version, backend=self.backend_name,
                entries=entries, ranked_hits=hits, filter_info=filter_info,
                timings_ms={}, timing_mode="single" if len(queries) == 1 else "batch_amortized",
                handoff=not bool(entries),
                handoff_reason=(filter_info.get("fallback_reason") or "no_candidates") if not entries else None,
                rerank_info={"enabled": False} if self.reranker is None else copy.deepcopy(self.reranker.metadata)))
        end = time.perf_counter()
        timing = {"encode": (encoded - t0) * 1000 / len(queries),
                  "search": (searched - encoded) * 1000 / len(queries),
                  "rerank": (reranked - searched) * 1000 / len(queries),
                  "total": (end - t0) * 1000 / len(queries)}
        for result in results:
            result.timings_ms = {k: round(v, 3) for k, v in timing.items()}
        return results
