"""Unfiltered FAQ retrieval. Does not import classifiers, rerankers or LLM clients."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .retrieval_backends import BM25Backend, DenseBackend, TextEncoder, restore_model
from .retrieval_data import read_jsonl, sha256_file, validate_entries, verify_artifact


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

    def to_dict(self) -> dict:
        return asdict(self)


class FAQRetriever:
    def __init__(self, index_dir: str | Path, *, device: str = "auto", model_path: str | Path | None = None,
                 offline: bool = False, batch_size: int | None = None):
        directory = Path(index_dir)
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

    def search(self, query: str, *, top_k: int | None = None, candidate_k: int | None = None) -> RetrievalResult:
        return self.search_many([query], top_k=top_k, candidate_k=candidate_k)[0]

    def search_many(self, queries: list[str], *, top_k: int | None = None,
                    candidate_k: int | None = None) -> list[RetrievalResult]:
        top_k = self.config["top_k"] if top_k is None else top_k
        candidate_k = max(self.config["candidate_k"], top_k) if candidate_k is None else candidate_k
        if type(top_k) is not int or type(candidate_k) is not int or not 1 <= top_k <= candidate_k:
            raise ValueError("Require positive integer top_k <= candidate_k")
        if any(not isinstance(q, str) or not q.strip() for q in queries):
            raise ValueError("Queries must be nonempty strings")
        if not queries:
            return []
        t0 = time.perf_counter()
        inputs = [q.strip() for q in queries]
        if self.encoder is not None:
            inputs = self.encoder.encode(inputs, self.batch_size, queries=True)
        encoded = time.perf_counter()
        rankings = self.backend.search(inputs, candidate_k)
        searched = time.perf_counter()
        results = []
        for query, rows in zip(queries, rankings):
            hits = [{"id": self._entries[i]["id"], "retrieval_score": score,
                     "retrieval_score_type": self.backend.score_type, "reranker_score": None,
                     "initial_rank": rank, "final_rank": rank} for rank, (i, score) in enumerate(rows, 1)]
            entries = [{**self.get_entry(hit["id"]), **hit} for hit in hits[:top_k]]
            results.append(RetrievalResult(query=query, kb_version=self.kb_version, backend=self.backend_name,
                entries=entries, ranked_hits=hits, filter_info={"mode": "none", "eligible_count": len(self._entries)},
                timings_ms={}, timing_mode="single" if len(queries) == 1 else "batch_amortized",
                handoff=not bool(entries), handoff_reason="no_candidates" if not entries else None))
        end = time.perf_counter()
        timing = {"encode": (encoded - t0) * 1000 / len(queries),
                  "search": (searched - encoded) * 1000 / len(queries),
                  "total": (end - t0) * 1000 / len(queries)}
        for result in results:
            result.timings_ms = {k: round(v, 3) for k, v in timing.items()}
        return results
