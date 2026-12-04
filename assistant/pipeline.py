"""The end-to-end pipeline: intent classifier -> filtered dense retrieval -> BGE reranking -> hand-off check ->
grounded reply with citations.

    pipe = Pipeline.from_paths(index_dir, classifier_dir, embed_model_path=..., reranker_model_path=...)
    decision = pipe.retrieve(["My card was stolen"])[0]      # no LLM: intents, top entries, scores, hand-off
    result = pipe.answer("My card was stolen")              # adds the reply from assistant.generate (needs a server)

configs/pipeline.json holds the choices: how many predicted intents the filter keeps, whether to rerank, and the
hand-off thresholds tuned on BANKING77-OOS (scripts/eval_handoff.py). A query is handed off before the LLM when the
classifier's top probability or the best reranker score is below its threshold; the LLM can still hand off when the
entries don't answer the question (Reply.handoff).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import generate as gen
from .intent import IntentClassifier
from .reranker import BGEReranker
from .retrieval import FAQRetriever
from .retrieval_data import REPO
from .retrieval_filters import IntentFilter

DEFAULT_CONFIG = REPO / "configs" / "pipeline.json"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1:
        raise ValueError("Unsupported pipeline config")
    return cfg


def handoff_decision(confidence: float, reranker_top: float | None, thresholds: dict,
                     has_entries: bool = True) -> str | None:
    """The reason to hand off before the LLM, or None. Thresholds that are null are not applied."""
    if not has_entries:
        return "no_candidates"
    a, b = thresholds.get("min_classifier_confidence"), thresholds.get("min_reranker_score")
    if a is not None and confidence < a:
        return "low_classifier_confidence"
    if b is not None and reranker_top is not None and reranker_top < b:
        return "low_reranker_score"
    return None


class Pipeline:
    def __init__(self, classifier: IntentClassifier, retriever: FAQRetriever, config: dict,
                 client: gen.QwenClient | None = None):
        self.classifier, self.retriever, self.config, self.client = classifier, retriever, config, client

    @classmethod
    def from_paths(cls, index_dir, classifier_dir, *, embed_model_path=None, reranker_model_path=None,
                   device: str = "auto", offline: bool = True, config_path: Path = DEFAULT_CONFIG,
                   client: gen.QwenClient | None = None) -> "Pipeline":
        cfg = load_config(config_path)
        reranker = (BGEReranker(device=device, model_path=Path(reranker_model_path) if reranker_model_path else None,
                                offline=offline) if cfg["rerank"] else None)
        policy = IntentFilter(mode="predicted", top_k=cfg["intent_top_k"]) if cfg["intent_top_k"] else None
        retriever = FAQRetriever(index_dir, device=device, offline=offline, intent_filter=policy, reranker=reranker,
                                 model_path=Path(embed_model_path) if embed_model_path else None)
        return cls(IntentClassifier(classifier_dir, device=device), retriever, cfg, client)

    def retrieve(self, queries: list[str], thresholds: dict | None = None) -> list[dict]:
        """Everything up to the LLM, for a batch of queries. thresholds=None uses the config's; {} applies none."""
        thresholds = self.config["handoff"] if thresholds is None else thresholds
        t0 = time.perf_counter()
        predictions = self.classifier.predict(queries, top_k=max(5, self.config["intent_top_k"] or 0))
        t1 = time.perf_counter()
        results = self.retriever.search_many(queries, top_k=self.config["top_k"],
                                             candidate_k=self.config["candidate_k"],
                                             predictions=predictions if self.retriever.intent_filter else None)
        t2 = time.perf_counter()
        out = []
        for query, pred, res in zip(queries, predictions, results):
            confidence = pred.ranked[0][1]
            scores = [e["reranker_score"] for e in res.entries if e.get("reranker_score") is not None]
            top = max(scores) if scores else None
            reason = handoff_decision(confidence, top, thresholds, bool(res.entries))
            out.append({"query": query, "intents": pred.to_list(), "classifier_confidence": confidence,
                        "reranker_top": top, "retrieval_top": res.entries[0]["retrieval_score"] if res.entries else None,
                        "entries": res.entries, "filter_info": res.filter_info, "kb_version": res.kb_version,
                        "handoff": reason is not None, "handoff_reason": reason,
                        "timings_ms": {"classify": round((t1 - t0) * 1000 / len(queries), 1),
                                       **{k: v for k, v in res.timings_ms.items()},
                                       "batch_total": round((t2 - t0) * 1000 / len(queries), 1)}})
        return out

    def answer(self, query: str, *, prompt: str = gen.PROMPT) -> dict:
        """The full pipeline for one query: retrieval, the hand-off check, and the grounded reply."""
        t0 = time.perf_counter()
        decision = self.retrieve([query])[0]
        reply = None
        if not decision["handoff"]:
            client = self.client or gen.QwenClient.from_env()
            reply = gen.generate(query, decision["entries"], client, prompt=prompt)
            if reply.handoff:
                decision["handoff"], decision["handoff_reason"] = True, "llm_not_answerable"
        decision["reply"] = None if reply is None else reply.to_dict()
        decision["timings_ms"]["end_to_end"] = round((time.perf_counter() - t0) * 1000, 1)
        return decision

    def get_entry(self, entry_id: str) -> dict:
        return self.retriever.get_entry(entry_id)

    def close(self) -> None:
        self.retriever.close()
        if self.retriever.reranker is not None:
            self.retriever.reranker.close()
