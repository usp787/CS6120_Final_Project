"""Behavioral tests for reranking, exact filtering and classifier hand-off files."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from assistant.retrieval import FAQRetriever
from assistant.retrieval_backends import DenseBackend, build_faiss_index, build_index
from assistant.retrieval_data import (coverage_report, load_config, read_jsonl, sha256_file,
                                     verify_artifact, write_json, write_jsonl, write_manifest)
from assistant.retrieval_filters import IntentFilter, IntentPrediction, load_predictions
from scripts.eval_retrieval import evaluate
from scripts.compare_retrieval import compare


class FakeReranker:
    metadata = {"enabled": True, "model": {"kind": "test-double"}, "score_type": "raw_logit"}

    def __init__(self):
        self.pairs = []
        self.closed = False

    def score(self, pairs):
        self.pairs.extend(pairs)
        return [8.0 if entry["id"] == "e3" else -2.0 for query, entry in pairs]

    def close(self):
        self.closed = True


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.entries = [
            {"id": key, "question": question, "answer": f"Full answer for {key}.",
             "source": "test", "intents": [intent] if intent else []}
            for key, question, intent in [
                ("e1", "How to activate a card?", "activate"),
                ("e2", "Freeze my lost stolen card", "lost"),
                ("e3", "Close my bank account", "close"),
                ("e4", "ATM swallowed my debit card", "swallowed"),
                ("e5", "Apply for a mortgage", None)]]
        self.names = {"activate", "lost", "close", "swallowed", "missing"}
        self.queries = [{"id": "q1", "query": "freeze my lost card", "intent": "lost"},
                        {"id": "q2", "query": "close my bank account", "intent": "close"},
                        {"id": "q3", "query": "an uncovered request", "intent": "missing"}]
        _, relevance = coverage_report(self.entries, sorted(self.names), {"dev": self.queries})
        write_jsonl(self.data / "faq.jsonl", self.entries)
        write_jsonl(self.data / "dev.jsonl", self.queries)
        write_jsonl(self.data / "train.jsonl", [{"id": "t1", "query": "training only", "intent": "close"}])
        write_json(self.data / "relevance.json", relevance)
        write_manifest(self.data, {"kind": "retrieval_data", "kb_version": sha256_file(self.data / "faq.jsonl"),
                                   "intent_names": sorted(self.names)},
                       ["faq.jsonl", "dev.jsonl", "train.jsonl", "relevance.json"])
        self.index = self.root / "index"
        build_index(self.data, self.index, "bm25", load_config())

    def tearDown(self):
        self.temp.cleanup()

    def prediction_file(self):
        return {"schema_version": 1, "kind": "intent_predictions", "model_id": "test-fixture-not-a-classifier",
                "query_file_sha256": sha256_file(self.data / "dev.jsonl"),
                "train_query_file_sha256": sha256_file(self.data / "train.jsonl"),
                "predictions": [{"id": q["id"], "query": q["query"],
                                 "intents": [{"intent": "close", "probability": 0.9}]} for q in self.queries]}

    def load(self, value):
        path = self.root / "predictions.json"
        write_json(path, value)
        return load_predictions(path, self.queries, self.names,
            query_file_sha256=sha256_file(self.data / "dev.jsonl"),
            train_query_file_sha256=sha256_file(self.data / "train.jsonl"))

    def test_rerank_before_top_k_preserves_scores_answers_and_stable_ties(self):
        fake = FakeReranker()
        with FAQRetriever(self.index) as baseline, FAQRetriever(self.index, reranker=fake) as reranked:
            before = baseline.search("freeze my lost card", top_k=1)
            result = reranked.search("freeze my lost card", top_k=1)
            self.assertEqual(before.entries[0]["id"], "e2")
            self.assertEqual(result.entries[0]["id"], "e3")
            self.assertEqual(result.entries[0]["answer"], "Full answer for e3.")
            self.assertEqual(len(fake.pairs), 5)  # Scores all candidates, not just the former top-1.
            initial = sorted(result.ranked_hits, key=lambda hit: hit["initial_rank"])
            self.assertEqual([hit["id"] for hit in initial], [hit["id"] for hit in before.ranked_hits])
            self.assertEqual([hit["retrieval_score"] for hit in initial],
                             [hit["retrieval_score"] for hit in before.ranked_hits])
            self.assertEqual([hit["initial_rank"] for hit in result.ranked_hits[1:]],
                             sorted(hit["initial_rank"] for hit in result.ranked_hits[1:]))
            result.entries[0]["intents"].append("changed")
            self.assertEqual(reranked.get_entry("e3")["intents"], ["close"])

    def test_exact_bm25_prefilter_can_find_hit_outside_global_top_k(self):
        pred = IntentPrediction((("close", 0.9),))
        with FAQRetriever(self.index, intent_filter=IntentFilter()) as retriever:
            result = retriever.search("freeze my lost card", top_k=1, candidate_k=1, prediction=pred)
        self.assertEqual([e["id"] for e in result.entries], ["e3"])
        self.assertTrue(result.filter_info["applied"])
        self.assertEqual(result.filter_info["eligible_count"], 1)

    def test_batch_predictions_stay_aligned_and_top_k_is_a_union(self):
        with FAQRetriever(self.index, intent_filter=IntentFilter(top_k=2)) as retriever:
            results = retriever.search_many(["card", "card", "card"], predictions=[
                IntentPrediction((("close", 0.8),)),
                IntentPrediction((("lost", 0.6), ("activate", 0.3))),
                IntentPrediction((("close", 0.7),))])
        self.assertEqual([h["id"] for h in results[0].ranked_hits], ["e3"])
        self.assertEqual({h["id"] for h in results[1].ranked_hits}, {"e1", "e2"})
        self.assertEqual(results[0].ranked_hits, results[2].ranked_hits)

    def test_low_confidence_falls_back_to_full_corpus_including_untagged(self):
        with FAQRetriever(self.index, intent_filter=IntentFilter(min_confidence=0.7)) as retriever:
            result = retriever.search("apply mortgage", prediction=IntentPrediction((("lost", 0.4),)))
        self.assertEqual(result.entries[0]["id"], "e5")
        self.assertEqual(result.filter_info["fallback_reason"], "low_classifier_confidence")
        self.assertEqual(result.filter_info["eligible_count"], 5)

    def test_no_matching_faqs_can_handoff_without_scoring_candidates(self):
        fake = FakeReranker()
        with FAQRetriever(self.index, intent_filter=IntentFilter(fallback="handoff"), reranker=fake) as retriever:
            result = retriever.search("missing", prediction=IntentPrediction((("missing", 1.0),)))
        self.assertTrue(result.handoff)
        self.assertEqual(result.handoff_reason, "no_matching_faqs")
        self.assertEqual(result.entries, [])
        self.assertEqual(fake.pairs, [])

    def test_predictions_cannot_be_silently_missing_or_ignored(self):
        with FAQRetriever(self.index, intent_filter=IntentFilter()) as retriever:
            with self.assertRaisesRegex(ValueError, "one prediction"):
                retriever.search("query")
        with FAQRetriever(self.index) as retriever:
            with self.assertRaisesRegex(ValueError, "disabled"):
                retriever.search("query", prediction=IntentPrediction((("close", 1.0),)))

    def test_bad_reranker_output_is_an_error_not_a_handoff(self):
        fake = FakeReranker()
        with FAQRetriever(self.index, reranker=fake) as retriever:
            for scores in ([], [float("nan")] * 5):
                fake.score = Mock(return_value=scores)
                with self.assertRaisesRegex(ValueError, "invalid scores"):
                    retriever.search("card")

    def test_prediction_file_can_disagree_with_gold_without_being_replaced(self):
        predictions, metadata = self.load(self.prediction_file())
        self.assertEqual(predictions["q1"].ranked, (("close", 0.9),))  # Gold intent is lost.
        self.assertEqual(metadata["model_id"], "test-fixture-not-a-classifier")

    def test_prediction_file_rejects_misalignment_leakage_metadata_and_bad_taxonomy(self):
        original = self.prediction_file()
        variants = []
        bad = copy.deepcopy(original); bad["predictions"][0]["query"] = "different"; variants.append(bad)
        bad = copy.deepcopy(original); bad["predictions"].pop(); variants.append(bad)
        bad = copy.deepcopy(original); bad["predictions"].append(bad["predictions"][0]); variants.append(bad)
        bad = copy.deepcopy(original); bad["train_query_file_sha256"] = "official-train-includes-dev"; variants.append(bad)
        bad = copy.deepcopy(original); bad["query_file_sha256"] = "another-split"; variants.append(bad)
        bad = copy.deepcopy(original); bad["predictions"][0]["intents"][0]["intent"] = "typo"; variants.append(bad)
        for value in variants:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load(value)

    def test_evaluation_pairs_initial_and_final_metrics_and_marks_scope(self):
        out = self.root / "eval"
        fake = FakeReranker()
        with patch("scripts.eval_retrieval.BGEReranker", return_value=fake):
            report = evaluate(self.index, self.data, out, rerank=True, query_scope="covered", batch_size=2)
        self.assertEqual(report["full_split_queries"], 3)
        self.assertEqual(report["metrics"]["queries"], 2)
        self.assertEqual(report["initial_retrieval_metrics"]["covered_queries"]["hit@1"], 1.0)
        self.assertEqual(report["metrics"]["covered_queries"]["hit@1"], 0.5)
        self.assertTrue(fake.closed)
        self.assertEqual(len(read_jsonl(out / "per_query.jsonl")), 2)
        verify_artifact(out, "retrieval_evaluation")

    def test_predicted_eval_uses_supplied_predictions_and_oracle_is_separate(self):
        value = self.prediction_file()
        path = self.root / "predictions.json"
        write_json(path, value)
        predicted = evaluate(self.index, self.data, self.root / "predicted", filter_mode="predicted",
                             predictions_file=path, query_scope="covered")
        oracle = evaluate(self.index, self.data, self.root / "oracle", filter_mode="oracle", query_scope="covered")
        self.assertEqual(predicted["metrics"]["covered_queries"]["hit@1"], 0.5)
        self.assertFalse(predicted["oracle_is_diagnostic"])
        self.assertEqual(oracle["metrics"]["covered_queries"]["hit@1"], 1.0)
        self.assertTrue(oracle["oracle_is_diagnostic"])
        with self.assertRaisesRegex(ValueError, "requires --predictions"):
            evaluate(self.index, self.data, self.root / "invalid", filter_mode="predicted")

    def test_comparison_rejects_mixed_populations_unless_explicitly_covered_only(self):
        full, covered = self.root / "full", self.root / "covered"
        evaluate(self.index, self.data, full)
        evaluate(self.index, self.data, covered, query_scope="covered")
        with self.assertRaisesRegex(ValueError, "same FAQ/data/split"):
            compare([full, covered], self.root / "bad-comparison")
        result = compare([full, covered], self.root / "comparison", covered_only=True)
        self.assertEqual([r["metrics"]["queries"] for r in result["runs"]], [2, 2])
        self.assertEqual(result["runs"][0]["metrics"], result["runs"][1]["metrics"])


class Stage2InvariantTests(unittest.TestCase):
    def test_probability_validation(self):
        invalid = [(), (("a", 0.3), ("b", 0.8)), (("a", 0.8), ("a", 0.1)),
                   (("a", 0.7), ("b", 0.6)), (("a", float("nan")),), (("a", True),), ((" ", 1.0),)]
        for ranked in invalid:
            with self.subTest(ranked=ranked), self.assertRaises(ValueError):
                IntentPrediction(ranked)

    def test_exact_dense_prefilter_and_empty_or_invalid_subsets(self):
        vectors = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
        query = vectors[:1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.save(path / "vectors.npy", vectors)
            build_faiss_index(path / "vectors.npy", path / "index.faiss")
            backend = DenseBackend(path / "index.faiss")
            try:
                self.assertEqual(backend.search(query, 1)[0][0][0], 0)
                self.assertEqual(backend.search(query, 50, allowed_rows=[2]), [[(2, 0.0)]])
                self.assertEqual(backend.search(query, 50, allowed_rows=[]), [[]])
                for rows in ([3], [-1], [1, 1]):
                    with self.assertRaises(ValueError):
                        backend.search(query, 1, allowed_rows=rows)
            finally:
                backend.close()
