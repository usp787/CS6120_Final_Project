"""Small invariant/metric tests. No downloads, classifiers or LLM requests."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from assistant.retrieval import FAQRetriever
from assistant.retrieval_backends import DenseBackend, TextEncoder, build_faiss_index, build_index, model_fingerprint
from assistant.retrieval_data import (coverage_report, load_config, normalized_text, sha256_file, split_queries,
                                     validate_entries, write_json, write_jsonl, write_manifest)
from assistant.retrieval_metrics import query_metrics, summarize


def entry(entry_id, question, intent):
    return {"id": entry_id, "question": question, "answer": f"Reviewed answer for {entry_id}.",
            "source": "test-fixture", "intents": [intent] if intent else []}


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.entries = validate_entries([
            entry("e3", "How can I close my bank account?", "close"),
            entry("e1", "How do I activate a new card?", "activate"),
            entry("e2", "Freeze my lost stolen card", "lost"),
            entry("e4", "An ATM swallowed my debit card", "swallowed"),
            entry("e5", "Where can I apply for a mortgage?", None),
        ])
        write_jsonl(self.data / "faq.jsonl", self.entries)
        write_manifest(self.data, {"kind": "retrieval_data", "kb_version": sha256_file(self.data / "faq.jsonl"),
                                   "intent_names": ["close", "activate", "lost", "swallowed"],
                                   "n_entries": len(self.entries)}, ["faq.jsonl"])
        self.index = self.root / "index"
        build_index(self.data, self.index, "bm25", load_config())

    def tearDown(self):
        self.temp.cleanup()

    def test_bm25_saved_index_ranking_and_citation_snapshot(self):
        retriever = FAQRetriever(self.index)
        result = retriever.search("freeze my lost card")
        self.assertEqual(result.entries[0]["id"], "e2")
        self.assertEqual(result.entries[0]["answer"], "Reviewed answer for e2.")
        self.assertEqual(result.filter_info, {"mode": "none", "eligible_count": 5})
        self.assertFalse(result.handoff)
        self.assertTrue(all(a["retrieval_score"] >= b["retrieval_score"]
                            for a, b in zip(result.ranked_hits, result.ranked_hits[1:])))
        # Mutable return values must not change the snapshot used by later requests.
        result.entries[0]["intents"].append("wrong")
        self.assertEqual(retriever.get_entry("e2")["intents"], ["lost"])
        self.assertEqual(FAQRetriever(self.index).search("freeze my lost card").ranked_hits, result.ranked_hits)

    def test_untagged_distractor_is_still_searchable(self):
        result = FAQRetriever(self.index).search("apply mortgage")
        self.assertEqual(result.entries[0]["id"], "e5")
        self.assertEqual(result.entries[0]["intents"], [])

    def test_small_corpus_and_invalid_queries(self):
        r = FAQRetriever(self.index)
        self.assertEqual(len(r.search("card", top_k=100, candidate_k=100).entries), 5)
        self.assertEqual(r.search_many([]), [])
        for kwargs in ({"query": " "}, {"query": "card", "top_k": 0},
                       {"query": "card", "top_k": 3, "candidate_k": 2}):
            with self.assertRaises(ValueError):
                r.search(**kwargs)

    def test_modified_snapshot_rejected(self):
        with (self.index / "faq.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            FAQRetriever(self.index)

    def test_reordered_ids_rejected_even_with_updated_checksum(self):
        write_json(self.index / "row_ids.json", [e["id"] for e in reversed(self.entries)])
        manifest = json.loads((self.index / "manifest.json").read_text())
        manifest["files"]["row_ids.json"] = sha256_file(self.index / "row_ids.json")
        write_json(self.index / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "row IDs"):
            FAQRetriever(self.index)

    def test_existing_artifact_is_not_overwritten(self):
        before = sha256_file(self.index / "manifest.json")
        with self.assertRaisesRegex(ValueError, "not empty"):
            build_index(self.data, self.index, "bm25", load_config())
        self.assertEqual(before, sha256_file(self.index / "manifest.json"))


class DataAndMetricTests(unittest.TestCase):
    def test_duplicate_groups_and_test_overlap_do_not_leak(self):
        def q(i, text, intent):
            return {"id": i, "query": text, "intent": intent}
        train = [q("a1", "Lost card", "a"), q("a2", " LOST   CARD ", "a"),
                 q("a3", "Stolen wallet", "a"), q("a4", "freeze card", "a"),
                 q("b1", "activate", "b"), q("b2", "start card", "b"),
                 q("x1", "overlap", "a"), q("x2", "ambiguous", "a"), q("x3", "ambiguous", "b")]
        test = [q("t1", "OVERLAP", "a"), q("t2", "test only", "b")]
        partitions, report = split_queries(train, test, 0.5, 6120)
        train_text = {normalized_text(q["query"]) for q in partitions["train"]}
        dev_text = {normalized_text(q["query"]) for q in partitions["dev"]}
        self.assertFalse(train_text & dev_text)
        self.assertNotIn("overlap", train_text | dev_text)
        self.assertEqual(partitions["test"], test)
        self.assertEqual(report["train_test_overlap_ids_excluded"], ["x1"])
        self.assertEqual(report["ambiguous_train_ids_excluded"], ["x2", "x3"])
        self.assertEqual((partitions, report), split_queries(train, test, 0.5, 6120))
        remaining = {q["id"] for split in ("train", "dev") for q in partitions[split]}
        self.assertEqual(remaining, {"a1", "a2", "a3", "a4", "b1", "b2"})

    def test_faq_validation_and_coverage(self):
        entries = [entry("a", "activate card", "activate"), entry("b", "a mortgage", None)]
        report, relevance = coverage_report(validate_entries(entries, {"activate", "lost"}),
                                            ["activate", "lost"], {"dev": [{"intent": "activate"}, {"intent": "lost"}]})
        self.assertEqual(report["missing_intents"], ["lost"])
        self.assertEqual(report["untagged_distractors"], 1)
        self.assertEqual(report["query_coverage"]["dev"]["fraction"], 0.5)
        self.assertEqual(relevance, {"activate": ["a"], "lost": []})
        for bad in ([], entries + [copy.deepcopy(entries[0])], [entry("x", "q", "unknown")]):
            with self.assertRaises(ValueError):
                validate_entries(bad, {"activate"})

    def test_multiple_positive_metrics_and_uncovered_denominators(self):
        covered = query_metrics(["wrong", "a", "b"], {"a", "b", "c", "d"})
        self.assertEqual(covered["hit@1"], 0)
        self.assertEqual(covered["hit@3"], 1)
        self.assertEqual(covered["recall@3"], 0.5)
        self.assertEqual(covered["mrr@10"], 0.5)
        uncovered = query_metrics(["wrong"], set())
        self.assertIsNone(uncovered["recall@3"])
        report = summarize([covered, uncovered])
        self.assertEqual(report["coverage"], 0.5)
        self.assertEqual(report["all_queries"]["hit@3"], 0.5)
        self.assertEqual(report["covered_queries"]["hit@3"], 1)
        self.assertEqual(report["covered_queries"]["recall@3"], 0.5)
        with self.assertRaises(ValueError):
            query_metrics(["a", "a"], {"a"})

    def test_faiss_scores_match_cosine_and_do_not_return_padding_ids(self):
        rng = np.random.default_rng(6120)
        vectors = rng.normal(size=(7, 4)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        query = vectors[3:4]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.save(path / "vectors.npy", vectors)
            build_faiss_index(path / "vectors.npy", path / "index.faiss")
            backend = DenseBackend(path / "index.faiss")
            try:
                result = backend.search(query, 50)[0]
            finally:
                backend.close()
        expected = query @ vectors.T
        self.assertEqual([i for i, _ in result], np.argsort(-expected[0]).tolist())
        np.testing.assert_allclose([s for _, s in result], np.sort(expected[0])[::-1], atol=1e-6)
        self.assertEqual(len(result), 7)

    def test_encoder_uses_query_prompt_only_on_queries(self):
        encoder = object.__new__(TextEncoder)
        encoder.dimension = 2
        encoder.query_prompt = "Instruct: retrieve banking FAQs\nQuery:"
        encoder.model = Mock()
        encoder.model.encode.return_value = np.array([[1.0, 0.0]])
        encoder.encode(["a question"], 1, queries=True)
        self.assertEqual(encoder.model.encode.call_args.kwargs["prompt"], encoder.query_prompt)
        encoder.encode(["a FAQ"], 1)
        self.assertEqual(encoder.model.encode.call_args.kwargs["prompt"], "")

    def test_model_fingerprint_detects_weight_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text("{}")
            (path / "model.safetensors").write_bytes(b"first weights")
            first = model_fingerprint(path)
            (path / "model.safetensors").write_bytes(b"different weights")
            self.assertNotEqual(first, model_fingerprint(path))

    def test_mps_weights_are_loaded_on_cpu_before_device_transfer(self):
        model = Mock()
        model.device = "mps:0"
        model.prompts = {"query": "Query:"}
        model.get_embedding_dimension.return_value = 1024
        constructor = Mock(return_value=model)
        with patch.dict("sys.modules", {"sentence_transformers": SimpleNamespace(SentenceTransformer=constructor)}):
            encoder = TextEncoder(Path("unused-test-path"), "mps", 256, "query")
        self.assertEqual(constructor.call_args.kwargs["device"], "cpu")
        model.to.assert_called_once_with("mps")
        self.assertEqual(encoder.dimension, 1024)


if __name__ == "__main__":
    unittest.main()
