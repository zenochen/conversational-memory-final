"""Offline fusion, archive integration, and selector bridge tests."""
from dataclasses import replace
from fractions import Fraction
import unittest
from unittest.mock import Mock

import numpy as np

from streaming_backend.adapter import ChatAdapter
from streaming_backend.archive import MessageArchive
from streaming_backend.fusion import reciprocal_rank_fusion
from streaming_backend.records import EvidenceRecord, Message, RetrievalRequest
from streaming_backend.retrieval import RetrievalPipeline
import test_archive
from test_embeddings import ControlledEncoder


def record(chunk_id, source_id=1):
    return EvidenceRecord(source_id, "user", "time", "same text", 100, chunk_id)


class FusionTests(unittest.TestCase):
    def test_scores_and_missing_routes(self):
        a, b, c, d = map(record, "ABCD")
        rankings = [[a, b, c], [], [replace(b, score=-1), c, a, d]]
        result = reciprocal_rank_fusion(rankings)
        self.assertEqual([r.chunk_id for r in result], list("BACD"))
        for row, expected in zip(result, [
            1 / 62 + 1 / 61, 1 / 61 + 1 / 63, 1 / 63 + 1 / 62, 1 / 64,
        ]):
            self.assertEqual(row.score, expected)
        self.assertIsNot(result[1], a)
        self.assertEqual(a.score, 100)
        self.assertEqual(reciprocal_rank_fusion([]), [])
        self.assertEqual(reciprocal_rank_fusion(rankings, k=0), [])
        self.assertEqual(reciprocal_rank_fusion(rankings, k=1), result[:1])

    def test_ties_and_distinct_chunks_with_identical_text(self):
        rows = [record("A", 2), record("C"), record("B")]
        result = reciprocal_rank_fusion([[row] for row in rows], rrf_constant=0)
        self.assertEqual([r.chunk_id for r in result], list("BCA"))
        self.assertEqual([r.score for r in result], [1, 1, 1])

    def test_conflicts_duplicates_and_missing_ids(self):
        a = record("A")
        for fields in [
            {"source_id": 2}, {"text": "other"}, {"timestamp": "later"}, {"speaker": "assistant"},
        ]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                reciprocal_rank_fusion([[a], [replace(a, **fields)]])
        for route in ([a, a], [record(None)], [record("")]):
            with self.subTest(route=route), self.assertRaises(ValueError):
                reciprocal_rank_fusion([route])

    def test_large_finite_constants(self):
        for constant in (10 ** 310, Fraction(10 ** 310), np.int64(2 ** 63 - 1)):
            with self.subTest(constant=constant):
                result = reciprocal_rank_fusion([[record("A")]], rrf_constant=constant)
                self.assertEqual(result[0].score, 1 / (int(constant) + 1))
                self.assertGreater(result[0].score, 0)

    def test_invalid_parameters(self):
        for value in (-1, True, 1.5, "2"):
            with self.subTest(k=value), self.assertRaises(ValueError):
                reciprocal_rank_fusion([], k=value)
        for value in (-1, True, float("inf"), float("nan"), "2"):
            with self.subTest(rrf_constant=value), self.assertRaises(ValueError):
                reciprocal_rank_fusion([], rrf_constant=value)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_archive.ArchiveTests.setUpClass()
        cls.tokenizer = test_archive.ArchiveTests.tokenizer

    def setUp(self):
        self.encoder = ControlledEncoder(self.tokenizer)
        self.archive = MessageArchive(self.tokenizer, encoder=self.encoder)
        self.add(0, "gamma")
        self.add(1, "beta")
        self.add(2, "alpha")
        self.add(3, "alpha")

    def add(self, source_id, text):
        self.archive.add(Message(source_id, "user", text, str(source_id)))

    def test_dispatch_filters_before_ranking_and_per_route_limit(self):
        # The lexical tie favors beta after excluding gamma. Cosine favors alpha.
        opts = {"before_msg_id": 3, "exclude_ids": {0}}
        self.encoder.encode.side_effect = lambda texts, **kwargs: np.array(
            [[1, 0] for _ in texts], dtype=np.float32,
        )
        query = "gamma alpha beta"
        lexical = self.archive.search(query, 1, mode="bm25", **opts)
        semantic = self.archive.search(query, 1, mode="embedding", **opts)
        self.assertEqual([r.source_id for r in lexical], [1])
        self.assertEqual([r.source_id for r in semantic], [2])
        fused = self.archive.search(query, 3, per_ranker_k=1, **opts)
        self.assertEqual([r.source_id for r in fused], [1, 2])
        self.assertEqual([r.score for r in fused], [1 / 61, 1 / 61])
        self.assertEqual(self.archive.search(query, 1, per_ranker_k=1, **opts), fused[:1])
        expanded = self.archive.search(query, 3, per_ranker_k=2, **opts)
        self.assertEqual([r.source_id for r in expanded], [1, 2])
        self.assertEqual([r.score for r in expanded], [1 / 61 + 1 / 62] * 2)
        self.assertEqual(self.archive.search("question", 1, mode="embedding",
                                             before_msg_id=2, exclude_ids={1})[0].source_id, 0)

    def test_hybrid_excludes_top_semantic_hit_before_route_limit(self):
        self.assertEqual(self.archive.search("question", 1, mode="embedding")[0].source_id, 2)
        fused = self.archive.search(
            "question", before_msg_id=3, exclude_ids={2}, per_ranker_k=1,
        )
        self.assertEqual([r.source_id for r in fused], [1])
        self.assertEqual(fused[0].score, 1 / 61)

    def test_replay_filters_bm25_statistics_and_keeps_recent_statistics(self):
        replay = self.archive.search("alpha", mode="bm25", before_msg_id=3)
        self.assertEqual([r.source_id for r in replay], [2])
        self.assertEqual(replay, self.archive.search("alpha", mode="bm25",
                                                     before_msg_id=3, exclude_ids={0}))
        self.add(4, "alpha")
        self.assertEqual(replay, self.archive.search("alpha", mode="bm25", before_msg_id=3))

    def test_invalid_options_and_encoder_required_for_vector_modes(self):
        for options in ({"mode": "other"}, {"mode": []}, {"k": True}, {"k": -1},
                        {"per_ranker_k": -1}, {"per_ranker_k": 1.2},
                        {"rrf_constant": float("inf")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.archive.search("alpha", **options)
        lexical_archive = MessageArchive(self.tokenizer)
        self.assertEqual(lexical_archive.search("alpha", mode="bm25"), [])
        for mode in ("embedding", "hybrid"):
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "encoder"):
                lexical_archive.search("alpha", k=0, mode=mode)

    def test_pipeline_forwards_request_and_selector_result(self):
        cost = Mock(return_value=7)
        selection = [record("selected")]
        select = Mock(return_value=selection)
        archive = Mock()
        pipeline = RetrievalPipeline(archive, select, mode="embedding",
                                     k=4, per_ranker_k=8, rrf_constant=10)
        self.assertIs(pipeline.archive, archive)
        self.assertIs(pipeline(RetrievalRequest("query", 9, {2}, 3, cost)), selection)
        archive.search.assert_called_once_with("query", k=4, mode="embedding",
                                               before_msg_id=3, exclude_ids={2},
                                               per_ranker_k=8, rrf_constant=10)
        select.assert_called_once_with(archive.search.return_value, 9, cost)
        with self.assertRaises(TypeError):
            RetrievalPipeline(archive, None)

    def test_chat_adapter_reset_clears_archive_and_rebuilds_rankings(self):
        select = Mock(side_effect=lambda candidates, budget, cost: candidates)
        pipeline = RetrievalPipeline(self.archive, select, mode="bm25")
        backend = Mock()
        adapter = ChatAdapter(backend, retriever=pipeline)
        req = RetrievalRequest("gamma", None, set(), 3, len)
        self.assertEqual([r.source_id for r in pipeline(req)], [0])

        self.assertIs(adapter.reset("new prompt"), backend.status.return_value)
        backend.reset.assert_called_once_with("new prompt")
        self.assertEqual(self.archive.get_chunks(), [])
        with self.assertRaises(KeyError):
            self.archive.get(0)
        with self.assertRaises(KeyError):
            self.archive.get_embedding("0:0000")
        self.assertEqual(pipeline(req), [])

        self.add(0, "beta")
        np.testing.assert_array_equal(self.archive.get_embedding("0:0000"), [0, 1])
        self.assertEqual(pipeline(req), [])
        self.assertEqual([r.source_id for r in pipeline(replace(req, question="beta"))], [0])
