"""Tiny-model end-to-end tests of the query-aware retriever, strict budgets and the UI factory.

CPU, random tiny Llama + in-process BPE tokenizer + hashing encoder: no downloads.
"""
import unittest
from unittest.mock import patch

import torch

from evaluation.tiny import HashingEncoder, tiny_backend
from streaming_backend.archive import MessageArchive
from streaming_backend.records import RetrievalRequest
from streaming_backend.retrieval import RetrievalPipeline
from streaming_backend.selection import BASELINE, PRODUCTION_PROVISIONAL, pack_greedy
from streaming_backend.selection_pipeline import (
    QueryAwareRetriever, QuestionDoesNotFit, attach_archive, make_production_adapter, question_aware_cost,
)


def fill(backend, n=30):
    backend.add_message("user", "My gym locker code is 4719.", "2026-11-01")
    backend.add_message("assistant", "Noted: locker code 4719.", "2026-11-01")
    for i in range(n):
        backend.add_message("user" if i % 2 == 0 else "assistant",
                            f"Filler {i}: we chatted about the weather, lunch and a podcast today.", "2026-11-02")


def cache_state(b):
    return (b.cache.get_seq_length(), list(b.cache.tags), b.window_coverage(), len(b.messages), b._next_id,
            [k.clone() for k in b.cache.key_cache], [v.clone() for v in b.cache.value_cache])


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = tiny_backend(capacity=384, max_new_tokens=4)
        cls.enc = HashingEncoder()
        cls.archive = MessageArchive(cls.b.tok, encoder=cls.enc)
        attach_archive(cls.b, cls.archive)
        fill(cls.b)

    def test_baseline_matches_retrieval_pipeline_without_strict_cost(self):
        req = RetrievalRequest("What is my locker code?", 120, self.b.in_window_ids(), self.b._next_id, self.b.evidence_cost)
        ours = QueryAwareRetriever(self.archive, BASELINE, mode="hybrid")(req)
        heyi = RetrievalPipeline(self.archive, pack_greedy, mode="hybrid")(req)
        self.assertEqual(ours, heyi)
        for mode in ("bm25", "embedding"):
            self.assertEqual(QueryAwareRetriever(self.archive, BASELINE, mode=mode)(req),
                             RetrievalPipeline(self.archive, pack_greedy, mode=mode)(req))

    def test_strict_budget_exact_and_never_exceeded(self):
        for cfg in (BASELINE, PRODUCTION_PROVISIONAL):
            r = QueryAwareRetriever(self.archive, cfg, backend=self.b)
            for e in (0, 5, 20, 40, 64, 100, 160):
                with self.subTest(cfg=cfg.name, E=e):
                    res = self.b.answer("What is my locker code?", retriever=r, evidence_budget=e, commit=False)
                    self.assertLessEqual(res.stats.evidence_tokens, e)
                    self.assertEqual(r.last_trace.estimated_cost, res.stats.evidence_tokens)
                    self.assertEqual(r.last_trace.cost_mode, "question_aware")
                    self.assertGreater(res.stats.retrieval_ms, 0.0)

    def test_question_aware_cost_matches_backend_arithmetic(self):
        q = "What is my locker code?"
        recs = self.archive.get_chunks(0) + self.archive.get_chunks(1)
        cost = question_aware_cost(self.b, q)
        res = self.b.answer(q, evidence=recs, commit=False)
        self.assertEqual(cost(recs), res.stats.evidence_tokens)
        self.assertEqual(cost([]), 0)

    def test_repeated_commit_false_restores_state_exactly(self):
        r = QueryAwareRetriever(self.archive, PRODUCTION_PROVISIONAL, backend=self.b)
        before = cache_state(self.b)
        n_chunks = len(self.archive.get_chunks())
        answers = [self.b.answer("What is my locker code?", retriever=r, evidence_budget=128, commit=False).answer
                   for _ in range(3)]
        after = cache_state(self.b)
        self.assertEqual(before[:5], after[:5])
        for x, y in zip(before[5] + before[6], after[5] + after[6]):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(len(self.archive.get_chunks()), n_chunks)
        self.assertEqual(len(set(answers)), 1)  # same starting snapshot -> same greedy answer

    def test_old_fact_retrieved_and_recent_sources_excluded(self):
        r = QueryAwareRetriever(self.archive, BASELINE, backend=self.b)
        res = self.b.answer("What is my locker code?", retriever=r, evidence_budget=200, commit=False)
        self.assertIn(0, [e.source_id for e in res.evidence])  # evicted planted fact comes back
        resident = self.b.in_window_ids()
        cand_sources = {c["source_id"] for c in r.last_trace.candidates}
        self.assertFalse(cand_sources & resident)
        partial = {m for m, f in self.b.window_coverage().items() if 0 < f < 1}
        archive_sources = {c.source_id for c in self.archive.get_chunks()}
        self.assertTrue(partial <= archive_sources)  # partial sources stay in the eligible pool

    def test_no_future_leakage(self):
        req = RetrievalRequest("Filler weather lunch", None, set(), 5, self.b.evidence_cost)
        r = QueryAwareRetriever(self.archive, BASELINE)
        out = r(req)
        self.assertTrue(out)
        self.assertTrue(all(e.source_id < 5 for e in out))
        self.assertTrue(all(c["source_id"] < 5 for c in r.last_trace.candidates))

    def test_question_that_cannot_fit_is_rejected_not_truncated(self):
        r = QueryAwareRetriever(self.archive, BASELINE, backend=self.b)
        long_q = "Why " * 400 + "?"
        r.last_trace = "stale"
        with self.assertRaises(QuestionDoesNotFit):
            self.b.answer(long_q, retriever=r, evidence_budget=64, commit=False)
        self.assertIsNone(r.last_trace)  # no state leaks from an earlier call

    def test_window_room_caps_unlimited_budget(self):
        r = QueryAwareRetriever(self.archive, BASELINE, backend=self.b)
        res = self.b.answer("What is my locker code?", retriever=r, evidence_budget=None, commit=False)
        room = self.b.capacity - self.b.cache.n_protected - question_aware_cost(self.b, "What is my locker code?").plain_tokens
        self.assertLessEqual(res.stats.evidence_tokens, room)
        self.assertEqual(r.last_trace.effective_budget, room)

    def test_invalid_budget_and_missing_encoder(self):
        r = QueryAwareRetriever(self.archive, BASELINE, backend=self.b)
        with self.assertRaises(ValueError):
            self.b.answer("q?", retriever=r, evidence_budget=-1, commit=False)
        with self.assertRaises(ValueError):
            QueryAwareRetriever(MessageArchive(self.b.tok), PRODUCTION_PROVISIONAL)

    def test_query_encoded_inside_timed_call_only_when_needed(self):
        calls = self.enc.calls
        QueryAwareRetriever(self.archive, BASELINE, mode="bm25")(
            RetrievalRequest("locker code", 64, set(), self.b._next_id, self.b.evidence_cost))
        self.assertEqual(self.enc.calls, calls)  # bm25 + baseline: no encoder work at all
        QueryAwareRetriever(self.archive, PRODUCTION_PROVISIONAL, mode="bm25")(
            RetrievalRequest("locker code", 64, set(), self.b._next_id, self.b.evidence_cost))
        self.assertEqual(self.enc.calls, calls + 1)


class AdapterFactoryTests(unittest.TestCase):
    def test_empty_and_fully_resident_history_allow_live_chat(self):
        backend = tiny_backend(capacity=384, max_new_tokens=2)
        adapter = make_production_adapter(backend, encoder=HashingEncoder())
        for question in ("Hello.", "What just happened?"):
            final = list(adapter.send(question))[-1]
            self.assertTrue(final.done)
            self.assertEqual(final.evidence, [])
            self.assertEqual(final.stats["evidence_tokens"], 0)
            self.assertFalse(adapter.retriever.last_trace.gate_passed)

    def test_live_send_replay_reset_and_single_registration(self):
        b = tiny_backend(capacity=384, max_new_tokens=4, keep_replay=4)
        adapter = make_production_adapter(b, encoder=HashingEncoder(), evidence_budget=96)
        archive = adapter.retriever.archive
        attach_archive(b, archive)  # second attach must not add a duplicate callback
        self.assertEqual(sum(1 for cb in b.on_message_added if getattr(cb, "__self__", None) is archive), 1)
        fill(b, 20)
        updates = list(adapter.send("What is my locker code?", use_retrieval=True))
        final = updates[-1]
        self.assertTrue(final.done and final.retrieval_used)
        self.assertLessEqual(final.stats["evidence_tokens"], 96)
        self.assertIsNotNone(adapter.retriever.last_trace)
        n = len(b.messages)
        self.assertEqual(len(archive.get_chunks()), sum(len(archive.get_chunks(m)) for m in b.messages))
        off = list(adapter.replay(final.replay_id, use_retrieval=False))[-1]
        on = list(adapter.replay(final.replay_id, use_retrieval=True))[-1]
        self.assertEqual(off.evidence, [])
        self.assertEqual(on.evidence, final.evidence)
        self.assertEqual(len(b.messages), n)
        no_retr = list(adapter.send("Hello?", use_retrieval=False))[-1]
        self.assertFalse(no_retr.retrieval_used)
        adapter.reset()
        self.assertEqual(archive.get_chunks(), [])
        b.add_message("user", "fresh session")
        self.assertEqual(len(archive.get_chunks()), 1)  # callback still registered once after reset

    def test_backfill_existing_history(self):
        b = tiny_backend(capacity=384, max_new_tokens=2)
        b.add_message("user", "early message")
        adapter = make_production_adapter(b, encoder=HashingEncoder())
        self.assertEqual([c.source_id for c in adapter.retriever.archive.get_chunks()], [0])


class E0DoesNotSearchTests(unittest.TestCase):
    def test_runner_e0_never_calls_search(self):
        from evaluation.conditions import main_matrix
        from evaluation.config import DEFAULTS, stable_hash
        from evaluation.fixtures import controlled_fixture
        from evaluation.runner import BenchmarkRunner, RunSpec
        import tempfile
        ds = controlled_fixture(10)
        b = tiny_backend(capacity=384, max_new_tokens=2)
        spec = RunSpec("e0", ds.dataset, "-", "-", DEFAULTS, stable_hash(DEFAULTS), "tiny", None, None)
        cond = [c for c in main_matrix(PRODUCTION_PROVISIONAL) if c.budget == 0]
        with tempfile.TemporaryDirectory() as d:
            runner = BenchmarkRunner(spec, ds, cond, d, backend=b, encoder=HashingEncoder())
            with patch.object(MessageArchive, "search", side_effect=AssertionError("searched")):
                s = runner.run(ds.questions, warmup=0)
        self.assertEqual(s["totals"]["completed"], len(ds.questions))


if __name__ == "__main__":
    unittest.main()
