"""Pure selector tests: baseline packer, gate, deduplication, trace. No model, no downloads."""
import unittest
from dataclasses import replace

import numpy as np

from streaming_backend.records import EvidenceRecord
from streaming_backend.selection import (
    BASELINE, PRODUCTION_PROVISIONAL, SelectionConfig, normalize_text, pack_greedy, select_evidence,
)


def rec(i, text="fact", speaker="user", score=None, chunk=0):
    return EvidenceRecord(i, speaker, f"t{i}", text, float(score if score is not None else 100 - i), f"{i}:{chunk:04d}")


def word_cost(records):
    """Formatted-block-like cost: 5 header/footer tokens + 3 label tokens + words per record."""
    return 5 + sum(3 + len(r.text.split()) for r in records) if records else 0


def unit_vectors(d):
    return {k: np.asarray(v, dtype=np.float32) / np.linalg.norm(v) for k, v in d.items()}


class PackGreedyTests(unittest.TestCase):
    def test_empty_zero_and_unlimited(self):
        c = [rec(1), rec(2)]
        self.assertEqual(pack_greedy([], 100, word_cost), [])
        self.assertEqual(pack_greedy([], None, word_cost), [])
        self.assertEqual(pack_greedy(c, 0, word_cost), [])
        self.assertEqual([r.chunk_id for r in pack_greedy(c, None, word_cost)], ["1:0000", "2:0000"])

    def test_invalid_budgets_fail_clearly(self):
        for bad in (-1, 1.5, "10", True, False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pack_greedy([rec(1)], bad, word_cost)
        with self.assertRaises(TypeError):
            pack_greedy([rec(1)], 10, None)

    def test_exact_fit_and_skip_oversized_then_continue(self):
        big = rec(1, "w " * 50)
        small = rec(2, "one two")
        # 5 + 3 + 2 = 10 fits exactly at E=10; big alone costs 58
        out = pack_greedy([big, small], 10, word_cost)
        self.assertEqual([r.source_id for r in out], [2])
        self.assertEqual(pack_greedy([small], 9, word_cost), [])

    def test_whole_list_cost_not_sum_of_parts(self):
        # Non-additive cost: header counted once; summing per-record costs would reject the 2nd record.
        a, b = rec(1, "x"), rec(2, "y")
        per_record_sum = word_cost([a]) + word_cost([b])  # 18
        self.assertEqual(len(pack_greedy([a, b], word_cost([a, b]), word_cost)), 2)
        self.assertLess(word_cost([a, b]), per_record_sum)

    def test_no_mutation_deterministic_provenance(self):
        c = [rec(3, "a b"), rec(1, "c d"), rec(2, "e f")]
        snapshot = [replace(r) for r in c]
        out1 = pack_greedy(c, 18, word_cost)
        out2 = pack_greedy(c, 18, word_cost)
        self.assertEqual(c, snapshot)
        self.assertEqual(out1, out2)
        self.assertEqual([r.source_id for r in out1], [3, 1])   # rank order kept
        self.assertIsNot(out1[0], c[0])
        self.assertEqual((out1[0].timestamp, out1[0].speaker, out1[0].score), ("t3", "user", 97.0))

    def test_rejections_recorded(self):
        rej = []
        pack_greedy([rec(1, "w " * 50), rec(2, "x")], 12, word_cost, rejected=rej)
        self.assertEqual(rej, [("1:0000", "over_budget")])


class GateTests(unittest.TestCase):
    def setUp(self):
        self.q = np.array([1.0, 0.0], dtype=np.float32)
        self.vecs = unit_vectors({"1:0000": [0.5, np.sqrt(0.75)], "2:0000": [0.3, np.sqrt(0.91)],
                                  "3:0000": [-1.0, 0.0]})
        self.c = [rec(1), rec(2), rec(3)]

    def run_sel(self, cfg, cands=None, vecs=None):
        return select_evidence("q", cands or self.c, None, word_cost, cfg, query_vector=self.q,
                               vector_of=(vecs or self.vecs).__getitem__)

    def test_threshold_is_strictly_greater(self):
        at = SelectionConfig(name="g", gate_tau=0.5)  # max cosine == 0.5 exactly
        out, tr = self.run_sel(at)
        self.assertEqual(out, [])
        self.assertFalse(tr.gate_passed)
        self.assertTrue(all(r["reason"] == "gate_query_below_tau" for r in tr.rejected))
        out, tr = self.run_sel(SelectionConfig(name="g", gate_tau=0.49))
        self.assertEqual(len(out), 3)  # query-level gate: low-cosine candidates are NOT filtered out
        self.assertTrue(tr.gate_passed)

    def test_negative_cosine_and_scores_untouched(self):
        out, tr = self.run_sel(SelectionConfig(name="g", gate_tau=-0.99))
        self.assertEqual([r.score for r in out], [99.0, 98.0, 97.0])  # RRF/BM25 score preserved
        self.assertAlmostEqual(tr.candidates[2]["cosine"], -1.0, places=5)
        out, _ = self.run_sel(SelectionConfig(name="g", gate_tau=-1.0))
        self.assertEqual(len(out), 3)

    def test_gate_ignores_retrieval_scores(self):
        high_score = [replace(r, score=1e9) for r in self.c]
        out, _ = self.run_sel(SelectionConfig(name="g", gate_tau=0.6), cands=high_score)
        self.assertEqual(out, [])

    def test_candidate_mode_is_separate_and_labeled(self):
        out, tr = self.run_sel(SelectionConfig(name="g", gate_tau=0.4, gate_mode="candidate"))
        self.assertEqual([r.source_id for r in out], [1])
        self.assertEqual({r["reason"] for r in tr.rejected}, {"gate_candidate_below_tau"})

    def test_missing_vectors_handled_explicitly(self):
        vecs = dict(self.vecs)
        del vecs["2:0000"]
        with self.assertRaises(KeyError):
            self.run_sel(SelectionConfig(name="g", gate_tau=0.1), vecs=vecs)
        out, tr = self.run_sel(SelectionConfig(name="g", gate_tau=0.1, gate_mode="candidate"), vecs=vecs)
        self.assertIn({"chunk_id": "2:0000", "source_id": 2, "reason": "missing_vector", "kept_chunk_id": None}, tr.rejected)
        with self.assertRaises(ValueError):
            select_evidence("q", self.c, None, word_cost, SelectionConfig(name="g", gate_tau=0.1))

    def test_baseline_has_no_gate_or_dedup(self):
        dup = [rec(1, "same"), rec(2, "same")]
        out, tr = select_evidence("q", dup, None, word_cost, BASELINE)
        self.assertEqual(len(out), 2)
        self.assertIsNone(tr.gate_passed)
        self.assertEqual(out, pack_greedy(dup, None, word_cost))
        self.assertFalse(BASELINE.needs_vectors)
        self.assertTrue(PRODUCTION_PROVISIONAL.provisional)


class DedupTests(unittest.TestCase):
    def sel(self, cands, cfg, cos=None):
        """cos: dict chunk_id -> vector; default all identical (cosine 1.0 everywhere)."""
        vecs = cos or {c.chunk_id: np.array([1.0, 0.0], dtype=np.float32) for c in cands}
        return select_evidence("q", cands, None, word_cost, cfg, query_vector=np.array([1.0, 0.0], dtype=np.float32),
                               vector_of=vecs.__getitem__)

    def test_exact_dedup_normalized_but_keeps_distinctions(self):
        cfg = SelectionConfig(name="x", exact_dedup=True)
        cands = [rec(1, "My code is 4719."), rec(2, "  my CODE is 4719 "), rec(3, "My code is 4719.", "assistant"),
                 rec(4, "My code is 4720.")]
        out, tr = select_evidence("q", cands, None, word_cost, cfg)
        self.assertEqual([r.source_id for r in out], [1, 3, 4])  # cross-speaker and different number kept
        self.assertEqual(tr.rejected[0], {"chunk_id": "2:0000", "source_id": 2, "reason": "exact_duplicate",
                                          "kept_chunk_id": "1:0000"})
        self.assertEqual(normalize_text("At 3:30, pay $12.50!"), "at 3:30, pay $12.50")

    def test_distinct_chunks_of_one_source_kept(self):
        cfg = replace(PRODUCTION_PROVISIONAL, gate_tau=None)
        cands = [rec(7, "The locker code is 4719", chunk=0), rec(7, "The gym closes at nine", chunk=1)]
        out, _ = self.sel(cands, cfg)
        self.assertEqual([r.chunk_id for r in out], ["7:0000", "7:0001"])

    def test_semantic_safeguards_preserve_conflicts(self):
        cfg = SelectionConfig(name="s", semantic_dedup=True, semantic_threshold=0.9)
        pairs = [
            ("Dentist appointment on Tuesday at 3:30", "Dentist appointment on Thursday at 3:30"),
            ("The locker code is 4719", "The locker code is 4720"),
            ("I can come to the party", "I can't come to the party"),
            ("Alice moved to Paris last year", "Bob moved to Paris last year"),
            ("I will visit in May 2023", "I will visit in June 2023"),
        ]
        for a, b in pairs:
            with self.subTest(a=a, b=b):
                out, tr = self.sel([rec(1, a), rec(2, b)], cfg)  # cosine 1.0: still kept
                self.assertEqual(len(out), 2, tr.rejected)
        out, _ = self.sel([rec(1, "The locker code is 4719"), rec(2, "The locker code is 4719", "assistant")], cfg)
        self.assertEqual(len(out), 2)  # different speakers

    def test_semantic_drops_only_safe_redundancy(self):
        cfg = SelectionConfig(name="s", semantic_dedup=True, semantic_threshold=0.9)
        a, b = rec(1, "my gym locker code is 4719 and it works"), rec(2, "locker code is 4719")
        out, tr = self.sel([a, b], cfg)
        self.assertEqual([r.source_id for r in out], [1])
        self.assertEqual(tr.rejected[0]["reason"], "semantic_duplicate")
        far = {"1:0000": np.array([1.0, 0.0], dtype=np.float32), "2:0000": np.array([0.6, 0.8], dtype=np.float32)}
        out, _ = self.sel([a, b], cfg, cos=far)  # below threshold -> keep both
        self.assertEqual(len(out), 2)
        # b adds information (new content word) -> keep
        out, _ = self.sel([rec(1, "locker code is 4719"), rec(2, "gym locker code is 4719")], cfg)
        self.assertEqual(len(out), 2)

    def test_containment_on_token_boundaries(self):
        cfg = SelectionConfig(name="c", containment_dedup=True)
        out, tr = select_evidence("q", [rec(1, "I moved to Boston in 2021 for work."), rec(2, "moved to Boston in 2021")],
                                  None, word_cost, cfg)
        self.assertEqual([r.source_id for r in out], [1])
        self.assertEqual(tr.rejected[0]["reason"], "contained_in_kept")
        out, _ = select_evidence("q", [rec(1, "room 123 is free"), rec(2, "room 12")], None, word_cost, cfg)
        self.assertEqual(len(out), 2)
        out, _ = select_evidence("q", [rec(1, "I moved to Boston in 2021"), rec(2, "moved to Boston", "assistant")],
                                 None, word_cost, cfg)
        self.assertEqual(len(out), 2)

    def test_switches_are_independent(self):
        cands = [rec(1, "my code is 4719"), rec(2, "my code is 4719")]
        for cfg, n in [(SelectionConfig(name="a", exact_dedup=True), 1),
                       (SelectionConfig(name="b", containment_dedup=True), 2),  # equal length: not "contained"
                       (SelectionConfig(name="c", semantic_dedup=True), 1),
                       (BASELINE, 2)]:
            with self.subTest(cfg=cfg.name):
                out, _ = self.sel(cands, cfg)
                self.assertEqual(len(out), n)

    def test_packing_after_dedup_and_trace(self):
        cfg = replace(PRODUCTION_PROVISIONAL, gate_tau=0.5)
        cands = [rec(1, "w " * 40), rec(2, "short fact"), rec(3, "short fact")]
        out, tr = select_evidence("q", cands, 15, word_cost, cfg, query_vector=np.array([1.0, 0], dtype=np.float32),
                                  vector_of=lambda cid: np.array([1.0, 0], dtype=np.float32))
        self.assertEqual([r.source_id for r in out], [2])
        reasons = {r["chunk_id"]: r["reason"] for r in tr.rejected}
        self.assertEqual(reasons, {"1:0000": "over_budget", "3:0000": "exact_duplicate"})
        self.assertEqual(tr.selected_chunk_ids, ["2:0000"])
        self.assertEqual(tr.estimated_cost, word_cost(out))
        self.assertTrue(tr.gate_passed)
        self.assertIsInstance(tr.to_dict(), dict)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            SelectionConfig(gate_mode="both")
        with self.assertRaises(ValueError):
            SelectionConfig(gate_tau=float("nan"))
        self.assertEqual(SelectionConfig.from_dict(PRODUCTION_PROVISIONAL.to_dict()), PRODUCTION_PROVISIONAL)


class TestFrozenPreset(unittest.TestCase):
    def test_production_matches_frozen_config(self):
        import os
        import yaml
        from streaming_backend.selection import PRODUCTION
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs/benchmark_frozen.yaml")
        with open(path) as f:
            frozen = yaml.safe_load(f)["selection"]
        self.assertEqual(SelectionConfig.from_dict(frozen), PRODUCTION)
        self.assertFalse(PRODUCTION.provisional)

    def test_ui_factories_default_to_frozen(self):
        import inspect
        from streaming_backend import selection_pipeline as sp
        from streaming_backend.selection import PRODUCTION
        for fn in (sp.make_production_retriever, sp.make_production_adapter):
            self.assertIs(inspect.signature(fn).parameters["config"].default, PRODUCTION)


if __name__ == "__main__":
    unittest.main()
