"""Paired / clustered bootstrap tests."""
import unittest

from evaluation.statistics import bootstrap_mean, paired_delta


def row(conv, q, cond, score, status="ok", **kw):
    return dict(dataset="d", conversation_id=conv, question_id=q, condition_id=cond, status=status,
                primary_score=score, **kw)


def rows():
    out = []
    for c in range(4):
        for q in range(5):
            out.append(row(f"c{c}", f"q{q}", "A", 0.0))
            out.append(row(f"c{c}", f"q{q}", "B", 1.0 if q < 3 else 0.0))
    out.append(row("c0", "q9", "B", 1.0))                     # unpaired: ignored in deltas
    out.append(row("c1", "q9", "A", None, status="failed"))    # failure: not a zero
    return out


class BootstrapTests(unittest.TestCase):
    def test_paired_only_and_coverage(self):
        d = paired_delta(rows(), "A", "B", "primary_score", n=500, seed=0)
        self.assertEqual(d["n_paired"], 20)
        self.assertAlmostEqual(d["delta"], 0.6)
        self.assertEqual(d["attempted_union"], 22)
        self.assertAlmostEqual(d["paired_coverage"], 20 / 22)
        lo, hi = d["ci95"]
        self.assertLessEqual(lo, 0.6)
        self.assertGreaterEqual(hi, 0.6)

    def test_deterministic_with_seed(self):
        a = paired_delta(rows(), "A", "B", "primary_score", n=300, seed=3)
        b = paired_delta(rows(), "A", "B", "primary_score", n=300, seed=3)
        self.assertEqual(a, b)
        q = paired_delta(rows(), "A", "B", "primary_score", n=300, seed=3, cluster=False)
        self.assertEqual(q["resampling"], "question")

    def test_empty_strata_and_single_cluster(self):
        e = bootstrap_mean(rows(), "A", "primary_score", where=lambda r: r["conversation_id"] == "none")
        self.assertEqual((e["n"], e["mean"], e["ci95"]), (0, None, None))
        one = bootstrap_mean(rows(), "B", "primary_score", where=lambda r: r["conversation_id"] == "c2", n=100)
        self.assertEqual(one["clusters"], 1)
        self.assertIsNone(one["ci95"])  # clustered CI undefined with one cluster
        self.assertAlmostEqual(one["mean"], 0.6)
        m = bootstrap_mean(rows(), "A", "primary_score")
        self.assertEqual((m["n"], m["attempted"]), (20, 21))


if __name__ == "__main__":
    unittest.main()
