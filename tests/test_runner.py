"""Runner tests on the tiny model: matrix, dry-run counts, rows, failures, resume, merge, plots."""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace

from evaluation.conditions import all_conditions, filter_conditions, main_matrix
from evaluation.config import DEFAULTS, load_config, stable_hash
from evaluation.fixtures import controlled_fixture
from evaluation.plots import analyze
from evaluation.runner import (
    BenchmarkRunner, ManifestMismatch, RunSpec, merge_results, read_rows, resolve_duplicates,
)
from evaluation.tiny import HashingEncoder, tiny_backend
from streaming_backend.backend import StreamingChatBackend
from streaming_backend.selection import PRODUCTION_PROVISIONAL

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_benchmark  # noqa: E402


def spec(**kw):
    base = dict(run_id="r", dataset_name="controlled_fixture", data_path="-", data_hash="dh", config=DEFAULTS,
                config_hash=stable_hash(DEFAULTS), model_id="tiny", split=None, limit=None)
    base.update(kw)
    return RunSpec(**base)


class MatrixTests(unittest.TestCase):
    def test_thirteen_main_conditions(self):
        m = main_matrix(PRODUCTION_PROVISIONAL)
        self.assertEqual(len(m), 13)
        self.assertEqual(sum(c.budget == 0 for c in m), 1)
        self.assertEqual(sorted({c.budget for c in m if c.budget}), [128, 256, 512])
        self.assertEqual(len({c.condition_id for c in all_conditions(PRODUCTION_PROVISIONAL)}), 22)
        with self.assertRaises(ValueError):
            filter_conditions(all_conditions(PRODUCTION_PROVISIONAL), ["order_given_E256"])
        with self.assertRaises(ValueError):
            filter_conditions(main_matrix(PRODUCTION_PROVISIONAL), ["nope"])

    def test_config_file_loads(self):
        cfg = load_config(os.path.join(ROOT, "configs", "benchmark.yaml"))
        self.assertEqual(cfg["backend"]["capacity"], 2048)
        self.assertEqual(cfg["backend"]["max_new_tokens"], 128)
        self.assertTrue(cfg["selection"]["provisional"])

    def test_dry_run_counts(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_benchmark.main(["--config", os.path.join(ROOT, "configs/benchmark.yaml"),
                                     "--dataset", "controlled_fixture", "--split", "dev", "--dry-run",
                                     "--groups", "main", "--limit", "3"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("39 question-condition jobs", out)
        counts = json.loads(out[out.index('{\n "expected'):])["expected_per_condition"]
        self.assertEqual(len(counts), 13)
        self.assertTrue(all(v == 3 for v in counts.values()))

    def test_test_split_refused_with_provisional_config(self):
        ds = controlled_fixture(4, split="test")
        ds.is_fixture = False
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "real_like.json")
            ds.save(p)
            args = ["--config", os.path.join(ROOT, "configs/benchmark.yaml"), "--dataset", p, "--split", "test", "--dry-run"]
            with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_benchmark.main(args), 2)
            self.assertIn("PROVISIONAL", err.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_benchmark.main(args + ["--allow-provisional-on-test"]), 0)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.ds = controlled_fixture(30)
        cls.b = tiny_backend(capacity=448, max_new_tokens=3)
        cls.enc = HashingEncoder()
        cls.conds = all_conditions(PRODUCTION_PROVISIONAL)
        cls.full = lambda: StreamingChatBackend(cls.b.model, cls.b.tok, capacity=None, max_new_tokens=3)
        cls.out = os.path.join(cls.tmp, "run")
        r = BenchmarkRunner(spec(), cls.ds, cls.conds, cls.out, backend=cls.b, encoder=cls.enc, full_backend_factory=cls.full)
        cls.summary = r.run(cls.ds.questions)
        cls.rows = read_rows(r.rows_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_every_job_has_one_row(self):
        self.assertEqual(len(self.rows), len(self.ds.questions) * len(self.conds))
        self.assertEqual(self.summary["totals"]["missing"], 0)
        self.assertEqual(self.summary["totals"]["failed"], 0)
        keys = {(r["question_id"], r["condition_id"]) for r in self.rows}
        self.assertEqual(len(keys), len(self.rows))

    def test_row_contents(self):
        r = next(x for x in self.rows if x["question_id"] == "old-locker" and x["condition_id"] == "hybrid_production_E256")
        for k in ("gold_answers", "gold_msg_ids", "stratum", "source_coverage", "gold_positions", "prediction",
                  "candidate_chunk_ids", "selected_chunk_ids", "trace", "stats", "primary_score", "f1",
                  "abstained", "recall_candidates_all", "failure_attribution", "config_hash", "model_id"):
            self.assertIn(k, r)
        self.assertEqual(r["stratum"], "old")
        self.assertLessEqual(r["stats"]["evidence_tokens"], 256)
        self.assertEqual(r["trace"]["estimated_cost"], r["stats"]["evidence_tokens"])
        self.assertEqual(r["primary_metric"], "contains_answer")
        e0 = next(x for x in self.rows if x["question_id"] == "old-locker" and x["condition_id"] == "streaming_only_E0")
        self.assertEqual((e0["stats"]["evidence_tokens"], e0["stats"]["retrieval_ms"] < 1.0), (0, True))
        rec = next(x for x in self.rows if x["question_id"] == "recent" and x["condition_id"] == "streaming_only_E0")
        self.assertEqual(rec["stratum"], "recent")
        u = next(x for x in self.rows if x["question_id"] == "unanswerable" and x["condition_id"] == "oracle_source_E256")
        self.assertEqual((u["status"], u["failure_code"]), ("skipped", "no_gold_sources"))

    def test_budget_never_exceeded_and_no_leakage(self):
        for r in self.rows:
            if r["status"] == "ok" and r["budget"]:
                self.assertLessEqual(r["stats"]["evidence_tokens"], r["budget"], r["condition_id"])
            if r["status"] == "ok":
                cut = r["history_messages"]
                self.assertTrue(all(e["source_id"] < cut for e in r["evidence"]))

    def test_full_history_and_order_ablation(self):
        fh = [r for r in self.rows if r["condition_id"] == "full_history" and r["status"] == "ok"]
        self.assertTrue(fh)
        self.assertTrue(all(r["stats"]["capacity"] is None and r["stats"]["displaced_tokens"] == 0 for r in fh))
        for r in self.rows:
            if r["condition_id"] == "order_given_E256" and r["status"] == "ok":
                base = next(x for x in self.rows if x["question_id"] == r["question_id"]
                            and x["condition_id"] == "hybrid_production_E256")
                self.assertEqual(sorted(r["selected_chunk_ids"]), sorted(base["selected_chunk_ids"]))
                self.assertEqual(r["selected_chunk_ids"], r["order_info"]["chunk_ids_rank_order"])
                self.assertIn("token_diff", r["order_info"])

    def test_resume_skips_done_and_rejects_mismatch(self):
        out = os.path.join(self.tmp, "resume")
        shutil.copytree(self.out, out)
        n = len(read_rows(os.path.join(out, "rows_shard000of001.jsonl")))
        with self.assertRaises(ManifestMismatch):
            BenchmarkRunner(spec(), self.ds, self.conds, out, backend=self.b, encoder=self.enc).run(self.ds.questions)
        r = BenchmarkRunner(spec(), self.ds, self.conds, out, backend=self.b, encoder=self.enc,
                            full_backend_factory=self.full, resume=True)
        r.run(self.ds.questions)
        self.assertEqual(len(read_rows(r.rows_path)), n)
        with self.assertRaises(ManifestMismatch):
            BenchmarkRunner(spec(config_hash="other"), self.ds, self.conds, out, backend=self.b, encoder=self.enc,
                            resume=True).run(self.ds.questions)
        with self.assertRaises(ManifestMismatch):
            BenchmarkRunner(spec(), self.ds, self.conds, out, backend=self.b, encoder=self.enc,
                            resume=True).run(self.ds.questions[:2])

    def test_failures_are_rows_not_wrong_answers(self):
        ds = controlled_fixture(30)
        ds.questions = [replace(ds.questions[0], question_id="too-long", question="Why " * 600 + "?")]
        out = os.path.join(self.tmp, "fail")
        conds = [c for c in self.conds if c.condition_id in ("streaming_only_E0", "hybrid_baseline_E128")]
        s = BenchmarkRunner(spec(run_id="f"), ds, conds, out, backend=self.b, encoder=self.enc).run(ds.questions, warmup=0)
        rows = read_rows(os.path.join(out, "rows_shard000of001.jsonl"))
        self.assertEqual({r["failure_code"] for r in rows}, {"does_not_fit", "question_does_not_fit"})
        self.assertTrue(all(r["status"] == "failed" and "primary_score" not in r for r in rows))
        self.assertEqual(s["exit_status"], 1)

    def test_merge_detects_conflicts_and_mismatches(self):
        out = os.path.join(self.tmp, "merge")
        shutil.copytree(self.out, out)
        merged, rep = merge_results(out)
        self.assertTrue(rep["complete"])
        self.assertEqual(len(merged), len(self.rows))
        rows_path = os.path.join(out, "rows_shard000of001.jsonl")
        bad = dict(self.rows[0], prediction="different")
        with open(rows_path, "a") as f:
            f.write(json.dumps(bad) + "\n")
        with self.assertRaises(ManifestMismatch):
            merge_results(out)
        failed_then_ok = [dict(self.rows[0], status="failed"), self.rows[0]]
        kept, conflicts = resolve_duplicates(failed_then_ok)
        self.assertEqual((len(kept), conflicts, kept[0]["status"]), (1, [], "ok"))
        m2 = os.path.join(self.tmp, "merge2")
        shutil.copytree(self.out, m2)
        man = json.load(open(os.path.join(m2, "manifest_shard000of001.json")))
        man.update(shard_index=1, model_id="other")
        json.dump(man, open(os.path.join(m2, "manifest_shard001of001.json"), "w"))
        with self.assertRaises(ManifestMismatch):
            merge_results(m2)

    def test_sharding_by_conversation(self):
        from evaluation.runner import shard_conversations
        ids = [f"c{i}" for i in range(5)]
        parts = [shard_conversations(ids, i, 2) for i in range(2)]
        self.assertEqual(sorted(parts[0] + parts[1]), ids)
        self.assertFalse(set(parts[0]) & set(parts[1]))

    def test_plots_from_saved_rows(self):
        out = os.path.join(self.tmp, "analysis")
        paths = analyze(self.rows, out, n_boot=50)
        names = {os.path.basename(p) for p in paths}
        for prefix in ("completion.csv", "fig1_perf_vs_budget_", "fig2_tradeoff_", "fig3_recall_", "fig4_latency_",
                       "table5_ablations_", "table6_failure_attribution_", "examples_", "table7_references_"):
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        self.assertTrue(all("FIXTURE" in n for n in names if n != "completion.csv"))
        self.assertTrue(all(os.path.exists(p) for p in paths))


if __name__ == "__main__":
    unittest.main()
