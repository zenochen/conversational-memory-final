"""Schema, loader, validator and fixture tests (torch-free)."""
import json
import os
import tempfile
import unittest
from dataclasses import replace

from evaluation.datasets import (
    Dataset, check_disjoint_splits, from_dict, load_dataset, valid_gold_ids, validate,
)
from evaluation.fixtures import controlled_fixture

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "controlled_fixture.json")


class DatasetTests(unittest.TestCase):
    def test_committed_fixture_loads_clean_and_is_labeled(self):
        ds = load_dataset(FIXTURE)
        self.assertTrue(ds.is_fixture)
        self.assertIn("SYNTHETIC", ds.source["note"])
        self.assertEqual(validate(ds), [])
        self.assertEqual(ds.to_dict(), controlled_fixture(40).to_dict())  # regenerable, deterministic
        cats = {q.category for q in ds.questions}
        self.assertTrue({"old", "recent", "correction", "paraphrase", "unanswerable"} <= cats)

    def test_roundtrip_and_schema_version(self):
        ds = controlled_fixture(4)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            ds.save(p)
            self.assertEqual(load_dataset(p).to_dict(), ds.to_dict())
            raw = json.load(open(p))
        raw["schema_version"] = "0"
        with self.assertRaises(ValueError):
            from_dict(raw)

    def test_validator_reports_without_repairing(self):
        ds = controlled_fixture(4)
        q0 = ds.questions[0]
        ds.questions += [
            replace(q0, question_id="unk", gold_source_ids=["NOPE"]),
            replace(q0, question_id="fut", gold_source_ids=["R1"], history_cutoff=5),
            replace(q0, question_id="noans", gold_answers=[" "]),
            replace(q0, question_id="nogold", gold_source_ids=[]),
            replace(q0, question_id="unk"),
            replace(q0, question_id="badconv", conversation_id="zzz"),
        ]
        kinds = sorted(p["kind"] for p in validate(ds))
        self.assertEqual(kinds, sorted(["unknown_gold_source", "future_gold_source", "missing_answer",
                                        "missing_gold_source", "duplicate_question_id", "unknown_conversation"]))
        self.assertEqual(ds.questions[-6].gold_source_ids, ["NOPE"])  # untouched
        good, bad = valid_gold_ids(ds, ds.questions[-5])
        self.assertEqual((good, bad), ([], ["R1"]))

    def test_unanswerable_needs_no_gold_and_ids_are_stable(self):
        ds = controlled_fixture(4)
        u = [q for q in ds.questions if not q.answerable][0]
        self.assertEqual(u.gold_source_ids, [])
        self.assertEqual(u.key("controlled_fixture"), "controlled_fixture:ctrl-0:unanswerable")

    def test_split_disjointness(self):
        ds = controlled_fixture(4)
        check_disjoint_splits(ds)
        ds.questions.append(replace(ds.questions[0], question_id="x", split="test"))
        with self.assertRaises(ValueError):
            check_disjoint_splits(ds)

    def test_select_is_deterministic(self):
        ds = controlled_fixture(4)
        self.assertEqual([q.question_id for q in ds.select("dev", 2)], ["old-locker", "old-paraphrase"])
        self.assertEqual(ds.select("test"), [])
        self.assertEqual(len(ds.select("all")), 5)


if __name__ == "__main__":
    unittest.main()
