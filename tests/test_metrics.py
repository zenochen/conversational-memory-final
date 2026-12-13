"""Answer, abstention, recall, stratum and attribution metric tests."""
import unittest

from evaluation import metrics as M


class AnswerMetricTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(M.normalize_answer("The  Code is 4,719!"), "code is 4,719")
        self.assertEqual(M.normalize_answer("At 3:30 PM, on 2023-05-08."), "at 3:30 pm on 2023-05-08")
        self.assertEqual(M.normalize_answer("Mel's dog"), "mels dog")

    def test_token_boundaries_and_aliases(self):
        self.assertTrue(M.contains_answer("Your code is 12.", ["12"]))
        self.assertFalse(M.contains_answer("Your code is 123.", ["12"]))
        self.assertFalse(M.contains_answer("The mayor came", ["may"]))
        self.assertTrue(M.contains_answer("It moved to Thursday at 3:30 pm", ["Friday", "thursday"]))
        self.assertFalse(M.contains_answer("at 3:300", ["3:30"]))
        self.assertTrue(M.contains_answer("Level six.", ["6", "six"]))
        self.assertFalse(M.contains_answer("anything", []))
        # documented weakness: contradictions still contain the alias
        self.assertTrue(M.contains_answer("Not Tuesday, it is Thursday", ["Tuesday"]))

    def test_f1_em(self):
        self.assertAlmostEqual(M.token_f1("7 May 2023", "7 May 2023"), 1.0)
        self.assertAlmostEqual(M.token_f1("on 7 May", "7 May 2023"), 2 * (2 / 3) * (2 / 3) / (4 / 3))
        self.assertEqual(M.token_f1("", "x"), 0.0)
        self.assertEqual(M.max_f1("painter", ["artist; painter", "artist", "painter"]), 1.0)
        self.assertTrue(M.exact_match("The Artist.", ["artist"]))
        self.assertFalse(M.exact_match("artist painter", ["artist"]))
        self.assertAlmostEqual(M.f1_multi_upstream_style("camping, adopting a dog", ["camping", "adopting"]),
                               (1.0 + M.token_f1("adopting a dog", "adopting")) / 2)

    def test_abstention(self):
        for yes in ("I don't know.", "I do not know that.", "That was not mentioned in our conversation.",
                    "There is no information about it.", "I cannot determine that from what you told me."):
            self.assertTrue(M.is_abstention(yes), yes)
        for no in ("", "   ", "Skiing.", "She went skiing", "I know: skiing"):
            self.assertFalse(M.is_abstention(no), no)
        self.assertFalse(M.is_abstention("I don't know, maybe self-care is important", "self-care is important"))
        self.assertTrue(M.is_abstention("I don't know.", "self-care is important"))


class EvidenceMetricTests(unittest.TestCase):
    def test_recall(self):
        self.assertEqual(M.recall([1, 2], []), {"recall": None, "any_hit": None, "all_hit": None})
        self.assertEqual(M.recall([1, 5, 5], [1, 2]), {"recall": 0.5, "any_hit": True, "all_hit": False})
        self.assertEqual(M.recall([2, 1], [1, 2, 2]), {"recall": 1.0, "any_hit": True, "all_hit": True})

    def test_strata_precedence(self):
        cov = {1: 1.0, 2: 0.5, 3: 1.0}
        self.assertEqual(M.classify_stratum(True, [0], cov)["stratum"], "old")
        self.assertEqual(M.classify_stratum(True, [1, 3], cov)["stratum"], "recent")
        self.assertEqual(M.classify_stratum(True, [2], cov)["stratum"], "partial")
        self.assertEqual(M.classify_stratum(True, [0, 1], cov)["stratum"], "mixed")
        self.assertEqual(M.classify_stratum(False, [], cov)["stratum"], "unanswerable")
        self.assertEqual(M.classify_stratum(True, [], cov)["stratum"], "unknown")
        self.assertEqual(M.classify_stratum(False, [], cov, metadata_ok=False)["stratum"], "unknown")
        s = M.classify_stratum(True, [0, 2], cov)
        self.assertEqual(s["source_states"], {"0": "absent", "2": "partial"})
        self.assertEqual(s["source_coverage"], {"0": 0.0, "2": 0.5})

    def test_failure_attribution_hierarchy(self):
        kw = dict(correct=False, stratum="old", gold_msg_ids=[1, 2], archived_ids=[1, 2], retrieval_used=True)
        self.assertIsNone(M.attribute_failure(**dict(kw, correct=True), candidate_ids=[], selected_ids=[]))
        self.assertIsNone(M.attribute_failure(**dict(kw, stratum="recent"), candidate_ids=[], selected_ids=[]))
        self.assertEqual(M.attribute_failure(**dict(kw, retrieval_used=False), candidate_ids=[], selected_ids=[]), "no_retrieval")
        self.assertEqual(M.attribute_failure(**dict(kw, archived_ids=[1]), candidate_ids=[], selected_ids=[]), "archive_missing")
        self.assertEqual(M.attribute_failure(**kw, candidate_ids=[9], selected_ids=[]), "retrieval_miss")
        self.assertEqual(M.attribute_failure(**kw, candidate_ids=[1], selected_ids=[]), "selection_loss")
        self.assertEqual(M.attribute_failure(**kw, candidate_ids=[1, 2], selected_ids=[2]), "partial_evidence")
        self.assertEqual(M.attribute_failure(**kw, candidate_ids=[1, 2], selected_ids=[1, 2]), "generation_failure_candidate")


if __name__ == "__main__":
    unittest.main()
