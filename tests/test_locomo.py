"""LoCoMo conversion on a small sample shaped exactly like upstream locomo10.json (rev 3eb6f2c)."""
import unittest

from evaluation.datasets import validate
from evaluation.locomo import convert, make_split, parse_evidence


def sample(sid="conv-1"):
    return {
        "sample_id": sid,
        "conversation": {
            "speaker_a": "Caroline", "speaker_b": "Melanie",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Caroline", "dia_id": "D1:1", "text": "Hey Mel!"},
                {"speaker": "Melanie", "dia_id": "D1:2", "text": "Hi! I painted a sunrise.",
                 "img_url": ["http://x"], "blip_caption": "a photo of a sunrise painting", "query": "sunrise"},
            ],
            "session_10_date_time": "9 am on 1 June, 2023",
            "session_10": [{"speaker": "Caroline", "dia_id": "D10:1", "text": "I adopted a dog."}],
            "session_2_date_time": "2 pm on 9 May, 2023",
            "session_2": [{"speaker": "Melanie", "dia_id": "D2:1", "text": "Went camping."}],
        },
        "qa": [
            {"question": "When did Melanie paint?", "answer": 2022, "evidence": ["D1:2"], "category": 2},
            {"question": "What did they do?", "answer": "camping, adopting", "evidence": ["D2:1; D10:1"], "category": 1},
            {"question": "Likely job?", "answer": "artist; painter", "evidence": ["D1:2"], "category": 3},
            {"question": "Adversarial?", "evidence": ["D2:1"], "category": 5, "adversarial_answer": "skiing"},
            {"question": "Bad evidence", "answer": "x", "evidence": ["D", "D:11:26", "D9:9"], "category": 4},
        ],
        "event_summary": {"secret": "SUMMARY TEXT"}, "observation": {"o": "OBS"}, "session_summary": {"s": "SS"},
    }


class LocomoTests(unittest.TestCase):
    def setUp(self):
        self.ds = convert([sample()], {"conv-1": "dev"})
        self.conv = self.ds.conversations["conv-1"]

    def test_turn_order_roles_text_timestamps(self):
        self.assertEqual([t.external_id for t in self.conv.messages], ["D1:1", "D1:2", "D2:1", "D10:1"])
        self.assertEqual([t.role for t in self.conv.messages], ["user", "assistant", "assistant", "user"])
        self.assertEqual(self.conv.messages[1].text,
                         "Melanie: Hi! I painted a sunrise. [shares a photo: a photo of a sunrise painting]")
        self.assertEqual(self.conv.messages[2].timestamp, "2 pm on 9 May, 2023")
        self.assertEqual(self.conv.messages[0].speaker, "Caroline")

    def test_summaries_never_indexed(self):
        texts = " ".join(t.text for t in self.conv.messages)
        for hidden in ("SUMMARY TEXT", "OBS", "SS"):
            self.assertNotIn(hidden, texts)

    def test_questions_answers_and_multi_source(self):
        q = {x.question_id: x for x in self.ds.questions}
        self.assertEqual(q["q0000"].gold_answers, ["2022"])
        self.assertEqual(q["q0000"].category, "temporal")
        self.assertEqual(q["q0001"].gold_source_ids, ["D2:1", "D10:1"])
        self.assertEqual(q["q0001"].raw["answer_parts"], ["camping", "adopting"])
        self.assertEqual(q["q0002"].gold_answers, ["artist; painter", "artist", "painter"])
        adv = q["q0003"]
        self.assertFalse(adv.answerable)
        self.assertEqual((adv.gold_answers, adv.gold_source_ids), ([], []))
        self.assertEqual(adv.raw["adversarial_answer"], "skiing")
        self.assertEqual(adv.raw["distractor_source_ids"], ["D2:1"])
        self.assertEqual(q["q0004"].gold_source_ids, [])  # nothing guessed
        self.assertEqual(q["q0004"].raw["evidence"], ["D", "D:11:26", "D9:9"])  # raw preserved

    def test_audit_records(self):
        kinds = sorted(a["kind"] for a in self.ds.audit)
        self.assertEqual(kinds, sorted(["compound_evidence_split", "malformed_evidence", "malformed_evidence",
                                        "unknown_gold_source", "missing_gold_source"]))
        self.assertEqual([p["kind"] for p in validate(self.ds)], ["missing_gold_source"])

    def test_parse_evidence(self):
        self.assertEqual(parse_evidence(["D1:3"]), (["D1:3"], []))
        self.assertEqual(parse_evidence(["D9:1 D4:4 D4:6"])[0], ["D9:1", "D4:4", "D4:6"])
        self.assertEqual(parse_evidence(["D", "D1:1", "D1:1"]), (["D1:1"], [("D", "malformed_evidence")]))

    def test_split_deterministic_and_disjoint(self):
        ids = [f"conv-{i}" for i in range(10)]
        a, b = make_split(ids, 2, 0), make_split(list(reversed(ids)), 2, 0)
        self.assertEqual(a, b)
        self.assertEqual(sum(v == "dev" for v in a.values()), 2)
        self.assertNotEqual(make_split(ids, 2, 1), a)


if __name__ == "__main__":
    unittest.main()
