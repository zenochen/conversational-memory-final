"""Controlled planted-fact generator: structure, determinism, placement and answer-integrity checks."""
import collections
import json
import unittest

from evaluation.controlled import CATEGORIES, OLD_TYPES, generate_controlled
from evaluation.datasets import check_disjoint_splits, from_dict, validate
from evaluation.metrics import contains_answer


def fake_count(role, text):           # deterministic stand-in for the Llama chat-template token count
    return 5 + int(len(text.split()) * 1.35) + text.count(",")


class TestControlled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate_controlled(fake_count)

    def test_sizes_splits_and_categories(self):
        ds = self.ds
        self.assertEqual(len(ds.conversations), 50)
        self.assertEqual(collections.Counter(q.split for q in ds.questions), {"dev": 50, "test": 200})
        check_disjoint_splits(ds)
        cats = collections.Counter(q.category for q in ds.questions)
        self.assertEqual(set(cats), set(CATEGORIES))
        self.assertEqual(cats["recent"], 50)
        self.assertEqual(cats["unanswerable"], 50)
        for c in OLD_TYPES:
            self.assertEqual(cats[c], 30)
            self.assertEqual(sum(q.category == c for q in ds.questions if q.split == "dev"), 6)
        per_conv = collections.Counter(q.conversation_id for q in ds.questions)
        self.assertEqual(set(per_conv.values()), {5})
        sub = collections.Counter(q.raw["subtype"] for q in ds.questions if q.category == "unanswerable")
        self.assertEqual(sub, {"near_miss": 25, "absent": 25})

    def test_validates_clean_and_round_trips(self):
        self.assertEqual(validate(self.ds), [])
        self.assertFalse(self.ds.is_fixture)
        again = from_dict(json.loads(json.dumps(self.ds.to_dict())))
        self.assertEqual(again.to_dict(), self.ds.to_dict())

    def test_deterministic(self):
        self.assertEqual(generate_controlled(fake_count).to_dict(), self.ds.to_dict())
        self.assertNotEqual(generate_controlled(fake_count, seed=1).to_dict(), self.ds.to_dict())

    def test_token_lengths_and_placement(self):
        ds = self.ds
        for cid, conv in ds.conversations.items():
            sizes = [fake_count(m.role, m.text) for m in conv.messages]
            self.assertGreaterEqual(sum(sizes), 8000, cid)
            self.assertLessEqual(sum(sizes), 17000, cid)
        for q in ds.questions:
            for t in q.raw["gold_tail_tokens"]:
                if q.category == "recent":
                    self.assertLessEqual(t, 1500, q.question_id)       # resident in the 2,048-token cache
                else:
                    self.assertGreaterEqual(t, 3000, q.question_id)    # evicted

    def test_answers_only_in_gold_messages(self):
        ds = self.ds
        for q in ds.questions:
            msgs = ds.conversations[q.conversation_id].messages
            if not q.answerable:
                self.assertEqual(q.gold_answers, [])
                self.assertEqual(q.gold_source_ids, [])
                continue
            hits = {m.external_id for m in msgs if contains_answer(m.text, q.gold_answers)}
            self.assertEqual(hits, set(q.gold_source_ids), q.question_id)

    def test_category_construction(self):
        ds = self.ds
        for q in ds.questions:
            msgs = {m.external_id: m for m in ds.conversations[q.conversation_id].messages}
            order = list(msgs)
            if q.category == "repeated":
                self.assertEqual(len(q.gold_source_ids), 3)
                texts = [msgs[g].text for g in q.gold_source_ids]
                self.assertEqual(texts[0], texts[1])                   # exact repeat
                self.assertNotEqual(texts[0], texts[2])                # reworded repeat
            elif q.category == "correction":
                old = q.raw["superseded_id"]
                self.assertLess(order.index(old), order.index(q.gold_source_ids[0]))
                self.assertTrue(contains_answer(msgs[old].text, q.raw["superseded_answers"]))
                self.assertFalse(contains_answer(msgs[old].text, q.gold_answers))
            elif q.category == "distractor":
                others = [m for m in msgs.values() if contains_answer(m.text, q.raw["distractor_answers"])]
                self.assertEqual(len(others), 1)
                self.assertIn(q.raw["distractor_who"], others[0].text)
            elif q.category == "unanswerable" and q.raw["subtype"] == "near_miss":
                self.assertIn(q.raw["asked_about"], q.question)
                self.assertTrue(any(q.raw["own_value"] in m.text for m in msgs.values()))
            else:
                self.assertEqual(len(q.gold_source_ids), 1 if q.answerable else 0)

    def test_filler_has_no_digits(self):
        for conv in self.ds.conversations.values():
            fill = [m for m in conv.messages if not any(ch.isdigit() for ch in m.text)]
            self.assertGreater(len(fill), 0.8 * len(conv.messages))


if __name__ == "__main__":
    unittest.main()
