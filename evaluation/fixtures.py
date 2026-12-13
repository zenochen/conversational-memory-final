"""A tiny, clearly labeled SYNTHETIC controlled-question fixture (``is_fixture: true``).

This is NOT the controlled benchmark (evaluation/controlled.py). It exists to exercise the loader, validator, runner and
metrics, and to give the real-model pilot a planted-fact demonstration. Never report its numbers
as benchmark results. Structure: planted facts early (old), a later correction, a paraphrased
question, a distractor with a similar surface form, a recent fact near the end, and an
unanswerable question, separated by deterministic filler chat.
"""
from __future__ import annotations

import random
from typing import List

from .datasets import SCHEMA_VERSION, Conversation, Dataset, Question, Turn

_TOPICS = ["the weather", "lunch", "a podcast", "the train", "a board game", "houseplants", "a movie",
           "running shoes", "coffee", "a museum", "the garden", "a recipe", "music", "a bike ride"]
_USER = ["I keep thinking about {t} lately.", "Do you have opinions on {t}?", "Tell me something fun about {t}.",
         "Yesterday I spent a while on {t}, nothing special.", "My friend talked about {t} for an hour."]
_ASSISTANT = ["That sounds pleasant; {t} can be a nice break in the day.",
              "Many people enjoy {t}, and it is easy to get into.",
              "Here is a light thought on {t}: small routines add up over time.",
              "I am happy to chat about {t} whenever you like."]


def _filler(rng: random.Random, n: int, day: int) -> List[Turn]:
    out = []
    for i in range(n):
        t = rng.choice(_TOPICS)
        role = "user" if i % 2 == 0 else "assistant"
        text = rng.choice(_USER if role == "user" else _ASSISTANT).format(t=t)
        out.append(Turn(role, text, f"2026-11-{day:02d} 1{i % 10}:00", f"F{day}-{i}", role))
    return out


def controlled_fixture(n_filler: int = 40, seed: int = 0, split: str = "dev") -> Dataset:
    rng = random.Random(seed)
    turns: List[Turn] = []

    def say(eid, role, text, ts):
        turns.append(Turn(role, text, ts, eid, role))

    say("P1", "user", "My gym locker code is 4719.", "2026-11-01 09:00")
    say("P1a", "assistant", "Got it, your gym locker code is 4719.", "2026-11-01 09:00")
    say("P2", "user", "My dentist appointment is on Tuesday at 3:30 pm.", "2026-11-01 09:05")
    say("P3", "user", "My pet rabbit is named Biscuit.", "2026-11-01 09:10")
    say("D1", "user", "My neighbor's locker code at the pool is 8812, not mine.", "2026-11-01 09:12")
    turns += _filler(rng, n_filler, 2)
    say("C1", "user", "Update: the dentist moved my appointment to Thursday at 3:30 pm.", "2026-11-05 10:00")
    turns += _filler(rng, n_filler, 6)
    say("R1", "user", "I just parked on level 6 of the garage.", "2026-11-09 18:00")
    say("R1a", "assistant", "Noted, level 6.", "2026-11-09 18:00")

    def q(qid, question, answers, gold, answerable, category):
        return Question(qid, "ctrl-0", question, answers, gold, answerable, category, split, category, None, {})

    questions = [
        q("old-locker", "What is my gym locker code?", ["4719"], ["P1"], True, "old"),
        q("old-paraphrase", "What's the name of my bunny?", ["Biscuit"], ["P3"], True, "paraphrase"),
        q("correction", "When is my dentist appointment now?", ["Thursday"], ["P2", "C1"], True, "correction"),
        q("recent", "Which garage level did I park on?", ["6", "level 6", "six"], ["R1"], True, "recent"),
        q("unanswerable", "What is my sister's favorite color?", [], [], False, "unanswerable"),
    ]
    return Dataset("controlled_fixture", {"ctrl-0": Conversation("ctrl-0", turns, split)}, questions,
                   is_fixture=True, source={"generator": "evaluation.fixtures.controlled_fixture",
                                            "n_filler": n_filler, "seed": seed,
                                            "note": "SYNTHETIC FIXTURE - not the controlled benchmark"},
                   schema_version=SCHEMA_VERSION)
