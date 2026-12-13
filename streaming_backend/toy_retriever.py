"""A deliberately simple stand-in retriever so the backend can be tested end to end today.

NOT the project's retriever: Heyi's archive (BM25 + embeddings + RRF) and Caleb's
evidence selection replace this. It shows the contract they need to meet:

    archive = KeywordRetriever(); archive.attach(backend)   # listens to backend.on_message_added
    backend.answer(question, retriever=archive, evidence_budget=256)
"""
from __future__ import annotations

import re
from typing import Dict, List

from .records import EvidenceRecord, Message, RetrievalRequest

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an and or of to in on at is are was were be been i you it my your me we do did "
            "what when where who which how that this for with as by from about can could would "
            "should will just have has had not no yes".split())


def _words(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


class KeywordRetriever:
    """Scores archived messages by word overlap with the question; packs greedily into the budget."""

    def __init__(self, top_k: int = 20):
        self.top_k = top_k
        self.archive: Dict[int, Message] = {}

    def attach(self, backend) -> "KeywordRetriever":
        backend.on_message_added.append(self.add)
        return self

    def add(self, msg: Message) -> None:
        self.archive[msg.msg_id] = msg

    def __call__(self, req: RetrievalRequest) -> List[EvidenceRecord]:
        q = _words(req.question)
        scored = []
        for mid, m in self.archive.items():
            if mid >= req.before_msg_id or mid in req.in_window_ids:
                continue
            overlap = len(q & _words(m.text))
            if overlap:
                scored.append((overlap, mid, m))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        chosen: List[EvidenceRecord] = []
        for score, mid, m in scored[: self.top_k]:
            cand = chosen + [EvidenceRecord(mid, m.role, m.timestamp, m.text, float(score))]
            if req.budget_tokens is None or req.evidence_cost(cand) <= req.budget_tokens:
                chosen = cand  # skip anything that would overflow E (proposal's packing rule)
        return chosen
