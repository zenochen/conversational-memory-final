"""The adapter between the browser interface (Felix) and the runtime (this backend).

The UI only calls the methods below and only receives plain Python data
(str / dict / list), so it never imports torch or touches the KV cache.

    adapter = ChatAdapter(backend, retriever=archive, evidence_budget=256)   # real model, GPU
    adapter = MockAdapter()                                                   # no GPU: canned replies

    for update in adapter.send("When is my dentist appointment?", use_retrieval=True):
        chatbot_text = update.text          # grows as tokens stream in
        if update.done:
            show(update.evidence, update.stats, update.status)

Gradio streams any generator, so `send` / `replay` can be used directly in a gr.Blocks callback.
This file does not import torch (MockAdapter works on any laptop).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

from .records import AnswerResult, EvidenceRecord, Message


@dataclass
class TurnUpdate:
    text: str                                  # full answer text so far
    done: bool = False
    evidence: List[Dict[str, Any]] = field(default_factory=list)  # [] = explicit empty result
    stats: Optional[Dict[str, Any]] = None     # AnswerStats as a dict (only when done)
    status: Optional[Dict[str, Any]] = None    # cache occupancy etc. (only when done)
    replay_id: Optional[int] = None            # pass to adapter.replay(...) later
    retrieval_used: bool = False


class ChatAdapter:
    def __init__(self, backend, retriever: Optional[Callable] = None, evidence_budget: int = 256):
        self.backend = backend
        self.retriever = retriever
        self.evidence_budget = evidence_budget

    # -- session ---------------------------------------------------------------
    def reset(self, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        self.backend.reset(system_prompt)
        if hasattr(self.retriever, "archive"):
            self.retriever.archive.clear()
        return self.status()

    def status(self) -> Dict[str, Any]:
        return self.backend.status()

    def transcript(self) -> List[Dict[str, Any]]:
        evicted = self.backend.evicted_ids()
        return [dict(m.to_dict(), evicted=m.msg_id in evicted) for m in self.backend.messages.values()]

    # -- chat ------------------------------------------------------------------
    def _run(self, stream, use_retrieval: bool) -> Iterator[TurnUpdate]:
        text = ""
        for item in stream:
            if isinstance(item, AnswerResult):
                yield TurnUpdate(
                    text=item.answer, done=True,
                    evidence=[e.to_dict() for e in item.evidence],
                    stats=item.stats.to_dict() if item.stats else None,
                    status=self.status(), replay_id=item.replay_id, retrieval_used=use_retrieval,
                )
            else:
                text += item
                yield TurnUpdate(text=text)

    def send(self, user_text: str, use_retrieval: bool = True) -> Iterator[TurnUpdate]:
        retr = self.retriever if (use_retrieval and self.retriever is not None) else None
        stream = self.backend.answer_stream(user_text, retriever=retr, evidence_budget=self.evidence_budget)
        return self._run(stream, retr is not None)

    def replay(self, replay_id: int, use_retrieval: bool) -> Iterator[TurnUpdate]:
        """Re-run an earlier question from the cache as it was just before it, retrieval off or on."""
        retr = self.retriever if (use_retrieval and self.retriever is not None) else None
        stream = self.backend.replay_stream(replay_id, retriever=retr, evidence_budget=self.evidence_budget)
        return self._run(stream, retr is not None)


class MockAdapter:
    """Same interface as ChatAdapter, with fake answers/evidence/stats. For building the UI without a GPU."""

    def __init__(self, capacity: int = 2048, token_delay_s: float = 0.03):
        self.capacity = capacity
        self.delay = token_delay_s
        self.reset()

    def reset(self, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        self.messages: List[Message] = []
        self.tokens = 60
        self.turns: Dict[int, str] = {}
        return self.status()

    def status(self) -> Dict[str, Any]:
        cache_len = min(self.tokens, self.capacity)
        return {"cache_len": cache_len, "capacity": self.capacity, "protected": 60,
                "history_tokens": cache_len - 60, "messages": len(self.messages),
                "messages_fully_in_window": len(self.messages), "messages_evicted": 0,
                "tokens_evicted": max(0, self.tokens - self.capacity), "tokens_seen": self.tokens,
                "cache_mb": round(cache_len * 0.109, 1)}

    def transcript(self) -> List[Dict[str, Any]]:
        return [dict(m.to_dict(), evicted=False) for m in self.messages]

    def _fake(self, question: str, use_retrieval: bool, rid: int) -> Iterator[TurnUpdate]:
        ev = []
        if use_retrieval and self.messages:
            m = self.messages[0]
            ev = [EvidenceRecord(m.msg_id, m.role, m.timestamp, m.text, 1.0).to_dict()]
        answer = f"(mock answer, retrieval {'on' if use_retrieval else 'off'}) You asked: {question}"
        text = ""
        for word in answer.split(" "):
            text = (text + " " + word).strip()
            time.sleep(self.delay)
            yield TurnUpdate(text=text)
        stats = {"evidence_tokens": 40 * len(ev), "displaced_tokens": 40 * len(ev) + 20,
                 "retrieval_ms": 12.0 if ev else 0.0, "prefill_ms": 85.0, "ttft_ms": 97.0 if ev else 85.0,
                 "answer_tokens": len(answer.split()), "tokens_per_s": 30.0}
        yield TurnUpdate(text=text, done=True, evidence=ev, stats=stats, status=self.status(),
                         replay_id=rid, retrieval_used=use_retrieval)

    def send(self, user_text: str, use_retrieval: bool = True) -> Iterator[TurnUpdate]:
        rid = len(self.turns)
        self.turns[rid] = user_text
        final = None
        for u in self._fake(user_text, use_retrieval, rid):
            final = u
            yield u
        now = time.strftime("%Y-%m-%d %H:%M")
        self.messages.append(Message(len(self.messages), "user", user_text, now, 20))
        self.messages.append(Message(len(self.messages), "assistant", final.text, now, 30))
        self.tokens += 50

    def replay(self, replay_id: int, use_retrieval: bool) -> Iterator[TurnUpdate]:
        return self._fake(self.turns[replay_id], use_retrieval, replay_id)
