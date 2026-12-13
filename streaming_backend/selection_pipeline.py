"""Query-aware retrieval wrapper and the production factory for the UI (Caleb's part).

``RetrievalPipeline`` calls ``select(candidates, budget, cost)`` without the question, so it cannot
compute question-to-chunk cosine. ``QueryAwareRetriever`` is a drop-in ``retriever(req)`` callable
that reuses ``archive.search`` (Heyi's BM25 / embeddings / RRF and request filters, unchanged), runs
the configured selector, and records a ``SelectionTrace`` for every call. All work happens inside
the call, so the backend's ``retrieval_ms`` covers search + encoding + selection.

Strict budgets: when built with ``backend=...``, packing uses a question-aware cost that tokenizes the
exact user turn the backend will insert (evidence block + question, in the backend's presentation
order) and subtracts the plain question turn. That is the same arithmetic that produces
``AnswerStats.evidence_tokens``, so ``stats.evidence_tokens <= E`` holds for every finite budget.
The budget is also capped by the room left in the recent window; a question that cannot fit at all
raises ``QuestionDoesNotFit`` (nothing is truncated).

Torch is not imported here; the backend object is used only through its formatting methods.
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional

from .archive import MessageArchive
from .embeddings import encode_texts
from .records import EvidenceRecord, RetrievalRequest
from .selection import (
    BASELINE, PRODUCTION, CostFn, SelectionConfig, SelectionTrace, select_evidence,
    validate_budget,
)


class QuestionDoesNotFit(ValueError):
    """The plain question turn alone does not fit in the recent window."""


def question_aware_cost(backend, question: str) -> CostFn:
    """Exact incremental tokens of evidence + question over the plain question (backend formatting)."""
    gen = len(backend.fmt.generation_prompt_ids())
    plain = len(backend.fmt.message_ids("user", question)) + gen

    def cost(records: List[EvidenceRecord]) -> int:
        if not records:
            return 0
        text = backend.user_turn_text(question, backend.order_evidence(list(records)))
        return len(backend.fmt.message_ids("user", text)) + gen - plain

    cost.plain_tokens = plain  # type: ignore[attr-defined]
    return cost


def window_room(backend, question: str) -> Optional[int]:
    """Evidence tokens that still fit next to the question in the recent window (None = unbounded)."""
    if backend.capacity is None:
        return None
    plain = len(backend.fmt.message_ids("user", question)) + len(backend.fmt.generation_prompt_ids())
    room = backend.capacity - backend.cache.n_protected - plain
    if room < 0:
        raise QuestionDoesNotFit(
            f"question turn is {plain} tokens; recent window is {backend.capacity - backend.cache.n_protected}")
    return room


def effective_budget(budget: Optional[int], room: Optional[int]) -> Optional[int]:
    validate_budget(budget)
    if room is None:
        return budget
    return room if budget is None else min(budget, room)


class QueryAwareRetriever:
    """``retriever(req) -> List[EvidenceRecord]`` with gate/dedup/packing and a per-call trace.

    Args:
        archive: the session's ``MessageArchive`` (exposed as ``.archive`` for ``ChatAdapter.reset``).
        config: ``SelectionConfig``; ``BASELINE`` gives plain greedy packing (no gate, no dedup).
        mode: "bm25", "embedding" or "hybrid" (passed to ``archive.search``).
        backend: optional ``StreamingChatBackend``; enables the strict question-aware cost.
    """

    def __init__(
        self,
        archive: MessageArchive,
        config: SelectionConfig = BASELINE,
        *,
        mode: str = "hybrid",
        k: int = 20,
        per_ranker_k: int = 20,
        rrf_constant: float = 60,
        backend=None,
    ) -> None:
        if config.needs_vectors and archive.encoder is None:
            raise ValueError(f"config {config.name!r} needs an archive created with an encoder")
        self.archive = archive
        self.config = config
        self.mode = mode
        self.k = k
        self.per_ranker_k = per_ranker_k
        self.rrf_constant = rrf_constant
        self.backend = backend
        self.last_trace: Optional[SelectionTrace] = None
        self.on_trace: List[Callable[[SelectionTrace], None]] = []

    def __call__(self, req: RetrievalRequest) -> List[EvidenceRecord]:
        t0 = time.perf_counter()
        self.last_trace = None  # no state from an earlier call survives a failing call
        budget = req.budget_tokens
        validate_budget(budget)
        cost: CostFn = req.evidence_cost
        cost_mode = "backend"
        if self.backend is not None:
            budget = effective_budget(budget, window_room(self.backend, req.question))
            cost = question_aware_cost(self.backend, req.question)
            cost_mode = "question_aware"

        candidates = self.archive.search(
            req.question, k=self.k, mode=self.mode, before_msg_id=req.before_msg_id,
            exclude_ids=req.in_window_ids, per_ranker_k=self.per_ranker_k, rrf_constant=self.rrf_constant,
        )
        qvec = None
        if self.config.needs_vectors and candidates:
            qvec = encode_texts(self.archive.encoder, [req.question])[0]
        selected, trace = select_evidence(
            req.question, candidates, budget, cost, self.config,
            query_vector=qvec, vector_of=self.archive.get_embedding, mode=self.mode,
        )
        trace.budget_tokens = req.budget_tokens
        trace.effective_budget = budget
        trace.cost_mode = cost_mode
        if self.backend is not None:
            trace.presentation_order = self.backend.evidence_order
        trace.retrieval_s = time.perf_counter() - t0
        self.last_trace = trace
        for cb in self.on_trace:
            cb(trace)
        return selected


def attach_archive(backend, archive: MessageArchive) -> MessageArchive:
    """Register ``archive.add`` on the backend exactly once; backfill messages already in the session."""
    already = any(getattr(cb, "__self__", None) is archive and getattr(cb, "__name__", "") == "add"
                  for cb in backend.on_message_added)
    if not already:
        for mid in sorted(backend.messages):
            try:
                archive.get(mid)
            except KeyError:
                archive.add(backend.messages[mid])
        backend.on_message_added.append(archive.add)
    return archive


def make_production_retriever(backend, *, encoder=None, config: SelectionConfig = PRODUCTION,
                              mode: str = "hybrid", archive: Optional[MessageArchive] = None,
                              strict_budget: bool = True) -> QueryAwareRetriever:
    """Session-scoped archive + query-aware retriever, registered on the backend's message callback."""
    if archive is None:
        if encoder is None:
            from .embeddings import load_embedding_model
            encoder = load_embedding_model()
        archive = MessageArchive(backend.tok, encoder=encoder)
    attach_archive(backend, archive)
    return QueryAwareRetriever(archive, config, mode=mode, backend=backend if strict_budget else None)


def make_production_adapter(backend, *, encoder=None, config: SelectionConfig = PRODUCTION,
                            evidence_budget: int = 256, mode: str = "hybrid"):
    """What Felix's UI needs: ``ChatAdapter`` with the production retriever (E=256 by default).

        adapter = make_production_adapter(StreamingChatBackend.from_pretrained(capacity=2048))
        for update in adapter.send("When is my dentist appointment?", use_retrieval=True): ...
        adapter.retriever.last_trace   # what was selected / rejected and why

    ``use_retrieval=False`` gives the StreamingLLM-only answer; ``adapter.reset()`` also clears the
    archive (through ``retriever.archive``).
    """
    from .adapter import ChatAdapter

    retriever = make_production_retriever(backend, encoder=encoder, config=config, mode=mode)
    return ChatAdapter(backend, retriever=retriever, evidence_budget=evidence_budget)
