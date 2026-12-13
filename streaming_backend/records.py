"""Plain data records shared by the backend, the retrieval code, and the UI.

This file deliberately does NOT import torch, so teammates can import these
classes on a laptop with no GPU (e.g. to build the Gradio UI against MockAdapter).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set


@dataclass
class Message:
    """One conversation message, as stored in the transcript and sent to the archive."""

    msg_id: int          # increasing integer, unique within a session (this is the "source ID")
    role: str            # "user" or "assistant"
    text: str
    timestamp: str       # free-form string, e.g. "2026-11-24 14:05"
    n_tokens: int = 0    # tokens this message occupies in the KV cache (including chat-template headers)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceRecord:
    """One retrieved piece of an old message, ready to be shown to the model.

    Heyi's retriever / Caleb's packer produce a list of these; the backend only
    formats and inserts them.
    """

    source_id: int                 # msg_id of the archived message this text came from
    speaker: str                   # "user" / "assistant"
    timestamp: str
    text: str                      # the chunk text (may be part of a longer message)
    score: float = 0.0             # retrieval score, only for display / analysis
    chunk_id: Optional[str] = None # e.g. "17:2" for chunk 2 of message 17

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalRequest:
    """What the backend hands to a retriever: `retriever(request) -> List[EvidenceRecord]`."""

    question: str
    budget_tokens: Optional[int]        # E: max tokens the evidence block may use (None = no limit)
    in_window_ids: Set[int]             # msg_ids still fully inside the recent window (skip these)
    before_msg_id: int                  # only messages with msg_id < this existed at question time
    evidence_cost: Callable[[List[EvidenceRecord]], int]  # exact token count of a formatted evidence block


@dataclass
class AnswerStats:
    """Everything the status panel and the benchmark runner need about one answer."""

    capacity: Optional[int]        # C (None = full-history cache)
    n_protected: int               # sink / pinned-system-prompt tokens that are never evicted
    cache_len_before: int          # tokens in cache just before the question
    history_tokens_before: int     # conversation-history tokens in cache before the question
    history_tokens_at_first_token: int  # ... still present when the first answer token is produced
    displaced_tokens: int          # history_tokens_before - history_tokens_at_first_token
    evidence_tokens: int           # tokens of the inserted evidence block (0 when no evidence)
    question_tokens: int           # tokens of the question turn + assistant header
    answer_tokens: int
    retrieval_ms: float            # time spent in the retriever (0 if evidence was passed in)
    prefill_ms: float              # evidence + question prefill, ending at the first answer token
    ttft_ms: float                 # retrieval_ms + prefill_ms
    decode_ms: float               # time for the remaining answer tokens
    tokens_per_s: float            # decode speed
    peak_gpu_mem_mb: Optional[float]  # peak GPU memory during this answer (CUDA: exact; Apple MPS: sampled
                                      # after every forward pass; CPU: None)
    cache_mb: float                # bytes held by the KV cache right after prefill
    evicted_total: int             # tokens evicted since the session started (live conversation only)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnswerResult:
    question: str
    answer: str
    evidence: List[EvidenceRecord] = field(default_factory=list)
    stats: Optional[AnswerStats] = None
    question_msg_id: Optional[int] = None  # set when the turn was committed to the conversation
    answer_msg_id: Optional[int] = None
    replay_id: Optional[int] = None        # pass to backend.replay(...) to re-run this question

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d
