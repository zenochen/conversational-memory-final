"""Normalized benchmark schema (v1), loading and validation. Torch-free.

One dataset file is JSON:

    {"schema_version": "1", "dataset": "locomo", "is_fixture": false, "source": {...},
     "conversations": [{"conversation_id": ..., "messages": [{"role", "text", "timestamp",
                        "external_id", "speaker"}...]}],
     "questions": [{"question_id", "conversation_id", "question", "gold_answers": [...],
                    "gold_source_ids": [external ids], "answerable", "category", "raw_category",
                    "split", "history_cutoff", "raw": {...}}],
     "audit": [{"kind", "conversation_id", "question_id", "detail"}]}

``history_cutoff`` is an exclusive index into the conversation's messages (None = the full observed
conversation). External IDs are kept verbatim; backend integer msg_ids are assigned only while
feeding history (``external_to_msg_id`` in the runner). Invalid or missing annotations are kept as
audit records, never repaired by guessing.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = "1"
ROLES = ("user", "assistant")


@dataclass
class Turn:
    role: str
    text: str
    timestamp: str
    external_id: str
    speaker: Optional[str] = None


@dataclass
class Conversation:
    conversation_id: str
    messages: List[Turn]
    split: Optional[str] = None


@dataclass
class Question:
    question_id: str
    conversation_id: str
    question: str
    gold_answers: List[str]
    gold_source_ids: List[str]
    answerable: bool
    category: str
    split: str
    raw_category: Optional[Any] = None
    history_cutoff: Optional[int] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def key(self, dataset: str) -> str:
        return f"{dataset}:{self.conversation_id}:{self.question_id}"


@dataclass
class Dataset:
    dataset: str
    conversations: Dict[str, Conversation]
    questions: List[Question]
    is_fixture: bool = False
    source: Dict[str, Any] = field(default_factory=dict)
    audit: List[Dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version, "dataset": self.dataset, "is_fixture": self.is_fixture,
            "source": self.source,
            "conversations": [asdict(c) for c in self.conversations.values()],
            "questions": [asdict(q) for q in self.questions],
            "audit": self.audit,
        }

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1, ensure_ascii=False)

    def select(self, split: Optional[str] = None, limit: Optional[int] = None) -> List[Question]:
        """Questions of a split in file order; ``limit`` keeps the first N (deterministic)."""
        qs = [q for q in self.questions if split in (None, "all") or q.split == split]
        return qs[:limit] if limit is not None else qs

    def history(self, q: Question) -> List[Turn]:
        msgs = self.conversations[q.conversation_id].messages
        return msgs if q.history_cutoff is None else msgs[:q.history_cutoff]


def from_dict(d: Dict[str, Any]) -> Dataset:
    if str(d.get("schema_version")) != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {d.get('schema_version')!r} (expected {SCHEMA_VERSION})")
    convs = {}
    for c in d["conversations"]:
        conv = Conversation(c["conversation_id"], [Turn(**m) for m in c["messages"]], c.get("split"))
        if conv.conversation_id in convs:
            raise ValueError(f"duplicate conversation_id {conv.conversation_id!r}")
        convs[conv.conversation_id] = conv
    qs = [Question(**q) for q in d["questions"]]
    return Dataset(d["dataset"], convs, qs, bool(d.get("is_fixture", False)), d.get("source", {}),
                   list(d.get("audit", [])), str(d["schema_version"]))


def load_dataset(path: str) -> Dataset:
    with open(path) as f:
        return from_dict(json.load(f))


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate(ds: Dataset) -> List[Dict[str, Any]]:
    """Return audit records for every problem found (empty list = clean). Never modifies ``ds``.

    Checks: roles; unique external IDs per conversation; unique question keys; questions point to
    a known conversation; cutoff in range; every gold source ID was observed *before* the cutoff;
    answerable questions have at least one non-empty answer and at least one gold source;
    unanswerable questions are allowed to have no gold source.
    """
    problems: List[Dict[str, Any]] = []

    def bad(kind, conv=None, qid=None, detail=""):
        problems.append({"kind": kind, "conversation_id": conv, "question_id": qid, "detail": detail})

    positions: Dict[str, Dict[str, int]] = {}
    for cid, conv in ds.conversations.items():
        pos: Dict[str, int] = {}
        for i, m in enumerate(conv.messages):
            if m.role not in ROLES:
                bad("bad_role", cid, None, f"{m.external_id}: {m.role!r}")
            if m.external_id in pos:
                bad("duplicate_external_id", cid, None, m.external_id)
            pos.setdefault(m.external_id, i)
            if not m.text.strip():
                bad("empty_message", cid, None, m.external_id)
        positions[cid] = pos

    seen = set()
    for q in ds.questions:
        key = (q.conversation_id, q.question_id)
        if key in seen:
            bad("duplicate_question_id", q.conversation_id, q.question_id)
        seen.add(key)
        if q.conversation_id not in ds.conversations:
            bad("unknown_conversation", q.conversation_id, q.question_id)
            continue
        n = len(ds.conversations[q.conversation_id].messages)
        cutoff = n if q.history_cutoff is None else q.history_cutoff
        if not 0 < cutoff <= n:
            bad("bad_cutoff", q.conversation_id, q.question_id, str(q.history_cutoff))
        pos = positions[q.conversation_id]
        for g in q.gold_source_ids:
            if g not in pos:
                bad("unknown_gold_source", q.conversation_id, q.question_id, g)
            elif pos[g] >= cutoff:
                bad("future_gold_source", q.conversation_id, q.question_id, g)
        if q.answerable:
            if not any(str(a).strip() for a in q.gold_answers):
                bad("missing_answer", q.conversation_id, q.question_id)
            if not q.gold_source_ids:
                bad("missing_gold_source", q.conversation_id, q.question_id)
    return problems


def valid_gold_ids(ds: Dataset, q: Question) -> Tuple[List[str], List[str]]:
    """(gold IDs observed before the cutoff, invalid gold IDs). Order and duplicates removed."""
    conv = ds.conversations[q.conversation_id]
    cutoff = len(conv.messages) if q.history_cutoff is None else q.history_cutoff
    pos = {m.external_id: i for i, m in enumerate(conv.messages)}
    good, badl = [], []
    for g in dict.fromkeys(q.gold_source_ids):
        (good if g in pos and pos[g] < cutoff else badl).append(g)
    return good, badl


def check_disjoint_splits(ds: Dataset) -> None:
    """Raise if any conversation contributes questions to more than one split (no leakage)."""
    splits: Dict[str, set] = {}
    for q in ds.questions:
        splits.setdefault(q.conversation_id, set()).add(q.split)
    mixed = {c: s for c, s in splits.items() if len(s) > 1}
    if mixed:
        raise ValueError(f"conversations shared across splits: {mixed}")
