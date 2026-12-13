"""Budgeted evidence selection (Caleb's part): baseline packer, production selector, trace.

Torch-free (NumPy only), so it imports on any laptop.

Two layers:

* ``pack_greedy(candidates, budget_tokens, evidence_cost)`` - the shared baseline packer. It is the
  three-argument ``select`` callable that ``RetrievalPipeline`` expects, and every retrieval mode in
  the benchmark uses exactly this algorithm. Rank order; each prospective *whole* evidence list is
  measured with the formatted cost callback; an over-budget record is skipped and later records are
  still tried. No relevance gate, no deduplication, no truncation or rewriting.

* ``select_evidence(...)`` - the production selector: optional query-level cosine gate, conservative
  exact / semantic / containment deduplication (each independently switchable), then the same
  ``pack_greedy``. It needs the question and vectors, so it is driven by the query-aware wrapper in
  ``selection_pipeline.py``. It returns the selected records plus a ``SelectionTrace``.

Nothing here reads gold answers. ``EvidenceRecord.score`` (BM25 / cosine / RRF depending on mode) is
never modified; cosine similarities live in the trace only.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .records import EvidenceRecord

CostFn = Callable[[List[EvidenceRecord]], int]


# ====================================================================== budget validation
def validate_budget(budget_tokens: Optional[int]) -> None:
    """None = unlimited; otherwise a non-negative int (bool is rejected)."""
    if budget_tokens is None:
        return
    if isinstance(budget_tokens, bool) or not isinstance(budget_tokens, (int, np.integer)):
        raise ValueError(f"budget_tokens must be None or a non-negative integer, got {budget_tokens!r}")
    if budget_tokens < 0:
        raise ValueError(f"budget_tokens must be non-negative, got {budget_tokens}")


# ====================================================================== FR1: baseline packer
def pack_greedy(
    candidates: Sequence[EvidenceRecord],
    budget_tokens: Optional[int],
    evidence_cost: CostFn,
    *,
    rejected: Optional[List[Tuple[str, str]]] = None,
) -> List[EvidenceRecord]:
    """Greedy rank-order packing under the *formatted* evidence cost.

    Returns copies of the chosen records, in candidate (rank) order. ``rejected`` (optional) receives
    ``(chunk_id, "over_budget")`` for each skipped record.
    """
    validate_budget(budget_tokens)
    if not callable(evidence_cost):
        raise TypeError("evidence_cost must be callable")
    if not candidates or budget_tokens == 0:
        if rejected is not None and budget_tokens == 0:
            rejected.extend((_cid(c), "zero_budget") for c in candidates)
        return []
    selected: List[EvidenceRecord] = []
    for cand in candidates:
        prospective = selected + [replace(cand)]
        if budget_tokens is None or evidence_cost(list(prospective)) <= budget_tokens:
            selected = prospective
        elif rejected is not None:
            rejected.append((_cid(cand), "over_budget"))
    return selected


def _cid(r: EvidenceRecord) -> str:
    return r.chunk_id if r.chunk_id is not None else f"{r.source_id}:?"


# ====================================================================== configuration
@dataclass(frozen=True)
class SelectionConfig:
    """Independent feature switches for the production selector.

    gate_tau: cosine threshold; None disables the gate. Insert nothing unless some eligible
        candidate has cosine strictly greater than tau ("query" mode). "candidate" mode instead
        drops each individual candidate with cosine <= tau (a labeled ablation, not the primary).
    exact_dedup: drop a lower-ranked record whose (speaker, normalized text) equals a kept one.
    semantic_dedup: drop a lower-ranked record that is near-identical to a kept one by cosine AND
        passes every textual safeguard (see ``_semantic_duplicate``).
    containment_dedup: drop a lower-ranked record whose normalized text is contained in a kept
        record from the same speaker (no information lost).
    """

    name: str = "baseline"
    gate_tau: Optional[float] = None
    gate_mode: str = "query"
    exact_dedup: bool = False
    semantic_dedup: bool = False
    semantic_threshold: float = 0.92
    containment_dedup: bool = False
    provisional: bool = False   # True until tau / thresholds are frozen from dev tuning

    def __post_init__(self):
        if self.gate_mode not in ("query", "candidate"):
            raise ValueError("gate_mode must be 'query' or 'candidate'")
        if self.gate_tau is not None and not np.isfinite(self.gate_tau):
            raise ValueError("gate_tau must be finite or None")
        if not -1.0 <= self.semantic_threshold <= 1.0:
            raise ValueError("semantic_threshold must be in [-1, 1]")

    @property
    def needs_vectors(self) -> bool:
        return self.gate_tau is not None or self.semantic_dedup

    @property
    def is_baseline(self) -> bool:
        return not (self.needs_vectors or self.exact_dedup or self.containment_dedup)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SelectionConfig":
        return cls(**d)


BASELINE = SelectionConfig(name="baseline")
# tau = 0.3 is a PROVISIONAL default for the UI only. It was not tuned; freeze a dev-tuned value
# (scripts/tune_threshold.py) before reporting any final result.
PRODUCTION_PROVISIONAL = SelectionConfig(
    name="production", gate_tau=0.3, exact_dedup=True, semantic_dedup=True,
    containment_dedup=True, provisional=True,
)
# Frozen from LoCoMo-dev tuning (Gate D, 2026-11-30); must equal `selection` in configs/benchmark_frozen.yaml
# (checked by tests/test_selection.py). This is the selector that was evaluated; the UI default.
PRODUCTION = SelectionConfig(
    name="production", gate_tau=0.5, gate_mode="query", exact_dedup=True, semantic_dedup=True,
    semantic_threshold=0.92, containment_dedup=True, provisional=False,
)


# ====================================================================== trace
@dataclass
class SelectionTrace:
    """Per-call record of what the selector saw and did. Plain data (JSON-serializable via to_dict)."""

    question: str
    mode: str
    config: Dict[str, Any]
    budget_tokens: Optional[int]
    candidates: List[Dict[str, Any]] = field(default_factory=list)  # rank, chunk_id, source_id, score, cosine
    gate_passed: Optional[bool] = None        # None = gate disabled
    max_cosine: Optional[float] = None
    rejected: List[Dict[str, Any]] = field(default_factory=list)    # chunk_id, reason, kept_chunk_id
    selected_chunk_ids: List[str] = field(default_factory=list)     # rank order
    selected_source_ids: List[int] = field(default_factory=list)
    estimated_cost: int = 0                   # cost callback on the final list
    effective_budget: Optional[int] = None    # min(E, room left in the window) under strict cost
    cost_mode: str = "backend"                # "backend" (evidence_cost) or "question_aware"
    presentation_order: Optional[str] = None  # backend.evidence_order when known
    retrieval_s: float = 0.0                  # search + selection wall time inside the callback
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ====================================================================== text normalization
_WS = re.compile(r"\s+")
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)
_TOKEN = re.compile(r"[0-9]+(?:[.:/,-][0-9]+)*|[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)

NEGATIONS = frozenset(
    "no not never none nothing nobody nowhere neither nor cannot can't won't don't doesn't didn't "
    "isn't aren't wasn't weren't haven't hasn't hadn't shouldn't wouldn't couldn't without "
    "cancel cancelled canceled".split()
)
TIME_WORDS = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri "
    "sat sun january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec today tomorrow yesterday tonight morning "
    "afternoon evening night noon midnight am pm week weekend month year last next before after "
    "earlier later now ago".split()
)
STOPWORDS = frozenset(
    "a an the and or but of to in on at for with by from as is are was were be been being it its "
    "this that these those i you he she we they me him her us them my your his our their so do "
    "does did have has had just really very".split()
)


def normalize_text(text: str) -> str:
    """Conservative normalization for exact dedup: NFKC, casefold, collapse whitespace, strip edge
    punctuation. Inner punctuation (``3:30``, ``12.5``, ``2023-05-08``) and all digits are kept."""
    t = unicodedata.normalize("NFKC", text).casefold()
    t = _WS.sub(" ", t).strip()
    return _EDGE_PUNCT.sub("", t)


def tokens(text: str) -> List[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def _signature(text: str) -> Dict[str, frozenset]:
    raw = unicodedata.normalize("NFKC", text)
    toks = tokens(raw)
    return {
        "numbers": frozenset(t for t in toks if t[0].isdigit()),
        "time": frozenset(t for t in toks if t in TIME_WORDS),
        "negation": frozenset(t for t in toks if t in NEGATIONS or t.endswith("n't")),
        # Capitalized words not at a sentence start: a crude, conservative entity signature.
        "entities": frozenset(
            m.group(0).casefold()
            for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z]+", raw.strip())
        ),
    }


def _content(text: str) -> frozenset:
    return frozenset(t for t in tokens(text) if t not in STOPWORDS)


def _semantic_duplicate(a: EvidenceRecord, b: EvidenceRecord, cosine: float, threshold: float) -> bool:
    """True only if b is safely redundant with a. High cosine alone is never sufficient.

    Requires: same speaker; cosine >= threshold; identical number/date/time-word/negation/entity
    signatures (keeps Tuesday vs Thursday, 4719 vs 4720, "can" vs "can't", Alice vs Bob); and b's
    content words are a subset of a's (b adds nothing a does not already say). Otherwise keep both.
    """
    if a.speaker != b.speaker or cosine < threshold:
        return False
    if _signature(a.text) != _signature(b.text):
        return False
    cb = _content(b.text)
    return bool(cb) and cb <= _content(a.text)


def _contained(a: EvidenceRecord, b: EvidenceRecord) -> bool:
    """b's normalized text appears inside a's, on token boundaries, same speaker."""
    if a.speaker != b.speaker:
        return False
    nb, na = normalize_text(b.text), normalize_text(a.text)
    if not nb or len(nb) >= len(na):
        return False
    return re.search(r"(?<!\w)" + re.escape(nb) + r"(?!\w)", na) is not None


# ====================================================================== production selection
def cosine_scores(query_vector: Optional[np.ndarray], records: Sequence[EvidenceRecord],
                  vector_of: Callable[[str], np.ndarray]) -> List[Optional[float]]:
    """Real question-to-chunk cosine from normalized vectors. Missing vectors give None."""
    if query_vector is None:
        return [None] * len(records)
    q = np.asarray(query_vector, dtype=np.float32)
    out: List[Optional[float]] = []
    for r in records:
        try:
            v = np.asarray(vector_of(r.chunk_id), dtype=np.float32)
        except KeyError:
            out.append(None)
            continue
        out.append(float(np.clip(np.dot(q, v), -1.0, 1.0)))
    return out


def select_evidence(
    question: str,
    candidates: Sequence[EvidenceRecord],
    budget_tokens: Optional[int],
    evidence_cost: CostFn,
    config: SelectionConfig,
    *,
    query_vector: Optional[np.ndarray] = None,
    vector_of: Optional[Callable[[str], np.ndarray]] = None,
    mode: str = "hybrid",
) -> Tuple[List[EvidenceRecord], SelectionTrace]:
    """Gate -> dedup -> ``pack_greedy``. Returns (selected records in rank order, trace)."""
    validate_budget(budget_tokens)
    if len(candidates) > 0 and config.needs_vectors and (query_vector is None or vector_of is None):
        raise ValueError(f"config {config.name!r} needs a query vector and chunk vectors")
    cands = [replace(c) for c in candidates]
    trace = SelectionTrace(question=question, mode=mode, config=config.to_dict(), budget_tokens=budget_tokens)
    cos = cosine_scores(query_vector, cands, vector_of) if config.needs_vectors else [None] * len(cands)
    for rank, (c, s) in enumerate(zip(cands, cos), start=1):
        trace.candidates.append({"rank": rank, "chunk_id": c.chunk_id, "source_id": c.source_id,
                                 "score": c.score, "cosine": s})
    known = [s for s in cos if s is not None]
    trace.max_cosine = max(known) if known else None

    def reject(c: EvidenceRecord, reason: str, kept: Optional[str] = None) -> None:
        trace.rejected.append({"chunk_id": c.chunk_id, "source_id": c.source_id, "reason": reason,
                               "kept_chunk_id": kept})

    pool = list(zip(cands, cos))

    # ---- 1. relevance gate
    if config.gate_tau is not None:
        missing = [c for c, s in pool if s is None]
        if config.gate_mode == "query":
            if missing:
                raise KeyError(f"no stored vector for chunk(s) {[c.chunk_id for c in missing]}")
            trace.gate_passed = any(s > config.gate_tau for _, s in pool)
            if not trace.gate_passed:
                for c, _ in pool:
                    reject(c, "gate_query_below_tau")
                pool = []
        else:
            kept_pool = []
            for c, s in pool:
                if s is None:
                    reject(c, "missing_vector")
                elif s > config.gate_tau:
                    kept_pool.append((c, s))
                else:
                    reject(c, "gate_candidate_below_tau")
            trace.gate_passed = bool(kept_pool)
            pool = kept_pool

    # ---- 2. deduplication (higher-ranked record always wins; ties impossible: rank is total)
    if config.exact_dedup or config.semantic_dedup or config.containment_dedup:
        kept: List[Tuple[EvidenceRecord, Optional[float]]] = []
        exact_seen: Dict[Tuple[str, str], str] = {}
        for c, s in pool:
            reason, by = None, None
            key = (c.speaker, normalize_text(c.text))
            if config.exact_dedup and key in exact_seen:
                reason, by = "exact_duplicate", exact_seen[key]
            if reason is None and config.containment_dedup:
                for k, _ in kept:
                    if _contained(k, c):
                        reason, by = "contained_in_kept", k.chunk_id
                        break
            if reason is None and config.semantic_dedup:
                vc = np.asarray(vector_of(c.chunk_id), dtype=np.float32)
                for k, _ in kept:
                    pair = float(np.dot(vc, np.asarray(vector_of(k.chunk_id), dtype=np.float32)))
                    if _semantic_duplicate(k, c, pair, config.semantic_threshold):
                        reason, by = "semantic_duplicate", k.chunk_id
                        break
            if reason is not None:
                reject(c, reason, by)
                continue
            kept.append((c, s))
            exact_seen.setdefault(key, c.chunk_id)
        pool = kept

    # ---- 3. the shared baseline packer
    over: List[Tuple[str, str]] = []
    by_id = {_cid(c): c for c, _ in pool}
    selected = pack_greedy([c for c, _ in pool], budget_tokens, evidence_cost, rejected=over)
    for cid, reason in over:
        reject(by_id[cid], reason)
    trace.selected_chunk_ids = [r.chunk_id for r in selected]
    trace.selected_source_ids = [r.source_id for r in selected]
    trace.estimated_cost = evidence_cost(list(selected)) if selected else 0
    return selected, trace
