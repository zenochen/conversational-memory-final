"""Deterministic answer, abstention, recall, stratum and failure-attribution metrics. Torch-free.

Normalization (``normalize_answer``): NFKC, lowercase, punctuation -> space except inside numbers
(``3:30``, ``12.5``, ``1,000`` keep their inner separators), drop articles a/an/the, collapse
whitespace. Containment is on whole-token boundaries, so ``12`` never matches ``123`` and
``may`` never matches ``mayor``.

* Controlled accuracy: any alias, normalized, appears as a contiguous token sequence in the
  normalized prediction. Known weakness: "not Tuesday but Thursday" contains "tuesday"; hedges and
  contradictions can score as correct. Audit a sample manually rather than changing the rule.
* LoCoMo: token F1 (multiset overlap) with max over documented alternative aliases; exact match is
  secondary. Differences from upstream ``task_eval/evaluation.py``: no Porter stemming, articles
  a/an/the only (upstream also drops "and" and removes commas), ';' parts of category-3 answers are
  aliases (upstream keeps the first part). ``f1_multi_upstream_style`` reproduces upstream's
  category-1 sub-answer averaging (without stemming) as a secondary number.
* Abstention: a conservative phrase list. A blank answer is NOT an abstention. An abstention that
  still asserts the adversarial answer (token F1 >= 0.5 against it) is not counted as abstaining.
"""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

_PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—"}
_ARTICLES = {"a", "an", "the"}


def normalize_answer(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = t.replace("’", "'")
    out = []
    for i, ch in enumerate(t):
        if ch in _PUNCT:
            prev_d = i > 0 and t[i - 1].isdigit()
            next_d = i + 1 < len(t) and t[i + 1].isdigit()
            if ch in ".:,/-" and prev_d and next_d:
                out.append(ch)          # keep 3:30, 12.5, 2023-05-08, 1,000
            elif ch == "'":
                continue                # don't -> dont, Mel's -> mels
            else:
                out.append(" ")
        else:
            out.append(ch)
    toks = [w for w in "".join(out).split() if w not in _ARTICLES]
    return " ".join(toks)


def answer_tokens(text: str) -> List[str]:
    return normalize_answer(text).split()


def contains_answer(prediction: str, aliases: Iterable[str]) -> bool:
    """Controlled-set accuracy: some alias appears on token boundaries in the prediction."""
    pred = answer_tokens(prediction)
    for alias in aliases:
        a = answer_tokens(alias)
        if not a:
            continue
        n = len(a)
        if any(pred[i:i + n] == a for i in range(len(pred) - n + 1)):
            return True
    return False


def token_f1(prediction: str, gold: str) -> float:
    p, g = answer_tokens(prediction), answer_tokens(gold)
    if not p or not g:
        return float(p == g and bool(p))
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def max_f1(prediction: str, aliases: Sequence[str]) -> float:
    return max((token_f1(prediction, a) for a in aliases), default=0.0)


def exact_match(prediction: str, aliases: Sequence[str]) -> bool:
    p = normalize_answer(prediction)
    return any(p == normalize_answer(a) for a in aliases if normalize_answer(a))


def f1_multi_upstream_style(prediction: str, parts: Sequence[str]) -> float:
    """Upstream category-1 style: mean over gold comma-parts of max F1 over prediction comma-parts."""
    if not parts:
        return 0.0
    preds = [p.strip() for p in prediction.split(",")] or [prediction]
    return sum(max(token_f1(p, g) for p in preds) for g in parts) / len(parts)


ABSTAIN_PATTERNS = [
    r"\b(i|we) (do not|don't|dont) know\b", r"\b(i|we) (am|are)( not| n't)? (not )?sure\b",
    r"\b(i'm|i am) not sure\b", r"\bnot (been )?mentioned\b", r"\b(wasn't|was not|weren't|were not|isn't|is not|hasn't|has not|haven't|have not|didn't|did not) (been )?(mentioned|discussed|specified|stated|said|shared|provided|talked about)\b",
    r"\bno (information|mention|record|details?)\b", r"\bnot (enough|any) information\b",
    r"\b(cannot|can't|can not|unable to) (determine|tell|say|answer|find|recall|know)\b",
    r"\b(i|we) (do not|don't) have (any |that |enough )?(information|details|record)\b",
    r"\bthere is no (information|mention|record)\b", r"\bunknown\b", r"\bnot (in|from) (the|our) conversation\b",
]
_ABSTAIN = re.compile("|".join(ABSTAIN_PATTERNS), re.IGNORECASE)


def is_abstention(prediction: str, adversarial_answer: Optional[str] = None) -> bool:
    text = unicodedata.normalize("NFKC", prediction or "").replace("’", "'")
    if not text.strip() or not _ABSTAIN.search(text):
        return False
    if adversarial_answer and token_f1(prediction, adversarial_answer) >= 0.5:
        return False  # "I don't know, but probably <adversarial answer>" is a guess, not abstention
    return True


# ====================================================================== evidence
def recall(retrieved_sources: Iterable[int], gold_sources: Sequence[int]) -> Dict[str, Optional[float]]:
    """Unique gold source IDs recovered / total annotated. None when there is no annotation."""
    gold = set(gold_sources)
    if not gold:
        return {"recall": None, "any_hit": None, "all_hit": None}
    hit = gold & set(retrieved_sources)
    return {"recall": len(hit) / len(gold), "any_hit": bool(hit), "all_hit": hit == gold}


# ====================================================================== strata
def classify_stratum(answerable: bool, gold_msg_ids: Sequence[int], coverage: Dict[int, float],
                     metadata_ok: bool = True) -> Dict[str, object]:
    """Position of the gold evidence in the bounded (C=2048) pre-question cache.

    Precedence: unknown (missing/invalid metadata) > unanswerable (no gold by design) > old (all
    gold sources fully evicted) > recent (all fully resident) > partial (every gold source partly
    resident) > mixed (gold sources in different states).
    """
    states = {}
    for m in gold_msg_ids:
        frac = coverage.get(m, 0.0)
        states[m] = "absent" if frac <= 0 else ("present" if frac >= 1.0 else "partial")
    if not metadata_ok:
        stratum = "unknown"
    elif not answerable:
        stratum = "unanswerable"
    elif not gold_msg_ids:
        stratum = "unknown"
    else:
        s = set(states.values())
        stratum = {"absent": "old", "present": "recent", "partial": "partial"}[s.pop()] if len(s) == 1 else "mixed"
    return {"stratum": stratum, "source_states": {str(k): v for k, v in states.items()},
            "source_coverage": {str(m): round(coverage.get(m, 0.0), 4) for m in gold_msg_ids}}


# ====================================================================== failure attribution
def attribute_failure(*, correct: bool, stratum: str, gold_msg_ids: Sequence[int], archived_ids: Iterable[int],
                      candidate_ids: Iterable[int], selected_ids: Iterable[int],
                      retrieval_used: bool, span_level: bool = False) -> Optional[str]:
    """Hierarchy for wrong answerable old-fact cases (None otherwise / when correct).

    archive_missing -> retrieval_miss (no gold source among top-k candidates) -> selection_loss
    (a gold candidate was dropped by gate/dedup/packing and none survived) -> partial_evidence
    (some but not all gold sources inserted, multi-source) -> generation_failure_candidate (all gold
    sources inserted; source-level only, so the exact fact may not have been in the chunk).
    """
    if correct or stratum != "old" or not gold_msg_ids:
        return None
    if not retrieval_used:
        return "no_retrieval"
    gold = set(gold_msg_ids)
    if not gold <= set(archived_ids):
        return "archive_missing"
    cands, sel = gold & set(candidate_ids), gold & set(selected_ids)
    if not cands:
        return "retrieval_miss"
    if not sel:
        return "selection_loss"
    if sel != gold:
        return "partial_evidence"
    return "generation_failure" if span_level else "generation_failure_candidate"
