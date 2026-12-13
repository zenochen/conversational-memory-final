"""Fuse ranked retrieval routes by reciprocal position."""
from __future__ import annotations

from dataclasses import replace
from math import fsum, isfinite
from numbers import Integral, Rational, Real
from typing import Iterable, List, Optional

from .records import EvidenceRecord


def _validate_rrf_constant(rrf_constant: float) -> None:
    if (
        isinstance(rrf_constant, bool)
        or not isinstance(rrf_constant, Real)
        or rrf_constant < 0
        or (not isinstance(rrf_constant, Rational) and not isfinite(rrf_constant))
    ):
        raise ValueError("rrf_constant must be a finite nonnegative number")


def _validate_limit(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def reciprocal_rank_fusion(
    rankings: Iterable[Iterable[EvidenceRecord]],
    *,
    rrf_constant: float = 60,
    k: Optional[int] = None,
) -> List[EvidenceRecord]:
    """Sum reciprocal ranks by chunk ID and return copies with fused scores."""
    _validate_rrf_constant(rrf_constant)
    if isinstance(rrf_constant, Integral):
        rrf_constant = int(rrf_constant)
    if k is not None:
        _validate_limit("k", k)

    records = {}
    contributions = {}
    for route in rankings:
        seen = set()
        for rank, record in enumerate(route, 1):
            chunk_id = record.chunk_id
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("Each ranked record must have a nonempty chunk ID")
            if chunk_id in seen:
                raise ValueError(f"Duplicate chunk ID in one route: {chunk_id!r}")
            seen.add(chunk_id)

            canonical = records.setdefault(chunk_id, record)
            if (canonical.source_id, canonical.speaker, canonical.timestamp, canonical.text) != (
                record.source_id, record.speaker, record.timestamp, record.text,
            ):
                raise ValueError(f"Conflicting metadata for chunk ID: {chunk_id!r}")
            contributions.setdefault(chunk_id, []).append(1 / (rrf_constant + rank))

    scored = [(fsum(contributions[chunk_id]), record) for chunk_id, record in records.items()]
    scored.sort(key=lambda pair: (-pair[0], pair[1].source_id, pair[1].chunk_id))
    return [replace(record, score=score) for score, record in scored[:k]]
