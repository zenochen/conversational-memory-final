"""Lexical ranking over a snapshot of conversation chunks."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace
from numbers import Rational, Real
from typing import Iterable, List, Optional, Set

from .records import EvidenceRecord


def lexical_terms(text: str) -> List[str]:
    """Return lowercased ASCII letters and digits, retaining repeated terms."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Compute BM25 corpus statistics over chunks visible at the source cutoff."""

    def __init__(
        self,
        records: Iterable[EvidenceRecord],
        *,
        before_msg_id: Optional[int] = None,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        if isinstance(k1, bool) or not isinstance(k1, Real) or k1 < 0:
            raise ValueError("k1 must be a finite nonnegative number")
        if isinstance(b, bool) or not isinstance(b, Real) or not 0 <= b <= 1:
            raise ValueError("b must be a finite number in [0, 1]")

        # Divide both parts of the BM25 term-frequency fraction by k1 + 1
        # so large finite k1 values cannot overflow in scoring.
        if isinstance(k1, Rational):
            numerator, denominator = int(k1.numerator), int(k1.denominator)
            self._frequency_weight = denominator / (numerator + denominator)
        else:
            k1 = float(k1)
            if not math.isfinite(k1):
                raise ValueError("k1 must be a finite nonnegative number")
            self._frequency_weight = 1 / (k1 + 1)
        self._length_weight = 1 - self._frequency_weight
        self._b = b
        self._documents = []
        self._document_frequency = Counter()
        chunk_ids = set()
        total_length = 0
        for record in records:
            if before_msg_id is not None and record.source_id >= before_msg_id:
                continue
            chunk_id = record.chunk_id
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("Each indexed record must have a nonempty chunk ID")
            if chunk_id in chunk_ids:
                raise ValueError(f"Duplicate chunk ID: {chunk_id!r}")
            chunk_ids.add(chunk_id)
            terms = lexical_terms(record.text)
            frequencies = Counter(terms)
            self._documents.append((replace(record), frequencies, len(terms)))
            self._document_frequency.update(frequencies.keys())
            total_length += len(terms)

        self.n_documents = len(self._documents)
        self.avg_length = total_length / self.n_documents if self.n_documents else 0.0

    def idf(self, term: str) -> float:
        """Return the positive BM25 IDF for an indexed lexical term."""
        frequency = self._document_frequency[term]
        if frequency == 0:
            return 0.0
        return math.log1p((self.n_documents - frequency + 0.5) / (frequency + 0.5))

    def search(
        self,
        question: str,
        k: int = 20,
        *,
        exclude_ids: Optional[Set[int]] = None,
    ) -> List[EvidenceRecord]:
        """Return positive-scoring chunks, skipping excluded candidate sources."""
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        if k == 0 or not self.avg_length:
            return []

        query_weights = [
            (term, self.idf(term))
            for term in sorted(set(lexical_terms(question)))
            if term in self._document_frequency
        ]
        if not query_weights:
            return []

        excluded = exclude_ids or set()
        ranked = []
        for record, frequencies, length in self._documents:
            if record.source_id in excluded:
                continue
            norm = 1 - self._b + self._b * length / self.avg_length
            score = 0.0
            for term, weight in query_weights:
                frequency = frequencies[term]
                if frequency:
                    denominator = frequency * self._frequency_weight + norm * self._length_weight
                    score += weight * (frequency / denominator)
            if score > 0:
                ranked.append((score, record))

        ranked.sort(key=lambda pair: (-pair[0], pair[1].source_id, pair[1].chunk_id))
        return [replace(record, score=score) for score, record in ranked[:k]]
