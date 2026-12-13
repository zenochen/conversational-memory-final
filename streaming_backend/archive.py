"""Original messages, token-based chunks, and optional semantic retrieval.

Pass a pretrained embedding encoder to index chunks and search by similarity.
Importing this module does not load tokenizer files or neural-network weights.
Original messages and chunks stay in memory; create a new archive per session.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Set

import numpy as np

from .bm25 import BM25Index
from .embeddings import encode_texts
from .fusion import _validate_limit, _validate_rrf_constant, reciprocal_rank_fusion
from .records import EvidenceRecord, Message

# Match backend.py without importing its torch/model dependencies.
DEFAULT_TOKENIZER_MODEL = "unsloth/Llama-3.2-3B-Instruct"


def _validate_chunk_sizes(max_tokens: int, overlap_tokens: int) -> None:
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if type(overlap_tokens) is not int or not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must be an integer in [0, max_tokens)")


def _require_fast_tokenizer(tokenizer) -> None:
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A Hugging Face fast tokenizer is required for offset_mapping")


def load_tokenizer(
    model_name: str = DEFAULT_TOKENIZER_MODEL,
    *,
    local_files_only: bool = False,
    revision: Optional[str] = None,
):
    """Load tokenizer files only, from a Hub repository or local directory.

    Use the same model/revision as the answering backend. The transformers
    import is delayed so importing this module alone needs no model libraries.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        local_files_only=local_files_only,
        revision=revision,
    )
    _require_fast_tokenizer(tokenizer)
    return tokenizer


def split_message(
    msg: Message,
    tokenizer,
    *,
    max_tokens: int = 50,
    overlap_tokens: int = 10,
) -> List[EvidenceRecord]:
    """Split only msg.text; keep its parent ID, role, timestamp and raw text.

    max_tokens limits windows in the original encoding. A raw slice may have
    a different token count when encoded alone; the evidence selector must measure
    the final formatted evidence. Empty/token-free text produces no chunks.
    """
    _validate_chunk_sizes(max_tokens, overlap_tokens)
    _require_fast_tokenizer(tokenizer)
    if not msg.text:
        return []

    encoded = tokenizer(
        msg.text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_tokens,
        stride=overlap_tokens,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )

    # Each offsets list describes one token window in the ORIGINAL string.
    spans = []
    for offsets in encoded["offset_mapping"]:
        if offsets:
            spans.append((offsets[0][0], offsets[-1][1]))
    if not spans:
        return []

    # Left-truncating tokenizers return overflow windows in reverse order.
    spans.sort()
    # Keep outer whitespace, including an entire short message unchanged.
    spans[0] = (0, spans[0][1])
    spans[-1] = (spans[-1][0], len(msg.text))
    # With zero overlap, some tokenizers omit spaces between token offsets.
    # Assign any such gap to the preceding chunk so no raw characters vanish.
    for index in range(len(spans) - 1):
        start, end = spans[index]
        spans[index] = (start, max(end, spans[index + 1][0]))

    chunks = []
    for char_start, char_end in spans:
        chunks.append(EvidenceRecord(
            source_id=msg.msg_id,
            speaker=msg.role,
            timestamp=msg.timestamp,
            text=msg.text[char_start:char_end],
            chunk_id=f"{msg.msg_id}:{len(chunks):04d}",
        ))
    return chunks


class MessageArchive:
    """Store complete messages and their chunks in memory, indexed by source ID.

    Pass an already loaded tokenizer (for example backend.tok), or omit it to
    load the default tokenizer. Register archive.add with on_message_added
    before feeding history. Clear/recreate the archive when the session resets.
    Supply encoder at creation time to enable vector indexing. Keep its weights
    and encoding configuration fixed for this archive's lifetime.
    """

    def __init__(
        self,
        tokenizer=None,
        *,
        max_tokens: int = 50,
        overlap_tokens: int = 10,
        encoder=None,
    ) -> None:
        _validate_chunk_sizes(max_tokens, overlap_tokens)
        self.tokenizer = load_tokenizer() if tokenizer is None else tokenizer
        _require_fast_tokenizer(self.tokenizer)
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.encoder = encoder
        self._messages: Dict[int, Message] = {}
        self._chunks: Dict[int, List[EvidenceRecord]] = {}
        self._embeddings: Dict[str, np.ndarray] = {}

    def add(self, msg: Message) -> None:
        """Save all message fields unchanged; reject an existing source ID."""
        if msg.msg_id in self._messages:
            raise ValueError(f"Message {msg.msg_id} is already archived")
        original = replace(msg)
        # Finish tokenization before mutating either table: failed adds are atomic.
        chunks = split_message(
            original,
            self.tokenizer,
            max_tokens=self.max_tokens,
            overlap_tokens=self.overlap_tokens,
        )
        # Keep this stage atomic too: encoding failures must not save half a message.
        embeddings = {}
        if self.encoder is not None and chunks:
            vectors = encode_texts(self.encoder, [chunk.text for chunk in chunks])
            embeddings = {chunk.chunk_id: vector.copy() for chunk, vector in zip(chunks, vectors)}
        self._messages[original.msg_id] = original
        self._chunks[original.msg_id] = chunks
        self._embeddings.update(embeddings)

    def get(self, msg_id: int) -> Message:
        """Return a copy of the original message; raise KeyError if absent."""
        return replace(self._messages[msg_id])

    def get_chunks(self, msg_id: Optional[int] = None) -> List[EvidenceRecord]:
        """Return copies of one source's chunks, or all chunks in insertion order."""
        if msg_id is not None:
            return [replace(chunk) for chunk in self._chunks[msg_id]]
        return [replace(chunk) for chunks in self._chunks.values() for chunk in chunks]

    def get_embedding(self, chunk_id: str) -> np.ndarray:
        """Return a copy of a chunk vector; raise KeyError if it was not encoded."""
        return self._embeddings[chunk_id].copy()

    def semantic_search(
        self,
        question: str,
        k: int = 20,
        *,
        before_msg_id: Optional[int] = None,
        exclude_ids: Optional[Set[int]] = None,
    ) -> List[EvidenceRecord]:
        """Rank eligible chunks by cosine similarity; return unselected candidates.

        Pass both filters from RetrievalRequest during backend/replay integration.
        This method does not deduplicate text, impose thresholds, or pack a budget.
        """
        if self.encoder is None:
            raise RuntimeError("Create the archive with encoder=load_embedding_model()")
        if type(k) is not int or k < 0:
            raise ValueError("k must be a non-negative integer")
        if k == 0 or not question.strip():
            return []
        excluded = exclude_ids or set()
        candidates = [
            chunk for chunk in self.get_chunks()
            if (before_msg_id is None or chunk.source_id < before_msg_id)
            and chunk.source_id not in excluded
        ]
        if not candidates:
            return []

        question_vector = encode_texts(self.encoder, [question])[0]
        matrix = np.stack([self._embeddings[chunk.chunk_id] for chunk in candidates])
        scores = np.clip(matrix @ question_vector, -1.0, 1.0)
        ranked = sorted(zip(scores, candidates), key=lambda pair: (
            -float(pair[0]), pair[1].source_id, pair[1].chunk_id,
        ))
        return [replace(chunk, score=float(score)) for score, chunk in ranked[:k]]

    def bm25_search(
        self,
        question: str,
        k: int = 20,
        *,
        before_msg_id: Optional[int] = None,
        exclude_ids: Optional[Set[int]] = None,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> List[EvidenceRecord]:
        """Rank observed chunks by BM25, excluding recent-window candidates."""
        chunks = (chunk for chunks in self._chunks.values() for chunk in chunks)
        index = BM25Index(chunks, before_msg_id=before_msg_id, k1=k1, b=b)
        return index.search(question, k=k, exclude_ids=exclude_ids)

    def search(
        self,
        question: str,
        k: int = 20,
        *,
        mode: str = "hybrid",
        before_msg_id: Optional[int] = None,
        exclude_ids: Optional[Set[int]] = None,
        per_ranker_k: int = 20,
        rrf_constant: float = 60,
    ) -> List[EvidenceRecord]:
        """Return lexical, semantic, or fused candidates eligible for this request."""
        if not isinstance(mode, str) or mode not in ("bm25", "embedding", "hybrid"):
            raise ValueError("mode must be 'bm25', 'embedding', or 'hybrid'")
        _validate_limit("k", k)
        _validate_limit("per_ranker_k", per_ranker_k)
        _validate_rrf_constant(rrf_constant)

        filters = {"before_msg_id": before_msg_id, "exclude_ids": exclude_ids}
        if mode == "bm25":
            return self.bm25_search(question, k, **filters)
        if mode == "embedding":
            return self.semantic_search(question, k, **filters)

        # Run semantic search first so an unconfigured encoder fails immediately.
        route_k = per_ranker_k if k else 0
        semantic = self.semantic_search(question, route_k, **filters)
        if k == 0:
            return []
        lexical = self.bm25_search(question, route_k, **filters)
        return reciprocal_rank_fusion((lexical, semantic), rrf_constant=rrf_constant, k=k)

    def clear(self) -> None:
        """Discard session data while retaining the tokenizer and chunk settings."""
        self._messages.clear()
        self._chunks.clear()
        self._embeddings.clear()
