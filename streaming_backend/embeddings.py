"""Pretrained sentence embeddings for archived text and questions."""
from __future__ import annotations

from typing import List, Optional

import numpy as np


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    *,
    device: str = "cpu",
    local_files_only: bool = False,
    revision: Optional[str] = None,
):
    """Load pretrained encoder weights plus its own tokenizer and pooling.

    The default is an English, 384-dimensional Sentence Transformers model.
    It uses the same encoding path for queries and chunks. Models that require
    different query/document prompts need a separate adapter.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        model_name,
        device=device,
        local_files_only=local_files_only,
        revision=revision,
        trust_remote_code=False,
    )


def encode_texts(model, texts: List[str]) -> np.ndarray:
    """Return unit-length float32 vectors, one row per input text.

    Check the ENCODER's tokenizer limit first, so a chunk or question cannot
    silently lose its tail. Llama's chunk tokenizer can have a different count.
    """
    if not isinstance(texts, (list, tuple)):
        raise TypeError("Pass a list of texts, or [text] for a single text")
    dimension = model.get_sentence_embedding_dimension()
    if not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("The encoder must report a positive embedding dimension")
    if not texts:
        return np.empty((0, dimension), dtype=np.float32)
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("Every text must be a string")
    if getattr(model, "default_prompt_name", None):
        raise ValueError("This baseline requires an encoder without an automatic text prompt")

    encoded = model.tokenizer(
        texts, add_special_tokens=True, truncation=False, padding=False,
    )
    limit = model.max_seq_length
    for index, ids in enumerate(encoded["input_ids"]):
        if len(ids) > limit:
            raise ValueError(
                f"Text {index} has {len(ids)} encoder tokens; limit is {limit}. "
                "Use smaller archive chunks or a shorter question."
            )

    vectors = np.asarray(model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ), dtype=np.float32)
    if vectors.shape != (len(texts), dimension) or not np.isfinite(vectors).all():
        raise ValueError("The encoder returned invalid embedding dimensions or values")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("Zero-length embeddings cannot be used for cosine similarity")
    return vectors / lengths
