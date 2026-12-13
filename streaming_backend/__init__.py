"""StreamingLLM chat backend, message archive, retrieval and evidence selection.

Torch-free imports (safe on any laptop):
    from streaming_backend.records import EvidenceRecord, Message, RetrievalRequest
    from streaming_backend.adapter import ChatAdapter, MockAdapter

Needs torch + transformers:
    from streaming_backend.backend import StreamingChatBackend
    from streaming_backend.cache import StreamingKVCache, RopeRotator
"""
from .records import AnswerResult, AnswerStats, EvidenceRecord, Message, RetrievalRequest  # noqa: F401
