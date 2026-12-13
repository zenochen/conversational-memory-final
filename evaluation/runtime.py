"""Load the answering backend, the full-history factory and the encoder from a config."""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, Tuple


def load_runtime(cfg: Dict[str, Any], tiny: bool = False) -> Tuple[Any, Any, Callable[[], Any], str]:
    """(bounded backend, encoder, full-history backend factory sharing the weights, model_id)."""
    from streaming_backend.backend import DEFAULT_SYSTEM_PROMPT, StreamingChatBackend

    b = cfg["backend"]
    if tiny:
        from .tiny import HashingEncoder, tiny_backend
        bk = dict(max_new_tokens=b["max_new_tokens"], keep_replay=0)
        backend = tiny_backend(capacity=b["capacity"], **bk)
        encoder = HashingEncoder()
        model_id = "tiny-random-llama (evaluation.tiny)"
    else:
        import transformers
        from streaming_backend.embeddings import load_embedding_model
        from .config import assert_external_storage

        assert_external_storage()
        if transformers.__version__ != cfg["model"]["transformers_version"]:
            raise RuntimeError(f"transformers {transformers.__version__} != pinned {cfg['model']['transformers_version']}")
        bk = dict(max_new_tokens=b["max_new_tokens"], prefill_chunk=b["prefill_chunk"],
                  pin_system_prompt=b["pin_system_prompt"], chat_template_kwargs=b["chat_template_kwargs"],
                  system_prompt=b["system_prompt"] or DEFAULT_SYSTEM_PROMPT, keep_replay=0)
        import torch
        dt = os.environ.get("RCM_DTYPE") or cfg["model"].get("dtype") or "auto"
        dtypes = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16,
                  "fp16": torch.float16, "float32": torch.float32, "fp32": torch.float32}
        if dt != "auto" and dt not in dtypes:
            raise ValueError(f"model.dtype {dt!r} not in auto|{'|'.join(dtypes)}")
        backend = StreamingChatBackend.from_pretrained(cfg["model"]["name"], device=cfg["model"]["device"],
                                                       dtype=None if dt == "auto" else dtypes[dt],
                                                       capacity=b["capacity"], **bk)
        encoder = load_embedding_model(cfg["retrieval"]["encoder"], device=cfg["retrieval"]["encoder_device"])
        model_id = f"{cfg['model']['name']}@{getattr(backend.model.config, '_commit_hash', None)}"

    def full_factory():
        return StreamingChatBackend(backend.model, backend.tok, capacity=None, **bk)

    return backend, encoder, full_factory, model_id
