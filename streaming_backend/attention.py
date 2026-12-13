"""Grouped-query attention without copying the KV cache ("matmul_gqa"), for Apple GPUs.

Why this exists (measured 2026-12-09 on an M4 Pro, torch 2.8, transformers 4.52.4):
Llama-3.2-3B has 24 query heads but only 8 key/value heads; each KV head is shared by 3
query heads (grouped-query attention, GQA). Transformers' "sdpa" path first copies every
layer's cached keys and values from 8 heads to 24 (`repeat_kv`) and only then calls
torch's scaled_dot_product_attention. That copy runs on the whole cache, in every layer,
for every generated token, and on the Apple GPU it is slow: at 8k cached tokens it takes
100 of the 112 ms that attention costs per token. So decoding slows down ~14.7 ms per 1k
cached tokens, far more than reading the cache should cost.

This version never copies the cache: it puts the 3 query heads that share a KV head next
to each other (as if they were 3 query positions) and does attention as two matrix
multiplies against the 8 KV heads directly. Same math as eager attention (bf16 matmuls,
softmax in float32).

Use:
    from streaming_backend.attention import use_attention
    use_attention(model, "matmul_gqa")   # or "sdpa" to switch back; works on a loaded model
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from transformers.modeling_utils import AttentionInterface

NAME = "matmul_gqa"


def matmul_gqa_attention(
    module: torch.nn.Module,
    query: torch.Tensor,             # [batch, q_heads, q_len, head_dim]
    key: torch.Tensor,               # [batch, kv_heads, kv_len, head_dim]  (the cache, not copied)
    value: torch.Tensor,             # [batch, kv_heads, kv_len, head_dim]
    attention_mask: Optional[torch.Tensor],  # [batch, 1, q_len, >= kv_len], 0 or a large negative number
    scaling: Optional[float] = None,
    dropout: float = 0.0,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    b, hq, q_len, d = query.shape
    hkv, kv_len = key.shape[1], key.shape[2]
    g = hq // hkv                    # query heads per KV head (3 for Llama-3.2-3B)
    if scaling is None:
        scaling = d ** -0.5

    # Query head h uses KV head h // g, so heads (0,1,2) -> KV 0, (3,4,5) -> KV 1, ...
    # [b, hq, q, d] -> [b, hkv, g * q, d]: rows are (head in group, position).
    q = query.reshape(b, hkv, g * q_len, d)
    scores = torch.matmul(q, key.transpose(-1, -2)).float() * scaling       # [b, hkv, g*q, kv_len]
    if attention_mask is not None:
        mask = attention_mask[:, :, :, :kv_len].float().unsqueeze(2)         # [b, 1, 1, q, kv_len]
        scores = (scores.view(b, hkv, g, q_len, kv_len) + mask).view(b, hkv, g * q_len, kv_len)
    probs = torch.softmax(scores, dim=-1).to(value.dtype)
    if dropout > 0.0 and module.training:
        probs = torch.nn.functional.dropout(probs, p=dropout)
    out = torch.matmul(probs, value)                                         # [b, hkv, g*q, d]
    out = out.view(b, hq, q_len, d).transpose(1, 2).contiguous()             # [b, q, hq, d], like sdpa
    return out, None


AttentionInterface.register(NAME, matmul_gqa_attention)


def use_attention(model, name: str) -> None:
    """Switch a loaded Hugging Face model's attention implementation ("sdpa", "eager", "matmul_gqa").

    All layers read the shared config on every forward pass, so this takes effect immediately.
    """
    model.config._attn_implementation = name
