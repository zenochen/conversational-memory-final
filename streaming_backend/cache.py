"""StreamingLLM KV cache for Hugging Face Transformers (tested with transformers 4.52.x).

Port of the two core pieces of https://github.com/mit-han-lab/streaming-llm to the modern
Transformers `Cache` API, so it runs Llama-3.2 on new hardware (Apple GPUs, new NVIDIA GPUs):

  * streaming_llm/kv_cache.py  (StartRecentKVCache.evict_for_space)
        -> `StreamingKVCache.evict_for_space`: keep the first `n_protected` tokens (the
           attention sinks, or the whole pinned system prompt) plus the most recent tokens,
           and drop the oldest tokens in between.

  * streaming_llm/pos_shift/modify_llama.py  ("positions within the cache")
        -> after eviction, the model must see the cache as if its tokens sat at positions
           0..L-1 (so nothing is ever further away than C). The repo does this by storing
           un-rotated keys and re-applying the rotary embedding (RoPE) to the whole cache
           at every step.

How we get the same attention more cheaply:
  RoPE attention scores depend only on the DISTANCE between query and key positions.
  The recent window is one contiguous block, so the distances between a new token and the
  window tokens are the same whether we count slots in the cache or positions in the
  stream. So we leave window keys exactly as the model rotated them (at their stream
  positions), give each new token its stream position, and re-rotate only the few
  protected/sink keys by the number of evicted tokens, so that they sit immediately
  before the window, exactly where the repo's re-indexing puts them. Same scores as the
  repo's method, but only P keys (4 sinks, or ~86 system-prompt tokens) are rotated per step
  instead of the whole cache. Window keys are never modified, so no rounding error
  accumulates (this is also why we don't use transformers' SinkCache, which re-rotates
  every kept key on every step in bf16; it was removed in transformers 4.53 anyway).

  Stream positions are kept small by `rebase_every`: once that many tokens have been evicted,
  the window keys are rotated back once, so RoPE positions stay well inside the model's
  trained range no matter how long the conversation runs.

Bookkeeping added for our project:
  * `tags`: one integer per cached token saying which message it came from, so the backend
    knows which messages left the window (for the archive) and how many history tokens
    evidence displaced.
  * `snapshot()` / `restore()`: copy the whole cache so evidence can be inserted for one
    answer and then undone.

Usage for one forward pass of n new tokens:
    evicted_tags = cache.evict_for_space(n)          # make room first, like the repo
    cache.add_tags([tag] * n)                        # remember where these tokens came from
    position_ids, cache_position = cache.positions(n, device)
    model(input_ids, past_key_values=cache, position_ids=position_ids, cache_position=cache_position)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import Cache


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Same convention as transformers' Llama `rotate_half`: (x1, x2) -> (-x2, x1)."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RopeRotator:
    """Rotates keys by a whole number of positions, using the model's own RoPE frequencies.

    Taking `inv_freq` from the model's rotary module means Llama-3's frequency scaling
    ("rope_type": "llama3") is handled exactly as the model does it.
    """

    def __init__(self, rotary_emb: torch.nn.Module):
        self.inv_freq = rotary_emb.inv_freq.float()  # [head_dim / 2]
        self._memo: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _cos_sin(self, delta: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (delta, str(device))
        if key not in self._memo:  # computed once per step, shared by all layers (no GPU sync)
            if len(self._memo) > 8:
                self._memo.clear()
            freqs = self.inv_freq.to(device) * float(delta)
            emb = torch.cat((freqs, freqs))
            self._memo[key] = (emb.cos(), emb.sin())
        return self._memo[key]

    def rotate(self, k: torch.Tensor, delta: int) -> torch.Tensor:
        """Keys rotated by `delta` positions (negative = backwards), computed in float32."""
        if delta == 0 or k.shape[-2] == 0:
            return k
        cos, sin = self._cos_sin(delta, k.device)
        kf = k.float()
        return (kf * cos + _rotate_half(kf) * sin).to(k.dtype)


@dataclass
class CacheSnapshot:
    keys: List[torch.Tensor]
    values: List[torch.Tensor]
    tags: List[int]
    n_protected: int
    pos_offset: int
    seen_tokens: int
    evicted_total: int
    peak_len: int


class StreamingKVCache(Cache):
    """Attention-sink + rolling-window KV cache with in-cache (shifted) positions.

    Args:
        rope: `RopeRotator(model.model.rotary_emb)`.
        capacity: C, the maximum number of cached tokens. None = never evict
            (the "full uncompressed history" reference condition).
        n_protected: number of leading tokens that are never evicted
            (k attention sinks, or the whole system prompt when it is pinned).
        rebase_every: re-anchor positions after this many evicted tokens (see module docstring).
        preallocate: keep spare room at the end of each layer's cache and write new tokens into
            it, instead of torch.cat-ing the whole cache (a full copy) for every new token.
            Off by default (the original behavior). See scripts/profile_memory.py --configs.
    """

    is_compileable = False

    def __init__(self, rope: RopeRotator, capacity: Optional[int] = 2048, n_protected: int = 4,
                 rebase_every: int = 32768, preallocate: bool = False):
        super().__init__()
        if capacity is not None and n_protected >= capacity:
            raise ValueError(f"n_protected ({n_protected}) must be smaller than capacity ({capacity})")
        self.rope = rope
        self.capacity = capacity
        self.n_protected = n_protected
        self.rebase_every = rebase_every
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self.tags: List[int] = []   # one entry per cached token (see backend.py for the meaning)
        self.pos_offset = 0         # window slot + pos_offset = RoPE position of a window key
        self._seen_tokens = 0       # tokens ever fed through this cache
        self.evicted_total = 0
        self.peak_len = 0
        self.preallocate = preallocate
        self._kbuf: Dict[int, torch.Tensor] = {}  # layer -> buffer that key_cache[layer] is the start of
        self._vbuf: Dict[int, torch.Tensor] = {}

    # ------------------------------------------------------------------ HF Cache API
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        if layer_idx is None:
            layer_idx = 0
        if len(self.key_cache) <= layer_idx or self.key_cache[layer_idx].numel() == 0:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_max_cache_shape(self) -> Optional[int]:
        # None = no fixed pre-allocated size, so HF builds the causal mask from cache_position.
        return None

    def __len__(self) -> int:
        return len(self.key_cache)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Called by every attention layer with the new tokens' keys (already rotated) and values.

        Returns the keys/values the layer should attend over.
        """
        if key_states.shape[0] != 1:
            raise ValueError("StreamingKVCache supports batch size 1 only")
        n_new = key_states.shape[-2]
        if layer_idx == 0:
            self._seen_tokens += n_new
        if self.capacity is not None and self.get_seq_length(layer_idx) + n_new > self.capacity:
            raise RuntimeError(f"cache overflow; call evict_for_space({n_new}) before the forward pass")

        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        elif self.preallocate:
            self.key_cache[layer_idx] = self._write_in_place(self._kbuf, layer_idx, self.key_cache[layer_idx],
                                                             key_states)
            self.value_cache[layer_idx] = self._write_in_place(self._vbuf, layer_idx,
                                                               self.value_cache[layer_idx], value_states)
        else:
            self._kbuf.pop(layer_idx, None)  # (in case preallocate was switched off)
            self._vbuf.pop(layer_idx, None)
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        if layer_idx == 0:
            self.peak_len = max(self.peak_len, self.key_cache[0].shape[-2])
        return self.attention_keys(layer_idx), self.value_cache[layer_idx]

    # ------------------------------------------------------------------ preallocated storage
    def _new_buffer(self, cur: torch.Tensor, need: int) -> torch.Tensor:
        """A buffer with room for `need` tokens plus ~1/8 spare, starting with a copy of `cur`."""
        room = need + max(256, need // 8)
        if self.capacity is not None:
            room = min(room, self.capacity)
        buf = cur.new_empty(cur.shape[:-2] + (room, cur.shape[-1]))
        buf[:, :, :cur.shape[-2]].copy_(cur)
        return buf

    def _write_in_place(self, bufs: Dict[int, torch.Tensor], i: int, cur: torch.Tensor,
                        new: torch.Tensor) -> torch.Tensor:
        """Append `new` after `cur` inside layer i's buffer; return the view of the filled part.

        A new buffer (one copy) is made only when `cur` is not the start of the buffer (after
        eviction, a rebase or the first token) or the spare room has run out.
        """
        L, n = cur.shape[-2], new.shape[-2]
        buf = bufs.get(i)
        if (buf is None or cur.data_ptr() != buf.data_ptr() or cur.stride() != buf.stride()
                or L + n > buf.shape[-2]):
            bufs.pop(i, None)  # free the old buffer before making the new one
            buf = bufs[i] = self._new_buffer(cur, L + n)
        buf[:, :, L:L + n].copy_(new)
        return buf[:, :, :L + n]

    # ------------------------------------------------------------------ StreamingLLM logic
    def positions(self, n: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """(position_ids, cache_position) for the next n tokens.

        cache_position = their slots in the cache (HF uses it for the causal mask);
        position_ids   = slot + pos_offset (HF uses it for RoPE).
        """
        L = self.get_seq_length()
        cache_position = torch.arange(L, L + n, device=device)
        return (cache_position + self.pos_offset).unsqueeze(0), cache_position

    def attention_keys(self, layer_idx: int) -> torch.Tensor:
        """Keys as attention sees them: protected keys shifted forward by pos_offset so they sit
        right before the window (the repo's re-indexing), window keys untouched."""
        keys = self.key_cache[layer_idx]
        P = self.n_protected
        if self.pos_offset == 0 or P == 0:
            return keys
        return torch.cat([self.rope.rotate(keys[:, :, :P], self.pos_offset), keys[:, :, P:]], dim=-2)

    def keys_at_slots(self, layer_idx: int) -> torch.Tensor:
        """Keys rotated to positions 0..L-1, i.e. the repo's pos_shift view (for tests/inspection)."""
        return self.rope.rotate(self.attention_keys(layer_idx), -self.pos_offset)

    def evict_for_space(self, num_coming: int) -> List[int]:
        """Drop the oldest unprotected tokens so that `num_coming` new tokens fit.

        Same rule as StartRecentKVCache.evict_for_space in the authors' repo.
        Returns the tags of the evicted tokens (oldest first).
        """
        if self.capacity is None:
            return []
        L = self.get_seq_length()
        overflow = L + num_coming - self.capacity
        if overflow <= 0:
            return []
        if overflow > L - self.n_protected:
            raise ValueError(
                f"cannot fit {num_coming} new tokens: capacity {self.capacity}, protected {self.n_protected}. "
                "Feed the input in smaller chunks."
            )
        P = self.n_protected
        for i in range(len(self.key_cache)):
            k, v = self.key_cache[i], self.value_cache[i]
            self.key_cache[i] = torch.cat([k[:, :, :P], k[:, :, P + overflow:]], dim=-2)
            self.value_cache[i] = torch.cat([v[:, :, :P], v[:, :, P + overflow:]], dim=-2)
        evicted = self.tags[P:P + overflow]
        del self.tags[P:P + overflow]
        self.evicted_total += overflow
        self.pos_offset += overflow  # window slots moved down by `overflow`; their RoPE positions did not
        if self.pos_offset >= self.rebase_every:
            self._rebase()
        return evicted

    def _rebase(self) -> None:
        """Rotate window keys back by pos_offset once, so positions restart from the slots."""
        P = self.n_protected
        for i in range(len(self.key_cache)):
            k = self.key_cache[i]
            self.key_cache[i] = torch.cat([k[:, :, :P], self.rope.rotate(k[:, :, P:], -self.pos_offset)], dim=-2)
        self.pos_offset = 0

    def add_tags(self, tags: List[int]) -> None:
        self.tags.extend(tags)

    def set_protected(self, n_protected: int) -> None:
        if self.capacity is not None and n_protected >= self.capacity:
            raise ValueError(f"protected prefix ({n_protected}) does not fit in capacity {self.capacity}")
        if self.evicted_total > 0:
            raise RuntimeError("set the protected prefix before any token has been evicted")
        self.n_protected = n_protected

    # ------------------------------------------------------------------ snapshot / restore
    def snapshot(self, to_cpu: bool = False) -> CacheSnapshot:
        dev = (lambda t: t.to("cpu", copy=True)) if to_cpu else (lambda t: t.clone())
        return CacheSnapshot(
            keys=[dev(k) for k in self.key_cache],
            values=[dev(v) for v in self.value_cache],
            tags=list(self.tags),
            n_protected=self.n_protected,
            pos_offset=self.pos_offset,
            seen_tokens=self._seen_tokens,
            evicted_total=self.evicted_total,
            peak_len=self.peak_len,
        )

    def restore(self, snap: CacheSnapshot, device: Optional[torch.device] = None) -> None:
        """Put the cache back exactly as it was. The snapshot itself is not modified,
        so it can be restored many times (one per benchmark condition)."""
        if device is None:
            device = self.key_cache[0].device if self.key_cache else (snap.keys[0].device if snap.keys else "cpu")
        self._kbuf, self._vbuf = {}, {}
        if self.preallocate:  # copy straight into buffers with spare room, so the next token needs no copy
            self.key_cache, self.value_cache = [], []  # free the current cache first
            for i, (k, v) in enumerate(zip(snap.keys, snap.values)):
                for src, bufs, out in ((k, self._kbuf, self.key_cache), (v, self._vbuf, self.value_cache)):
                    bufs[i] = self._new_buffer(src.to(device), src.shape[-2])
                    out.append(bufs[i][:, :, :src.shape[-2]])
        else:
            self.key_cache = [k.to(device, copy=True) for k in snap.keys]
            self.value_cache = [v.to(device, copy=True) for v in snap.values]
        self.tags = list(snap.tags)
        self.n_protected = snap.n_protected
        self.pos_offset = snap.pos_offset
        self._seen_tokens = snap.seen_tokens
        self.evicted_total = snap.evicted_total
        self.peak_len = snap.peak_len

    # ------------------------------------------------------------------ stats
    def nbytes(self) -> int:
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size()
                   for k, v in zip(self.key_cache, self.value_cache))
