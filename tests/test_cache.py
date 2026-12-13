"""Correctness tests for StreamingKVCache on tiny random Llama models (CPU, no downloads).

Run:  python -m pytest tests -q      (or)      python tests/test_cache.py

The key trick (test_one_layer_*): in a ONE-layer model a token's key/value depend only
on the token itself, not on what came before it. So after eviction, the streaming
cache must give exactly the same logits as running the model from scratch on just
the tokens that are still in the cache, at positions 0..L-1. That checks eviction,
the in-cache positions, the rotary re-positioning, and the attention mask all at once.
"""
import os
import sys

import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from streaming_backend.attention import NAME as MATMUL_GQA  # noqa: E402  (also registers it)
from streaming_backend.cache import RopeRotator, StreamingKVCache  # noqa: E402

ATOL = 2e-4
# Also run the exactness checks on the Apple GPU when there is one (different kernels than CPU).
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def tiny_llama(layers=2, attn="sdpa", seed=0, device="cpu"):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=131072,
        rope_theta=500000.0,
        rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                      "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
        attn_implementation=attn,
    )
    model = LlamaForCausalLM(cfg).eval().to(device)
    return model


@torch.no_grad()
def feed(model, cache, ids, chunk):
    """Stream `ids` through the cache `chunk` tokens at a time; return logits for every token."""
    outs = []
    dev = model.device
    for i in range(0, len(ids), chunk):
        piece = ids[i:i + chunk]
        cache.evict_for_space(len(piece))
        cache.add_tags([0] * len(piece))
        position_ids, cache_position = cache.positions(len(piece), dev)
        out = model(input_ids=torch.tensor([piece], device=dev), past_key_values=cache, use_cache=True,
                    position_ids=position_ids, cache_position=cache_position)
        outs.append(out.logits[0].cpu())
    return torch.cat(outs)


@torch.no_grad()
def dense_logits(model, ids):
    return model(input_ids=torch.tensor([ids], device=model.device)).logits[0].cpu()


def rand_ids(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 500, (n,), generator=g).tolist()


def test_full_history_matches_dense():
    for attn in ("sdpa", "eager"):
        m = tiny_llama(attn=attn)
        ids = rand_ids(150)
        cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=None, n_protected=0)
        got = feed(m, cache, ids, chunk=17)
        assert torch.allclose(got, dense_logits(m, ids), atol=ATOL), attn


def test_streaming_without_eviction_matches_dense():
    m = tiny_llama()
    ids = rand_ids(150)
    cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=1000, n_protected=4)
    for chunk in (1, 13):
        cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=1000, n_protected=4)
        got = feed(m, cache, ids, chunk=chunk)
        assert torch.allclose(got, dense_logits(m, ids), atol=ATOL), chunk


def _one_layer_check(chunk, n_protected, attn, device="cpu", rebase_every=32768, preallocate=False):
    m = tiny_llama(layers=1, attn=attn, device=device)
    C = 64
    ids = rand_ids(301, seed=3)
    cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=C, n_protected=n_protected,
                             rebase_every=rebase_every, preallocate=preallocate)
    # stream everything except the last chunk, remembering which original tokens are kept
    head, last = ids[:-chunk], ids[-chunk:]
    feed(m, cache, head, chunk=chunk)
    # which tokens survive once room is made for the last chunk?
    L = cache.get_seq_length()
    overflow = max(0, L + len(last) - C)
    kept = head[:n_protected] + head[len(head) - (L - n_protected) + overflow:]
    got = feed(m, cache, last, chunk=chunk)               # logits for the last chunk
    want = dense_logits(m, kept + last)[-len(last):]      # fresh run at positions 0..L-1
    assert cache.get_seq_length() == C
    assert torch.allclose(got, want, atol=ATOL), (device, chunk, n_protected, (got - want).abs().max())


def test_one_layer_exact_after_eviction():
    for device in DEVICES:
        for attn in ("sdpa", "eager"):
            for chunk in (1, 7):
                for n_protected in (0, 4):
                    _one_layer_check(chunk, n_protected, attn, device)


def test_exact_across_position_rebases():
    """Rebasing positions (every 50 evicted tokens here) must not change any result."""
    for chunk in (1, 7):
        _one_layer_check(chunk, n_protected=4, attn="sdpa", rebase_every=50)


def test_layer0_keys_are_at_cache_positions():
    """In any model, layer-0 keys depend only on the token: compare to a fresh run on kept tokens."""
    m = tiny_llama(layers=3)
    C, P = 48, 4
    ids = rand_ids(200, seed=5)
    cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=C, n_protected=P)
    feed(m, cache, ids, chunk=1)
    kept = ids[:P] + ids[len(ids) - (C - P):]
    ref = DynamicCache()
    m(input_ids=torch.tensor([kept]), past_key_values=ref, use_cache=True)
    assert torch.allclose(cache.keys_at_slots(0), ref.key_cache[0], atol=1e-5)
    assert torch.allclose(cache.value_cache[0], ref.value_cache[0], atol=1e-5)
    assert cache.peak_len == C


def test_snapshot_restore_roundtrip():
    m = tiny_llama()
    cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=64, n_protected=4)
    feed(m, cache, rand_ids(100, seed=7), chunk=5)
    snap = cache.snapshot(to_cpu=True)
    more = rand_ids(30, seed=8)
    a = feed(m, cache, more, chunk=3)
    cache.restore(snap)
    b = feed(m, cache, more, chunk=3)
    assert torch.equal(a, b)
    cache.restore(snap)  # snapshot can be restored again
    assert cache.get_seq_length() == snap.keys[0].shape[-2]


def test_matmul_gqa_attention_matches_sdpa():
    """The copy-free GQA attention gives the same logits as transformers' sdpa path (same weights)."""
    ids = rand_ids(150)
    for device in DEVICES:
        want = dense_logits(tiny_llama(attn="sdpa", device=device), ids)
        m = tiny_llama(attn=MATMUL_GQA, device=device)
        assert torch.allclose(dense_logits(m, ids), want, atol=ATOL), device
        for prealloc in (False, True):
            cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=None, n_protected=0,
                                     preallocate=prealloc)
            for chunk in (1, 17):
                cache.restore(StreamingKVCache(cache.rope, capacity=None, n_protected=0).snapshot())  # empty
                got = feed(m, cache, ids, chunk=chunk)
                assert torch.allclose(got, want, atol=ATOL), (device, prealloc, chunk)


def test_preallocated_cache_after_eviction():
    """Eviction, sink re-rotation and rebases work the same with the preallocated cache."""
    for device in DEVICES:
        for attn in ("sdpa", MATMUL_GQA):
            for chunk in (1, 7):
                _one_layer_check(chunk, 4, attn, device, preallocate=True)
    _one_layer_check(1, 4, MATMUL_GQA, rebase_every=50, preallocate=True)


def test_preallocated_snapshot_restore_roundtrip():
    m = tiny_llama(attn=MATMUL_GQA)
    for capacity in (64, None):
        cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=capacity, n_protected=4,
                                 preallocate=True)
        feed(m, cache, rand_ids(100, seed=7), chunk=5)
        snap = cache.snapshot()
        more = rand_ids(30, seed=8)
        a = feed(m, cache, more, chunk=3)
        cache.restore(snap)
        b = feed(m, cache, more, chunk=3)
        assert torch.equal(a, b), capacity
        cache.restore(snap)
        assert cache.get_seq_length() == snap.keys[0].shape[-2]
        assert cache.nbytes() == sum(k.numel() * k.element_size() * 2 for k in snap.keys)  # spare room not counted


def test_tags_follow_eviction():
    m = tiny_llama()
    cache = StreamingKVCache(RopeRotator(m.model.rotary_emb), capacity=20, n_protected=2)
    with torch.no_grad():
        for tag in range(6):  # six "messages" of 5 tokens each
            ids = rand_ids(5, seed=tag)
            evicted = cache.evict_for_space(5)
            cache.add_tags([tag] * 5)
            L = cache.get_seq_length()
            pos = torch.arange(L, L + 5)
            m(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True,
              position_ids=pos[None], cache_position=pos)
    assert len(cache.tags) == cache.get_seq_length() == 20
    assert cache.tags[:2] == [0, 0]            # protected prefix kept
    assert cache.tags[-5:] == [5] * 5          # newest message kept
    assert cache.evicted_total == 30 - 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
