# Streaming backend

The chat backend by Zeno Chen: a fixed-size cache for Llama-3.2-3B-Instruct, temporary evidence
insertion, and the measurements of what the fixed cache buys.

| File (in `streaming_backend/`) | What it does |
|---|---|
| `cache.py` | The StreamingLLM cache: eviction, positions, save and restore |
| `backend.py` | Adds messages, inserts evidence, answers, replays, and measures each answer |
| `attention.py` | Optional faster attention for Apple GPUs |
| `chat_format.py`, `records.py` | Chat template tokens; shared data types |
| `adapter.py` | What the browser interface calls (`MockAdapter` works without a GPU) |
| `toy_retriever.py` | Keyword-overlap retriever used by the terminal demos |

## How it works

**The cache** holds at most C = 2,048 tokens: the system prompt (86 tokens, never evicted) plus the most
recent conversation. The first tokens of the prompt are the attention sinks. Before each forward pass,
the oldest unprotected tokens are evicted to make room.

**Positions.** After eviction, the model must see the cached tokens as positions 0 to L-1. Rotary attention
depends only on distances, so the recent window is left exactly as stored, and only the protected tokens
are rotated to sit right before it. This gives the same attention scores as the StreamingLLM authors'
method, which rotates every key at every step.

**One answer:**

1. Save the cache.
2. Append the selected evidence and the question. This evicts the same number of recent tokens once the cache is full.
3. Generate the answer.
4. Restore the saved cache, then append only the question and answer. The evidence does not stay.

Replay repeats steps 1 to 3 from the saved state, for example with retrieval off.

```python
from streaming_backend.backend import StreamingChatBackend

backend = StreamingChatBackend.from_pretrained(capacity=2048)     # capacity=None keeps the full history
backend.add_message("user", "My storage unit is number 334.")
result = backend.answer("What is my storage unit number?")
result.answer, result.stats.ttft_ms, result.stats.displaced_tokens
```

## Results

All on an Apple M4 Pro (24 GB), Llama-3.2-3B-Instruct in bfloat16.

### The sinks are needed (`results/step1_sinks/`)

Perplexity on 20,000 tokens of one PG-19 book, fed one token at a time through a 2,048-token cache:

| | Before eviction starts | After |
|---|---|---|
| No sink tokens | 9.84 | **180.87** |
| 4 sink tokens | 9.84 | **10.57** |
| Full cache | 9.85 | 10.33 |

![sink validation](../results/step1_sinks/sink_validation.png)

### Cost against conversation length (`results/profile/`)

Medians of 3 runs after a warm-up, 32-token answers, retrieval off:

| Conversation (tokens) | 1,111 | 2,135 | 4,184 | 8,284 | 16,488 | 32,880 |
|---|---|---|---|---|---|---|
| KV cache, streaming (MB) | 124 | 224 | 224 | 224 | 224 | 224 |
| KV cache, full history (MB) | 124 | 236 | 460 | 909 | 1,806 | 3,599 |
| Time to first token, streaming (ms) | 74 | 92 | 92 | 92 | 92 | 92 |
| Time to first token, full history (ms) | 74 | 91 | 123 | 187 | 321 | 582 |
| Speed, streaming (tokens/s) | 20.67 | 15.56 | 15.53 | 15.52 | 15.52 | **15.54** |
| Speed, full history (tokens/s) | 20.85 | 15.57 | 10.79 | 6.62 | 3.61 | **1.95** |

Inserting evidence adds about 1.1 ms of time to first token per evidence token.
The peak GPU memory in `profile.csv` and `profile.png` also counts the model weights and the saved copy of the cache.

### Most of that slowdown is the attention code (`results/profile/grouped_attention/`)

The model has 24 query heads but only 8 key-value heads. The default Transformers attention (`sdpa`) copies
the cached keys and values from 8 heads to 24, in every layer, for every token. `attention.py` uses two matrix
multiplies against the 8 heads directly (`matmul`). `preallocate` also writes new tokens into spare room
instead of copying the cache to grow it (`matmul+prealloc`). Both are off by default, and no other result uses them.

Speed in tokens/s:

| Conversation (tokens) | 1,111 | 2,135 | 4,184 | 8,284 | 16,488 | 32,880 |
|---|---|---|---|---|---|---|
| Streaming, `sdpa` | 20.82 | 15.47 | 15.52 | 15.34 | 15.11 | 14.95 |
| Streaming, `matmul` | 26.47 | 25.73 | 25.89 | 25.66 | 25.17 | 25.66 |
| Streaming, `matmul+prealloc` | 27.34 | 23.18 | 23.10 | 23.14 | 22.89 | **22.87** |
| Full history, `sdpa` | 20.47 | 15.65 | 10.44 | 6.15* | 3.66 | 1.92 |
| Full history, `matmul` | 26.39 | 23.37 | 21.85 | 18.61* | 14.15 | 8.99 |
| Full history, `matmul+prealloc` | 27.07 | 25.93 | 23.17 | 20.47* | 18.62 | **13.49** |

![grouped attention](../results/profile/grouped_attention/profile.png)

* At 32,880 tokens the gap shrinks from 7.8× to 1.7×.
* Preallocation only helps full history. A full streaming cache is rewritten by eviction for every token anyway.
* \* Re-measured. Two full-history rows at 8,284 tokens stalled in the main run (1.33 and 3.44 tokens/s), most
  likely from memory swapping. The table uses the rerun in `recheck/` for that column, and the plot shows it as
  hollow circles. `profile.csv` keeps the stalled rows.
* The `sdpa` full-history time to first token at 32,880 tokens was inflated the same way in both of these runs.
  Use the 582 ms above.

## Reproduce

```bash
python scripts/validate_sinks.py       # about 45 min
python scripts/profile_memory.py       # about 10 min. On a laptop, prefix with caffeinate -i so it stays awake
python scripts/profile_memory.py --configs sdpa matmul matmul+prealloc --out results/profile/grouped_attention   # about 20 min
python scripts/profile_memory.py --modes full --lengths 8192 32768 --configs sdpa matmul matmul+prealloc \
    --out results/profile/grouped_attention/recheck
python scripts/profile_memory.py --replot --out results/profile/grouped_attention   # redraw from the saved CSV
```

`tests/test_cache.py` checks the cache on tiny random models: logits after eviction match a fresh run on the kept
tokens, saving and restoring is exact, and the grouped attention matches the default one.

## Limits

* One conversation at a time, Llama-family models, `transformers==4.52.4`.
* PyTorch has no peak-memory counter on a Mac, so GPU memory is sampled after each forward pass.
* Evidence plus question must fit in the recent window; the backend refuses anything longer.
