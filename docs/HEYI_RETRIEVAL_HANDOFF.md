# Heyi retrieval handoff

> Distribution note: this repository contains Heyi's retrieval code, shared
> `records.py`, and the adapter reference. The code map and backend API section
> also describe Zeno's external runtime. Files such as `backend.py`, `cache.py`,
> `chat_format.py`, `toy_retriever.py`, `HANDOFF.md`, full-model CLI/profiling
> scripts, `tests/test_cache.py`, and `results/` are in Zeno's repository and
> are not bundled here. See `ATTRIBUTION.md` for origins and integration.

Updated: 2026-11-29. Audience: Zeno, Caleb, Felix, and anyone integrating the
conversational-memory project. Paths below are relative to the repository root.

## Implementation status

| Component | Current status |
|---|---|
| Original-message archive and token-based chunks | Implemented |
| Pretrained embeddings and semantic search | Implemented |
| BM25 | Implemented; known-score and temporal-statistics checks passed |
| RRF and unified search | Implemented; three modes and selector bridge available |
| Budget selection, thresholds, semantic/text deduplication | Caleb's responsibility |
| Full 200-question benchmark and live-model hybrid replay | Not run in this implementation session |

This file describes the implemented interfaces. The original-message, chunking,
embedding, BM25, and RRF components are available together in this snapshot.

## Ownership and data flow

Heyi preserves originals, splits long messages, indexes text, and returns ranked
candidate `EvidenceRecord`s. Caleb selects evidence using deduplication,
thresholds, and the token budget. Zeno owns the model/KV cache and evidence
insertion. Felix owns the web interface and comparison replay.

The archive is session-scoped and in memory. It receives **every message**, not
only evicted messages. Register its callback before feeding conversation history.
Do not mix archives across sessions that reuse source IDs.

## Code map

| File | Responsibility |
|---|---|
| `streaming_backend/records.py` | Shared `Message`, `EvidenceRecord`, `RetrievalRequest`, `AnswerResult`, and `AnswerStats` contracts; no torch imports |
| `streaming_backend/archive.py` | Full original text, raw text chunks, copied getters, cached vectors, filtered semantic candidate search |
| `streaming_backend/embeddings.py` | Pretrained encoder loading, encoder-input length checks, unit-length float32 vectors |
| `streaming_backend/bm25.py` | Lexical terms, observable-history TF/DF/length statistics, positive-IDF BM25 ranking |
| `streaming_backend/fusion.py` | Reciprocal rank fusion of chunk rankings; validates chunk identity consistency |
| `streaming_backend/retrieval.py` | Callable bridge from backend requests to candidate search, then Caleb's injected selector |
| `streaming_backend/toy_retriever.py` | Legacy keyword-overlap demonstration; **not BM25**; includes temporary packing logic |
| `streaming_backend/backend.py` | Message callbacks, live KV cache, retrieval request, evidence formatting/insertion, answers and replay |
| `streaming_backend/chat_format.py` | Answering model's chat template and tokenizer operations |
| `streaming_backend/cache.py` | Bounded KV cache, protected prefix, eviction, position handling, snapshot/restore |
| `streaming_backend/adapter.py` | `ChatAdapter`/`MockAdapter`, UI streaming updates, session reset |
| `scripts/archive_demo.py` | Actual tokenizer output, encoded keys, offsets, chunks |
| `scripts/embedding_demo.py` | Actual pretrained vectors and three synthetic paraphrase retrieval checks |
| `scripts/retrieval_demo.py` | Three retrieval modes, source cutoffs and recent-source exclusion using the real pretrained encoder |
| `tests/test_archive.py` | Original preservation, chunk windows/offsets/overlap, Unicode, errors and reset |
| `tests/test_embeddings.py` | Encoder inference and local loading; normalization, semantic ranking, filters, atomic errors and vector isolation |
| `tests/test_bm25.py` | Known scores, TF/IDF, temporal statistics, metadata, ties, numeric validation and archive integration |
| `tests/test_retrieval.py` | RRF math/identity, mode dispatch, filtered ranking, selector forwarding and actual adapter reset |
| `requirements.txt`, `pyproject.toml` | Dependency versions and optional retrieval extra |
| `scripts/smoke_test.py`, `scripts/chat_demo.py`, `scripts/_load.py` | Legacy full-model CLI demos and zero-argument retriever loader |
| `scripts/validate_sinks.py`, `scripts/profile_memory.py`, `results/` | Zeno's cache validation/profiling tools and earlier outputs |
| `tests/test_cache.py`, `HANDOFF.md` | Original backend/cache tests and Zeno's detailed runtime handoff |

## Backend and UI entry points

These interfaces already exist; retrieval work does not change their signatures.

| Interface | Used by / behavior |
|---|---|
| `StreamingChatBackend.from_pretrained(model_name=DEFAULT_MODEL, device=None, dtype=None, attn_implementation="sdpa", **kwargs)` | Zeno: load the answering model/tokenizer; accepts settings such as `capacity=2048`, `evidence_order="time"`, `keep_replay=8` |
| `backend.add_message(role, text, timestamp=None)` | Append a turn and invoke `on_message_added` callbacks with its `Message` before cache insertion |
| `backend.on_message_added` / `backend.on_message_evicted` | Lists of callbacks; register archive on **added**, because a partially evicted message may also need retrieval |
| `backend.answer_stream(question, evidence=None, retriever=None, evidence_budget=None, timestamp=None, max_new_tokens=None, commit=True)` | Yield text fragments, then an `AnswerResult`; pass packed evidence or a `retriever(req)` callback |
| `backend.answer(question, **kwargs)` | Non-streaming final `AnswerResult` |
| `backend.replay_stream(replay_id, **kwargs)` / `backend.replay(replay_id, **kwargs)` | Use historical cache snapshot and source cutoff; do not append replay output to live history |
| `backend.evidence_cost(records)` | Formatted evidence token cost, including labels and shared wrappers |
| `backend.evidence_line(record)` / `backend.evidence_block(records)` / `backend.user_turn_text(question, records)` | Shared evidence formatting; source labels look like `[#17 \| timestamp \| user] text` |
| `backend.order_evidence(records)` | Chronological by default; `evidence_order="given"` preserves supplied ordering |
| `backend.count_tokens(text)` | Answering-model tokenizer count |
| `backend.in_window_ids()` / `backend.evicted_ids()` / `backend.window_coverage()` | Fully retained IDs, evicted IDs, and fraction remaining per message |
| `backend.history_tokens()` / `backend.status()` | Cache occupancy and UI/benchmark status |
| `backend.reset(system_prompt=None)` | Reset live history/cache and replay points; caller must also clear a separately managed archive |
| `ChatAdapter(backend, retriever=None, evidence_budget=256)` | Felix: UI boundary; calls the backend with retrieval on/off |
| `adapter.send(user_text, use_retrieval=True)` / `adapter.replay(replay_id, use_retrieval)` | Iterators of `TurnUpdate` |
| `adapter.reset(system_prompt=None)` | Reset backend and clear `retriever.archive` when exposed |
| `adapter.status()` / `adapter.transcript()` | Status dictionary / list of message dictionaries with eviction flags |
| `MockAdapter(capacity=2048, token_delay_s=0.03)` | Same UI methods with canned replies, no real retrieval/model inference |

`TurnUpdate` carries `text`, `done`, `evidence` dictionaries, optional `stats`,
`status`, `replay_id`, and `retrieval_used`. The final `AnswerResult` holds the
question/answer, selected evidence, optional `AnswerStats`, committed question
and answer message IDs, and replay ID. `AnswerResult` and `AnswerStats` provide
`to_dict()`; `TurnUpdate` exposes its dataclass fields directly.
`AnswerStats` reports retrieval/prefill/decode latency, TTFT, tokens, displacement,
cache size and memory; use the shared record definition for the full schema.

## Shared records

`Message(msg_id, role, text, timestamp, n_tokens=0)` stores an entire original
turn. IDs are increasing integers **within one session**. `n_tokens` includes
the answering model's chat-template overhead; it is not the chunk-body length.

`EvidenceRecord(source_id, speaker, timestamp, text, score=0.0, chunk_id=None)`
represents one candidate chunk. This archive creates IDs such as `17:0000`.
Different chunks can share `source_id=17`; retain their separate chunk IDs.
The fields `source_id`, `speaker`, and `timestamp` come directly from the parent
`Message`. Text is an original-string slice, not a generated summary.

`RetrievalRequest(question, budget_tokens, in_window_ids, before_msg_id,
evidence_cost)` is constructed by the backend. Candidate search must use
`source_id < before_msg_id` and exclude `in_window_ids`. The latter contains
messages **fully** present in the recent window; partial messages remain eligible.

## Current public interfaces

| Interface | Result / behavior |
|---|---|
| `load_tokenizer(model_name=DEFAULT_TOKENIZER_MODEL, *, local_files_only=False, revision=None)` | Load only a verified fast tokenizer |
| `split_message(msg, tokenizer, *, max_tokens=50, overlap_tokens=10)` | Original `EvidenceRecord` chunks |
| `load_embedding_model(model_name=DEFAULT_EMBEDDING_MODEL, *, device="cpu", local_files_only=False, revision=None)` | Pretrained SentenceTransformer with its own tokenizer and pooling |
| `encode_texts(model, texts)` | NumPy float32 array `[number_of_texts, dimension]`, unit-length rows |
| `MessageArchive(tokenizer=None, *, max_tokens=50, overlap_tokens=10, encoder=None)` | Session archive; omitting tokenizer loads the default tokenizer; supplying encoder enables vector indexing |
| `archive.add(msg)` | Atomically save original, chunks, and optional vectors; duplicate source ID raises `ValueError` |
| `archive.get(msg_id)` | Copied original `Message`; missing ID raises `KeyError` |
| `archive.get_chunks(msg_id=None)` | Copied chunks for one source, or all sources in insertion order |
| `archive.get_embedding(chunk_id)` | Copied vector; missing/unencoded chunk raises `KeyError` |
| `archive.semantic_search(question, k=20, *, before_msg_id=None, exclude_ids=None)` | Ranked candidates with cosine scores; requires configured encoder |
| `lexical_terms(text)` in `bm25.py` | Lowercase ASCII letters/digits; repeated terms retained |
| `BM25Index(records, *, before_msg_id=None, k1=1.2, b=0.75)` | Copied snapshot; cutoff applied before all corpus statistics |
| `index.n_documents`, `index.avg_length`, `index.idf(term)` | Inspect chunk count, average lexical length and positive IDF |
| `index.search(question, k=20, *, exclude_ids=None)` | Positive BM25 scores; recent-source exclusion before top-k |
| `archive.bm25_search(question, k=20, *, before_msg_id=None, exclude_ids=None, k1=1.2, b=0.75)` | Build and search an observed-history BM25 snapshot, without requiring an encoder |
| `reciprocal_rank_fusion(rankings, *, rrf_constant=60, k=None)` in `fusion.py` | Fuse input lists by chunk identity and rank; return copied candidates |
| `archive.search(question, k=20, *, mode="hybrid", before_msg_id=None, exclude_ids=None, per_ranker_k=20, rrf_constant=60)` | `bm25`, `embedding`, or RRF `hybrid`; no evidence budget packing |
| `RetrievalPipeline(archive, select, *, mode="hybrid", k=20, per_ranker_k=20, rrf_constant=60)` | Retain `.archive`; require Caleb's selector callback |
| `pipeline(req)` | Search with request filters, then return `select(candidates, req.budget_tokens, req.evidence_cost)` |
| `archive.clear()` | Clear originals, chunks and vectors; retain loaded tokenizer/encoder |

All search cutoffs/exclusions must be supplied when evaluating historical replay.
The standalone defaults search the entire current archive. Semantic search
returns candidates even when similarity is low; Caleb owns threshold selection.
Candidate text is not semantically deduplicated or packed into a token budget.

## Lexical ranking details

For BM25, **one chunk is one document**. `lexical_terms` uses
`re.findall(r"[a-z0-9]+", text.lower())`; it keeps numbers such as `4719` and
`0000`, and repeated words affect document TF. This baseline has no stemming or
stopword removal. It does not provide Chinese word segmentation.

For observed chunk count `N`, chunks containing a term `df`, its within-chunk
count `tf`, chunk lexical length `dl`, and corpus average `avgdl`:

```text
idf(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(d, q) = sum over distinct matched query terms t:
    idf(t) * tf(t,d) * (k1 + 1)
    / (tf(t,d) + k1 * (1 - b + b * dl / avgdl))
```

Defaults are `k1=1.2`, `b=0.75`. An absent query term contributes zero. Search
returns only positive scores; an empty/unseen-term query returns `[]`. Repeated
query words count once. Equal scores sort by `source_id`, then `chunk_id`.

Replay cutoff applies **before** computing `N`, `df`, and `avgdl`; future turns
cannot alter an old query's BM25 scores. Fully recent-window sources still belong
to observed-history statistics, but cannot appear in the returned candidates.
The small-project implementation rebuilds statistics per query rather than
maintaining a production inverted index.

Known-score check: chunks `locker code 4719`, `gym closes nine`, and
`locker near gym entrance`; query `locker code` returns source 0 at `1.512717`
then source 2 at `0.434457`. Source 1 has no matching lexical term and is omitted.

The formula uses the positive-IDF form documented by
[Lucene BM25Similarity](https://lucene.apache.org/core/9_10_0/core/org/apache/lucene/search/similarities/BM25Similarity.html).
Background: [Robertson and Zaragoza, 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf).

## Fusion and score meanings

Hybrid search independently retrieves up to `per_ranker_k=20` eligible chunks
from each route, then returns at most final `k=20` fused candidates. Filters run
before each route's top-k. Increasing final `k` cannot recover a chunk omitted
from both route lists; increase `per_ranker_k` to widen that candidate pool.

```text
RRF(chunk) = sum over routes containing this chunk:
    1 / (rrf_constant + rank_in_that_route)
```

Ranks start at 1, and the default constant is 60. A missing route contributes
zero. RRF combines ranks, not BM25 and cosine raw scores. Equal fused scores sort
by `source_id`, then `chunk_id`.

| `mode` | Meaning of `EvidenceRecord.score` |
|---|---|
| `"bm25"` | Positive BM25 lexical relevance |
| `"embedding"` | Cosine similarity, approximately in [-1, 1] |
| `"hybrid"` | Sum of reciprocal ranks; neither a probability nor cosine similarity |

Fusion matches **chunk IDs**, so two chunks of one message remain two candidates.
One chunk appearing in both routes becomes one candidate with both rank
contributions. This identity merge is separate from Caleb's content/semantic
deduplication. Different chunk IDs with identical text remain distinct.

Each input route must contain unique, nonempty chunk IDs. Across routes, the
same chunk ID must have identical source ID, speaker, timestamp and original
text; inconsistent metadata raises `ValueError`. Input scores may differ and are
ignored by fusion. Returned records are copies.

For lists `[A, B, C]` and `[B, C, A, D]`, RRF with constant 60 orders them
`B (0.032522)`, `A (0.032266)`, `C (0.032002)`, `D (0.015625)`.
Reference: [Cormack et al., SIGIR 2009](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf).

## Models and token counting

The chunk tokenizer defaults to `unsloth/Llama-3.2-3B-Instruct`, matching the
backend default. It uses source-token windows of 50 tokens with 10-token overlap.
Fast-tokenizer offsets recover raw text. Outer whitespace and gaps are retained;
overflow spans are sorted because left truncation can return reverse windows.
Internally, `encoded["input_ids"]` contains a list of token-ID windows and
`encoded["offset_mapping"]` contains matching windows of `(char_start, char_end)`
pairs into `msg.text`. Offsets use Python string indices with an exclusive end;
`msg.text[start:end]` keeps original spelling rather than decoding token IDs.
Chunks with no usable token offsets are omitted; the original is still stored.

The embedding model defaults to `sentence-transformers/all-MiniLM-L6-v2`, an
English 384-dimensional encoder. It has a separate tokenizer, pooling, and
256-word-piece input limit. Over-limit encoder inputs raise an error instead of
silently truncating. Supply smaller chunks when necessary. Keep encoder weights
and configuration fixed for the index's lifetime; rebuild after changing models.

Adding a message prepares its chunks/vectors before changing archive tables.
An encoding failure therefore leaves that message uncommitted in the archive. Missing original
or vector IDs raise `KeyError`; duplicate message IDs raise `ValueError`. Duplicate
IDs usually indicate repeated attachment/backfill or a missing session reset.
Search limits are nonnegative integers; BM25 requires finite `k1 >= 0` and
`0 <= b <= 1`; the RRF constant must be finite and nonnegative. Empty searches
return lists, never `None`.

These counts differ: answering-model tokens, encoder tokens, and lexical terms
for BM25. Final evidence also includes source labels and shared formatting.
Caleb must use `req.evidence_cost(records)`/`backend.evidence_cost(records)` to
measure the formatted block. Actual answer statistics can differ slightly due
to tokenizer boundaries around the question.

## Standalone candidate search

```python
from streaming_backend.archive import MessageArchive, load_tokenizer
from streaming_backend.embeddings import load_embedding_model
from streaming_backend.records import Message

archive = MessageArchive(load_tokenizer(), encoder=load_embedding_model())
archive.add(Message(0, "user", "My gym locker code is 4719.", "2026-11-29"))
original = archive.get(0)
chunks = archive.get_chunks(0)
vector = archive.get_embedding("0:0000")
question = "What is my locker PIN?"
lexical = archive.search(question, mode="bm25", before_msg_id=1)
semantic = archive.search(question, mode="embedding", before_msg_id=1)
candidates = archive.search(question, mode="hybrid", before_msg_id=1)
# original and chunks keep raw text; each candidate includes its source/chunk ID.
```

For a lexical-only archive, omit `encoder` in its constructor and use `bm25`.
`embedding` and `hybrid` require an encoder and raise a clear error when absent;
the mode never silently falls back to another algorithm.

## Connect Caleb's selector and the backend

The selector contract is:

```text
select(candidates, budget_tokens, evidence_cost) -> list[EvidenceRecord]
```

Caleb owns the implementation: deduplicate/threshold candidates, choose a subset
within the formatted evidence budget, and return selected records. `None` means
no token-budget limit. The bridge forwards the actual backend cost callback,
including for an empty candidate list; it does not estimate token cost itself.

Construct the adapter before adding history:

```python
from streaming_backend.adapter import ChatAdapter
from streaming_backend.archive import MessageArchive
from streaming_backend.embeddings import load_embedding_model
from streaming_backend.retrieval import RetrievalPipeline


def make_adapter(backend, select):  # select is Caleb's callable, supplied by caller
    archive = MessageArchive(backend.tok, encoder=load_embedding_model())
    pipeline = RetrievalPipeline(archive, select, mode="hybrid")
    backend.on_message_added.append(archive.add)
    return ChatAdapter(backend, retriever=pipeline, evidence_budget=256)
```

`pipeline(req)` forwards `req.question`, `req.before_msg_id`, and
`req.in_window_ids` to candidate search, then invokes the selector. This keeps
the backend's `retriever(req) -> selected evidence` contract intact. Felix can
use `adapter.send(...)` and `adapter.replay(...)` as before. A selector is
required: this implementation does not supply Caleb's production packing logic.

If attaching after history already exists, backfill existing `backend.messages`
into a new archive once, in source order, and register the callback for future
turns; do not add the same message twice. Do not register duplicate callbacks.
Session operations are single-threaded; no concurrent archive mutation is
supported. Each session needs its own archive/pipeline.

The legacy `scripts/_load.py` CLI loader calls a retriever class with no
arguments. `RetrievalPipeline` requires `archive` and `select`, so construct it
explicitly as above rather than passing it directly to `--retriever`.

## Setup and verification

Python 3.9+; `transformers==4.52.4`, `sentence-transformers==4.1.0`, NumPy and
PyTorch. These versions were checked with `pip check`.

```bash
python -m pip install -e '.[retrieval]'
python scripts/archive_demo.py
python scripts/embedding_demo.py
python scripts/retrieval_demo.py
python -m unittest discover -s tests -p 'test_archive.py' -v
python -m unittest discover -s tests -p 'test_embeddings.py' -v
python -m unittest discover -s tests -p 'test_bm25.py' -v
python -m unittest discover -s tests -p 'test_retrieval.py' -v
```

Verified on 2026-11-29 with Python 3.9.6, transformers 4.52.4,
sentence-transformers 4.1.0, torch 2.8.0 and NumPy 2.0.2:

| Check | Result |
|---|---|
| Archive/chunking unit tests | 16 passed |
| Encoder/vector unit tests | 14 passed |
| BM25 unit tests | 9 passed |
| Fusion/search/bridge unit tests | 11 passed |
| Combined component run | **50 passed**, 5.229 seconds on this machine |
| Real pretrained retrieval demo | Passed asserted lexical/paraphrase matches and source filters; diagnostic failure retained |
| Dependency consistency | `pip check`: no broken requirements |
| Independent code review | BM25 and fusion/bridge approved after fixes and regression coverage |

Combined command from the repository root:

```bash
PYTHONPATH=tests python -m unittest -v test_archive test_embeddings test_bm25 test_retrieval
```

The macOS Python 3.9 environment prints a LibreSSL/urllib3 compatibility warning
and a tokenizer fork warning; tests still pass. The deliberately oversized-input
test also prints the expected tokenizer length warning before rejection.

Tests use offline real fast tokenizers, known vectors for deterministic ranking,
and a locally built tiny Transformer for inference/loading checks. The separate
demos load the actual default tokenizer and trained MiniLM weights. Once both
models are cached, pass `--local-files-only` to avoid model downloads.

The retrieval demo is a small synthetic path/filter check. It also prints a
challenging paraphrase: `What is the name of my pet bunny?` can favor the locker
message in hybrid mode because that message wins BM25 on common words, even
when the encoder favors the rabbit message. RRF is not guaranteed to improve
every query. The English lexical baseline currently retains common words;
stopword removal, alternative analysis and ranking parameters require evaluation.
These component checks are not the planned 200-question benchmark or a claim
about final recall accuracy. No full answering-model hybrid replay was run here.

## Integration constraints

Use `backend.on_message_added.append(archive.add)` before history is added.
Direct `backend.reset()` must be paired with `archive.clear()`. `ChatAdapter.reset`
already clears `retriever.archive` when that attribute is present; the final
retrieval bridge exposes it.

The backend's `retriever(req)` callback expects **already selected evidence**.
Do not pass an unbudgeted candidate search directly to it. Caleb's selector must
sit between candidate search and backend insertion. Evidence is inserted in time
order by default; use backend `evidence_order="given"` to preserve selected order.

Zeno's original `HANDOFF.md` remains available for
cache internals and earlier profiling results; its temporary packed-retriever
example does not change the team boundary above.
