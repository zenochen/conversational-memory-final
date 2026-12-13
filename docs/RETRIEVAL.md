# Retrieval: message archive, BM25, embeddings and fusion

The archive keeps every original message, splits long messages into chunks and returns ranked
candidate `EvidenceRecord`s. The evidence selector ([EVALUATION.md](EVALUATION.md)) then applies
the relevance gate, deduplication and the token budget, and the backend inserts what it selects.

The archive is session-scoped and in memory. It receives **every message**, not only evicted
messages, because a partially evicted message may also need retrieval. Register its callback before
feeding conversation history, and do not mix archives across sessions that reuse source IDs.

## Code map

| File | Responsibility |
|---|---|
| `streaming_backend/archive.py` | Full original text, raw text chunks, copied getters, cached vectors, filtered candidate search |
| `streaming_backend/embeddings.py` | Pretrained encoder loading, encoder-input length checks, unit-length float32 vectors |
| `streaming_backend/bm25.py` | Lexical terms, observable-history TF/DF/length statistics, positive-IDF BM25 ranking |
| `streaming_backend/fusion.py` | Reciprocal rank fusion of chunk rankings; validates chunk identity consistency |
| `streaming_backend/retrieval.py` | `RetrievalPipeline`: bridge from backend requests to candidate search, then an injected selector |
| `streaming_backend/records.py` | Shared `Message`, `EvidenceRecord`, `RetrievalRequest`, `AnswerResult` and `AnswerStats` records; no torch imports |
| `tests/test_archive.py`, `test_embeddings.py`, `test_bm25.py`, `test_retrieval.py` | Chunking, encoder, BM25 and fusion/bridge tests |

## Shared records

`Message(msg_id, role, text, timestamp, n_tokens=0)` stores an entire original turn. IDs are
increasing integers **within one session**. `n_tokens` includes the answering model's chat-template
overhead; it is not the chunk-body length.

`EvidenceRecord(source_id, speaker, timestamp, text, score=0.0, chunk_id=None)` represents one
candidate chunk. The archive creates IDs such as `17:0000`. Different chunks can share
`source_id=17`; they keep separate chunk IDs. `source_id`, `speaker` and `timestamp` come directly
from the parent `Message`. Text is a slice of the original string, not a generated summary.

`RetrievalRequest(question, budget_tokens, in_window_ids, before_msg_id, evidence_cost)` is built by
the backend. Candidate search must use `source_id < before_msg_id` and exclude `in_window_ids`. The
latter contains messages **fully** present in the recent window; partial messages remain eligible.

## Public interfaces

| Interface | Result / behavior |
|---|---|
| `load_tokenizer(model_name=DEFAULT_TOKENIZER_MODEL, *, local_files_only=False, revision=None)` | Load only a verified fast tokenizer |
| `split_message(msg, tokenizer, *, max_tokens=50, overlap_tokens=10)` | Original `EvidenceRecord` chunks |
| `load_embedding_model(model_name=DEFAULT_EMBEDDING_MODEL, *, device="cpu", local_files_only=False, revision=None)` | Pretrained SentenceTransformer with its own tokenizer and pooling |
| `encode_texts(model, texts)` | NumPy float32 array `[number_of_texts, dimension]`, unit-length rows |
| `MessageArchive(tokenizer=None, *, max_tokens=50, overlap_tokens=10, encoder=None)` | Session archive; omitting the tokenizer loads the default; supplying an encoder enables vector indexing |
| `archive.add(msg)` | Atomically save original, chunks and optional vectors; a duplicate source ID raises `ValueError` |
| `archive.get(msg_id)` | Copied original `Message`; a missing ID raises `KeyError` |
| `archive.get_chunks(msg_id=None)` | Copied chunks for one source, or all sources in insertion order |
| `archive.get_embedding(chunk_id)` | Copied vector; a missing or unencoded chunk raises `KeyError` |
| `archive.semantic_search(question, k=20, *, before_msg_id=None, exclude_ids=None)` | Ranked candidates with cosine scores; requires an encoder |
| `lexical_terms(text)` in `bm25.py` | Lowercase ASCII letters/digits; repeated terms retained |
| `BM25Index(records, *, before_msg_id=None, k1=1.2, b=0.75)` | Copied snapshot; cutoff applied before all corpus statistics |
| `index.search(question, k=20, *, exclude_ids=None)` | Positive BM25 scores; recent-source exclusion before top-k |
| `archive.bm25_search(question, k=20, *, before_msg_id=None, exclude_ids=None, k1=1.2, b=0.75)` | Build and search an observed-history BM25 snapshot without an encoder |
| `reciprocal_rank_fusion(rankings, *, rrf_constant=60, k=None)` in `fusion.py` | Fuse input lists by chunk identity and rank; return copied candidates |
| `archive.search(question, k=20, *, mode="hybrid", before_msg_id=None, exclude_ids=None, per_ranker_k=20, rrf_constant=60)` | `bm25`, `embedding` or RRF `hybrid`; no budget packing |
| `RetrievalPipeline(archive, select, *, mode="hybrid", k=20, per_ranker_k=20, rrf_constant=60)` | Keeps `.archive`; requires a selector callback |
| `pipeline(req)` | Search with the request filters, then return `select(candidates, req.budget_tokens, req.evidence_cost)` |
| `archive.clear()` | Clear originals, chunks and vectors; keep the loaded tokenizer and encoder |

Search cutoffs and exclusions must be supplied when replaying a historical question; the standalone
defaults search the entire current archive. Semantic search returns candidates even when similarity
is low, and candidates are not deduplicated or packed into a token budget. Both are the selector's job.

## Lexical ranking

For BM25, **one chunk is one document**. `lexical_terms` uses `re.findall(r"[a-z0-9]+", text.lower())`;
it keeps numbers such as `4719`, and repeated words affect document TF. There is no stemming or
stopword removal.

For observed chunk count `N`, chunks containing a term `df`, its within-chunk count `tf`, chunk
lexical length `dl` and corpus average `avgdl`:

```text
idf(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(d, q) = sum over distinct matched query terms t:
    idf(t) * tf(t,d) * (k1 + 1)
    / (tf(t,d) + k1 * (1 - b + b * dl / avgdl))
```

Defaults are `k1=1.2`, `b=0.75`. An absent query term contributes zero. Search returns only positive
scores; an empty or unseen-term query returns `[]`. Repeated query words count once. Equal scores
sort by `source_id`, then `chunk_id`.

The replay cutoff applies **before** computing `N`, `df` and `avgdl`, so later turns cannot alter an
earlier question's BM25 scores. Fully resident sources still count in the corpus statistics but cannot
appear in the returned candidates. Statistics are rebuilt per query rather than kept in an inverted
index.

Known-score check: chunks `locker code 4719`, `gym closes nine` and `locker near gym entrance`; query
`locker code` returns source 0 at `1.512717`, then source 2 at `0.434457`. Source 1 has no matching
term and is omitted.

The formula is the positive-IDF form documented by
[Lucene BM25Similarity](https://lucene.apache.org/core/9_10_0/core/org/apache/lucene/search/similarities/BM25Similarity.html).
Background: [Robertson and Zaragoza, 2009](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf).

## Fusion and score meanings

Hybrid search retrieves up to `per_ranker_k=20` eligible chunks from each route independently, then
returns at most `k=20` fused candidates. Filters run before each route's top-k, so raising the final
`k` cannot recover a chunk missing from both route lists; raise `per_ranker_k` instead.

```text
RRF(chunk) = sum over routes containing this chunk:
    1 / (rrf_constant + rank_in_that_route)
```

Ranks start at 1 and the default constant is 60. A missing route contributes zero. RRF combines
ranks, not raw BM25 or cosine scores. Equal fused scores sort by `source_id`, then `chunk_id`.

| `mode` | Meaning of `EvidenceRecord.score` |
|---|---|
| `"bm25"` | Positive BM25 lexical relevance |
| `"embedding"` | Cosine similarity, approximately in [-1, 1] |
| `"hybrid"` | Sum of reciprocal ranks; neither a probability nor a cosine similarity |

Fusion matches **chunk IDs**, so two chunks of one message remain two candidates, and one chunk found
by both routes becomes one candidate with both contributions. This identity merge is separate from
the selector's content deduplication. Each route must contain unique, nonempty chunk IDs, and the same
chunk ID must carry identical source ID, speaker, timestamp and text across routes; otherwise fusion
raises `ValueError`. Returned records are copies.

For lists `[A, B, C]` and `[B, C, A, D]`, RRF with constant 60 orders them `B (0.032522)`,
`A (0.032266)`, `C (0.032002)`, `D (0.015625)`.
Reference: [Cormack et al., SIGIR 2009](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf).

## Models and token counting

The chunk tokenizer defaults to `unsloth/Llama-3.2-3B-Instruct`, matching the answering model. Chunks
are source-token windows of 50 tokens with a 10-token overlap. Fast-tokenizer character offsets
recover the raw text, so `msg.text[start:end]` keeps the original spelling instead of decoding token
IDs. Chunks with no usable token offsets are omitted; the original message is still stored.

The embedding model defaults to `sentence-transformers/all-MiniLM-L6-v2`, an English 384-dimensional
encoder with its own tokenizer, pooling and 256-word-piece input limit. Over-limit inputs raise an
error instead of being silently truncated. Keep the encoder fixed for an index's lifetime and rebuild
after changing models.

Adding a message prepares its chunks and vectors before changing the archive tables, so an encoding
failure leaves that message out of the archive. Duplicate message IDs raise `ValueError`; they
usually mean a repeated attachment or backfill, or a missing session reset.

Three token counts differ: answering-model tokens, encoder tokens and BM25 lexical terms. Inserted
evidence also includes source labels and shared formatting, so budgets are measured with
`req.evidence_cost(records)` or `backend.evidence_cost(records)`.

## Standalone candidate search

```python
from streaming_backend.archive import MessageArchive, load_tokenizer
from streaming_backend.embeddings import load_embedding_model
from streaming_backend.records import Message

archive = MessageArchive(load_tokenizer(), encoder=load_embedding_model())
archive.add(Message(0, "user", "My gym locker code is 4719.", "2026-11-29"))
question = "What is my locker PIN?"
lexical = archive.search(question, mode="bm25", before_msg_id=1)
semantic = archive.search(question, mode="embedding", before_msg_id=1)
candidates = archive.search(question, mode="hybrid", before_msg_id=1)
```

For a lexical-only archive, omit `encoder` and use `bm25`. `embedding` and `hybrid` require an encoder
and raise a clear error without one; a mode never silently falls back to another algorithm.

## Connecting to the backend

The backend's `retriever(req)` callback expects **already selected evidence**, so the selector sits
between candidate search and insertion:

```text
select(candidates, budget_tokens, evidence_cost) -> list[EvidenceRecord]
```

The demo and benchmark use `make_production_adapter(backend)` from `streaming_backend/selection_pipeline.py`,
which builds the archive, the query-aware retriever and the frozen selector together. To assemble the
pieces by hand:

```python
from streaming_backend.adapter import ChatAdapter
from streaming_backend.archive import MessageArchive
from streaming_backend.embeddings import load_embedding_model
from streaming_backend.retrieval import RetrievalPipeline
from streaming_backend.selection import pack_greedy

archive = MessageArchive(backend.tok, encoder=load_embedding_model())
pipeline = RetrievalPipeline(archive, pack_greedy, mode="hybrid")
backend.on_message_added.append(archive.add)        # before any history is added
adapter = ChatAdapter(backend, retriever=pipeline, evidence_budget=256)
```

`pipeline(req)` forwards `req.question`, `req.before_msg_id` and `req.in_window_ids` to candidate
search, then calls the selector with the backend's real cost callback. If you attach after history
already exists, backfill the existing `backend.messages` into a new archive once, in source order,
then register the callback. A direct `backend.reset()` must be paired with `archive.clear()`;
`ChatAdapter.reset()` does this when the retriever exposes `.archive`. Each session needs its own
archive and pipeline, and archive operations are single-threaded.

## Tests and known limitation

```bash
python -m pytest tests/test_archive.py tests/test_embeddings.py tests/test_bm25.py tests/test_retrieval.py -q
```

Tests use offline fast tokenizers, known vectors for deterministic ranking and a small locally built
Transformer for encoder checks.

Hybrid ranking is not guaranteed to beat either route on every query. For example, `What is the name
of my pet bunny?` can favor a locker message in hybrid mode because that message wins BM25 on common
words, even when the encoder favors the rabbit message.
