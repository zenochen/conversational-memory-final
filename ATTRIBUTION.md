# Attribution and integration context

This repository is the merged MIT 6.5940 (TinyML and Efficient Deep Learning
Computing, Fall 2026) course project by Felix Zhan, Zeno Chen, Heyi Li and
Caleb Song. It contains the streaming backend, the retrieval module, the
evidence selector and evaluation package, and the local browser demo.

Repository: https://github.com/zenochen/conversational-memory-final

## Who wrote what

| Files | Author and role |
|---|---|
| `streaming_backend/cache.py`, `attention.py`, `backend.py`, `chat_format.py`, `records.py`, `adapter.py`, `toy_retriever.py`, `__init__.py` | Zeno Chen. StreamingLLM KV cache with optional preallocation, grouped-query attention without the KV-head copy, chat backend, temporary evidence insertion and cache restoration, shared record contracts and the UI adapter. `toy_retriever.py` is a legacy keyword-overlap stand-in, not the project retriever |
| `scripts/validate_sinks.py`, `profile_memory.py`, `smoke_test.py`, `chat_demo.py`, `_load.py`, `_plot.py`; `tests/test_cache.py`; `results/step1_sinks/`, `results/profile/` (including `grouped_attention/`); `docs/STREAMING_BACKEND.md` | Zeno Chen. Sink validation, memory and latency profiling on an Apple M4 Pro, full-model CLI demos, cache tests and the backend guide |
| `streaming_backend/archive.py`, `embeddings.py`, `bm25.py`, `fusion.py`, `retrieval.py` | Heyi Li. Message archive, 50-token chunks with 10-token overlap, MiniLM embeddings, BM25, reciprocal rank fusion and the retrieval bridge |
| `tests/test_archive.py`, `test_embeddings.py`, `test_bm25.py`, `test_retrieval.py`; `docs/RETRIEVAL.md` | Heyi Li. Retrieval tests and design notes |
| `streaming_backend/selection.py`, `selection_pipeline.py` | Caleb Song. Budgeted greedy packer, gated production selector (cosine gate tau = 0.5, deduplication, time order) and the production adapter factory the demo uses |
| `evaluation/`, `configs/`, `results/supercloud/` | Caleb Song. Controlled dataset generator, LoCoMo integration, benchmark runner, metrics, bootstrap statistics, plots, frozen configuration and the MIT SuperCloud results |
| `scripts/generate_controlled.py`, `prepare_locomo.py`, `run_benchmark.py`, `analyze_results.py`, `tune_threshold.py`, `sensitivity.py`, `audit_pilot.py`, `supercloud.sbatch`, `env_setup.example.sh` | Caleb Song. Data preparation, threshold tuning, benchmark and cluster scripts |
| `tests/test_selection.py`, `test_selection_pipeline.py`, `test_statistics.py`, `test_controlled.py`, `test_datasets.py`, `test_locomo.py`, `test_metrics.py`, `test_runner.py`, `tests/fixtures/` | Caleb Song. Selector, pipeline and evaluation tests |
| `docs/EVALUATION.md`, `docs/RESULTS.md` | Caleb Song. Evaluation guide and results summary |
| `local_demo.py`, `demo/session.py`, `demo/ui.py`, `RUN_DEMO.md`, `reproduce.py` | Felix Zhan. Gradio interface, streamed answers, evidence inspection, session reset, side-by-side replay, the setup and rehearsal guide and the one-command reproduction script |
| `README.md` | Zeno Chen; the demo and reproduction sections and guide links added by Felix Zhan |
| `demo/storage_unit.json` | Conversation `ctl-013` from Caleb's controlled dataset, packaged as the demo's bundled history |
| `demo_video.mp4` | Recording of the browser demo, first added by Caleb Song |

## Integration notes

* Integration added the `retrieval`, `eval` and `demo` optional dependency
  groups and the `evaluation` package to `pyproject.toml`, the evaluation
  dependencies to `requirements.txt` and extra `.gitignore` entries.
* Zeno's backend and cache code, profiling and validation scripts, sink and
  profile results and `tests/test_cache.py` are functionally unchanged from his
  repository. For the final version, comments and docstrings across the code were
  edited to describe what the code does rather than who owned it, and the team's
  internal handoff notes were removed or condensed into `docs/`.
* The shared Python namespace `streaming_backend` is kept so the retrieval and
  selection modules import the backend without path changes.

## External methods, models and data

* StreamingLLM attention sinks and cache policy: G. Xiao, Y. Tian, B. Chen,
  S. Han and M. Lewis, "Efficient streaming language models with attention
  sinks," ICLR 2024. `README.md` describes how the eviction and position
  handling relate to the authors' `evict_for_space` and `pos_shift`.
  `scripts/validate_sinks.py` is a port of `examples/eval_long_ppl.py` from
  https://github.com/mit-han-lab/streaming-llm.
* Reciprocal rank fusion: G. V. Cormack, C. L. A. Clarke and S. Buettcher,
  SIGIR 2009.
* Generator: Llama-3.2-3B-Instruct, loaded from the
  `unsloth/Llama-3.2-3B-Instruct` mirror at a pinned revision (see
  `demo/session.py`). Use is subject to Meta's Llama 3.2 license.
* Embeddings: `sentence-transformers/all-MiniLM-L6-v2` at a pinned revision.
* LoCoMo: A. Maharana et al., "Evaluating very long-term conversational
  memory of LLM agents," ACL 2024. Source:
  https://github.com/snap-research/locomo (CC BY-NC 4.0).
  `scripts/prepare_locomo.py` downloads a pinned revision; the data itself is
  not stored in this repository.
* PG-19: J. W. Rae et al., ICLR 2020. `scripts/validate_sinks.py` and
  `scripts/profile_memory.py` download the test books (`emozilla/pg19-test`)
  at run time.

No open-source license has been assigned to this repository.
