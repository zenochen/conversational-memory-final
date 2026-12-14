# Budgeted Retrieval for Long-Term Conversational Memory

MIT 6.5940 final project, Fall 2026. Felix Zhan, Zeno Chen, Heyi Li, Caleb Song.

A chat model with a fixed-size cache forgets old messages. We keep the cache small (StreamingLLM,
2,048 tokens), store every message in a searchable archive, and insert retrieved messages as temporary
evidence for one answer at a time. Every evidence token pushes a token of recent conversation out of
the cache, so we measure what retrieval gains on old facts and what it costs on recent ones.

**Final report:** [`report.pdf`](report.pdf)

**Demo video (47 s):** [`demo_video.mp4`](demo_video.mp4) shows the browser interface answering a question about an
evicted message with retrieval off and on.

## Main result

Controlled test set, 200 questions, Llama-3.2-3B-Instruct, up to 256 evidence tokens (% correct):

| | Old facts (evicted) | Recent facts | Unanswerable (abstains) |
|---|---|---|---|
| Cache only | 0.0 | 90.0 | 95.0 |
| Retrieval, always insert | 85.8 | 57.5 | 87.5 |
| Retrieval with relevance gate | 76.7 | 85.0 | 97.5 |
| Full history | 59.2 | 72.5 | 95.0 |

The LoCoMo results, ablations, and costs are in [`docs/RESULTS.md`](docs/RESULTS.md).

## Where things are

| Part | By | Code | Details |
|---|---|---|---|
| Streaming cache, chat backend, UI adapter, profiling | Zeno Chen | `streaming_backend/`: `cache.py`, `attention.py`, `backend.py`, `chat_format.py`, `records.py`, `adapter.py` | [`docs/STREAMING_BACKEND.md`](docs/STREAMING_BACKEND.md) |
| Message archive, BM25 + embedding search, rank fusion | Heyi Li | `streaming_backend/`: `archive.py`, `embeddings.py`, `bm25.py`, `fusion.py`, `retrieval.py` | [`docs/RETRIEVAL.md`](docs/RETRIEVAL.md) |
| Evidence selection and gate, datasets, benchmark | Caleb Song | `streaming_backend/`: `selection.py`, `selection_pipeline.py`; `evaluation/`, `configs/` | [`docs/EVALUATION.md`](docs/EVALUATION.md) |
| Browser demo: streamed answers, evidence inspection, side-by-side replay | Felix Zhan | `local_demo.py`, `demo/` | [`RUN_DEMO.md`](RUN_DEMO.md) |

## Setup

Needs Python 3.9+ and a Mac with Apple silicon or an NVIDIA GPU. The model (6.4 GB) downloads on first use.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python -m pytest tests -q        # all tests, under a minute, no language model needed
python scripts/smoke_test.py     # end to end on the real model: a fact is evicted, then retrieved
python scripts/chat_demo.py --capacity 512    # chat in the terminal and watch messages get evicted
```

To run the browser demo (Python 3.11 or 3.12, NVIDIA GPU by default; add `--device mps` on a Mac):

```bash
pip install -e ".[demo]"         # adds Gradio
python local_demo.py --prepare    # once, while online: download the pinned model and encoder
python local_demo.py              # then open http://127.0.0.1:7860
```

[`RUN_DEMO.md`](RUN_DEMO.md) covers GPU memory, running on a remote GPU through SSH port forwarding,
and a walkthrough of the storage-unit example.

## Reproduce the results

One script runs the experiments and regenerates the results (after `pip install -r requirements.txt`):

```bash
python reproduce.py              # quick check, about a minute on a CPU, offline: the tests, then the whole
                                 # benchmark pipeline and the demo check on a tiny random model (not results)
python reproduce.py --full       # the real experiments on a GPU; rerun the same command to resume
python reproduce.py --dry-run    # list the commands without running them
```

`--full` fetches LoCoMo and the model, regenerates the controlled set, runs both test sets with the frozen
configuration, analyzes them, and repeats the attention-sink check and both memory/latency profiles. We
estimate about 15 hours on one V100, mostly the LoCoMo test set (from the pilot's 1.2 s per answer).
Outputs go to `runs/full/`. The script never overwrites `results/` or `configs/`, and it ends by listing
which new file to compare with which committed one. Add `--retune` to repeat the threshold tuning on LoCoMo
dev, for comparison only. The reported runs used parallel shards on MIT SuperCloud instead
(`scripts/supercloud.sbatch`, see [`docs/EVALUATION.md`](docs/EVALUATION.md)).

## Where the report's numbers come from

| Numbers | Files | Made by |
|---|---|---|
| Controlled set (Table 1) | `results/supercloud/analysis_controlled/` | `scripts/run_benchmark.py`, `scripts/analyze_results.py` |
| LoCoMo, latency, error analysis | `results/supercloud/analysis/` | same |
| Attention-sink check (perplexity 180.87 / 10.57 / 10.33) | `results/step1_sinks/` | `scripts/validate_sinks.py` |
| Cache size; 15.54 vs 1.95 tokens/s | `results/profile/` | `scripts/profile_memory.py` |
| 22.87 vs 13.49 tokens/s with grouped attention | `results/profile/grouped_attention/` | `scripts/profile_memory.py --configs ...` |

The exact commands are in each part's doc above.

Who wrote what, and the methods, models and data the project builds on: [`ATTRIBUTION.md`](ATTRIBUTION.md).
