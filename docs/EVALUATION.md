# Evaluation guide: evidence selection, datasets and benchmark runner

This guide covers the evidence selector, the two datasets, the metrics, the benchmark runner and the
commands that produced every reported number. Results and their interpretation are in
[RESULTS.md](RESULTS.md).

## Evidence selection

**`pack_greedy(candidates, budget_tokens, evidence_cost)`** (`streaming_backend/selection.py`) is the shared baseline packer and the three-argument `select` that `RetrievalPipeline` expects.
- It traverses candidates in rank order and calls `evidence_cost` on each *whole prospective list*. Over-budget records are skipped and later ones are still tried.
- E=0 or an empty candidate list returns `[]`. None means unlimited. Negative, bool and non-int budgets raise `ValueError`.
- No gate or dedup, no mutation, and returned records are copies.
- Every retrieval mode in the benchmark uses it.

**`SelectionConfig`** has independent switches:
- `gate_tau` (None = off) and `gate_mode`. `"query"` is primary and inserts nothing unless some candidate's cosine is *strictly greater* than tau. `"candidate"` is the labeled ablation.
- `exact_dedup`, `semantic_dedup` with `semantic_threshold`, and `containment_dedup`.

Presets: `BASELINE` (no gate, no dedup), `PRODUCTION` (frozen: tau 0.5, all dedup on, semantic 0.92; the demo default) and `PRODUCTION_PROVISIONAL` (tau 0.3; the pre-tuning starting point in `configs/benchmark.yaml`). A test keeps `PRODUCTION` equal to `configs/benchmark_frozen.yaml`.

**`select_evidence(question, candidates, E, cost, config, query_vector=, vector_of=)`** runs the gate, then dedup, then `pack_greedy`, and returns `(records, SelectionTrace)`.
- Cosine is computed from the normalized MiniLM vectors: one encoding of the question plus the archive's stored chunk vectors (`archive.get_embedding`).
- BM25 and RRF scores are never used as cosine and never modified.

**`QueryAwareRetriever(archive, config, mode=, backend=)`** (`streaming_backend/selection_pipeline.py`) is a drop-in `retriever(req)`.
- It reuses `archive.search` (BM25, embeddings, RRF and request filters, unchanged).
- It exposes `.archive`, `.last_trace` (reset at the start of each call) and `.on_trace` callbacks.
- Everything runs inside the backend-timed call, so `retrieval_ms` covers search, query encoding and selection.

**Strict budgets.** With `backend=`, packing uses `question_aware_cost`. It tokenizes the exact user turn the backend will insert (evidence block plus question, in the backend's presentation order) and subtracts the plain question turn. This is the same arithmetic as `AnswerStats.evidence_tokens`.
- The budget is also capped by the room left in the recent window.
- A question that cannot fit raises `QuestionDoesNotFit`, which is recorded and never truncated.
- Tests check `stats.evidence_tokens <= E` and estimate == actual.

**Deduplication rules** (conservative; uncertain cases keep both records). In every case the higher-ranked record is kept.
- **Exact:** same speaker and the same normalized text (NFKC, casefold, collapsed whitespace, edge punctuation stripped; digits and inner punctuation kept).
- **Semantic:** drops B (ranked lower) only if all of these hold: same speaker; cosine ≥ threshold; identical signatures for numbers, time and date words, negation words and capitalized entities; and B's content words are a subset of A's.
  - This keeps Tuesday vs Thursday, 4719 vs 4720, can vs can't, Alice vs Bob, and May vs June.
- **Containment:** B's normalized text is inside A's on token boundaries, from the same speaker.
- Different chunks of one source are never dropped just because they share a source.
- Every drop is in `trace.rejected` with its reason and the chunk that was kept.
- **Limitation:** this does not detect contradictions or paraphrases in general. It only avoids the known ways of losing information.

**Using the production selector.**

```python
from streaming_backend.backend import StreamingChatBackend
from streaming_backend.selection_pipeline import make_production_adapter

backend = StreamingChatBackend.from_pretrained(capacity=2048, chat_template_kwargs={"date_string": "20 Nov 2026"})
adapter = make_production_adapter(backend)          # loads MiniLM; frozen selector (tau 0.5), evidence_budget=256
for update in adapter.send("When is my dentist appointment?", use_retrieval=True):
    ...                                              # update.evidence / update.stats
adapter.replay(update.replay_id, use_retrieval=False)  # same question, StreamingLLM cache only
adapter.reset()                                      # also clears the archive (retriever.archive)
adapter.retriever.last_trace.to_dict()               # candidates, cosines, rejections and reasons
```

Pass `config=BASELINE` for the plain hybrid baseline. The archive callback is registered exactly once and existing messages are backfilled. `use_retrieval=False` never calls the retriever. When the gate blocks insertion, the answer uses resident context only and `update.evidence` is empty.

**Implementation notes.**
- Strata come from `backend.window_coverage()`, not `backend.evicted_ids()`.
- Residency is known only per source. Partial sources stay eligible, and chunks of a partially resident message may overlap context that is still in the cache. Chunk-level exclusion is not implemented.
- `stats.peak_gpu_mem_mb` is measured from after retrieval through generation. It does not include archive construction or the encoder.

## Datasets

**Schema v1** (`evaluation/datasets.py`):
- conversations: `role`, `text`, `timestamp`, `external_id`, `speaker`;
- questions: `question_id`, `gold_answers[]`, `gold_source_ids[]` (external IDs), `answerable`, `category`, `raw_category`, `split`, `history_cutoff` (exclusive; None = the full conversation), `raw`;
- an `audit` list.

`validate()` reports unknown, future or duplicate IDs and missing answers or gold sources. It never repairs anything.

**Controlled (generated).** `evaluation/controlled.py`, seed 0, `controlled-v1`. The design and seed were fixed before any real-model run on it, and nothing was changed after seeing results.
- 50 conversations (10 dev, 40 test), 9.6k–15.6k Llama tokens each (median 12.1k), measured with the benchmark tokenizer and chat template. 5 questions each: 50 dev and 200 test.
- Per conversation: 1 recent (planted in the last 250–1,500 tokens, so resident), 1 unanswerable (alternating *absent*: never mentioned, and *near-miss*: the user's own value is mentioned but the question asks about a relative's), and 3 of the 5 old types in rotation (30 each overall; 6 dev / 24 test): **old**, **paraphrase** (question avoids the statement's words), **distractor** (a relative's value for the same attribute planted alongside), **repeated** (stated 3 times: original, exact repeat, reworded; tests dedup), **correction** (early value updated later; both evicted; answer is the new value, the superseded value is in `raw`).
- Old-type gold facts are at least 3,000 tokens from the end (evicted at C=2,048). 8 unasked irrelevant facts per conversation. Filler is template chat with no digits, weekdays or months.
- Built-in checks, which fail generation rather than repair: placement by exact token count, and each answer appears in its gold messages and in no other message. `tests/test_controlled.py` covers structure, determinism and these checks.
- Known weakness: template filler is repetitive and easier than real dialogue; the set isolates mechanisms, LoCoMo shows real-world behaviour.
- Threshold tuning was LoCoMo-dev only (the frozen config predates this set), so the controlled dev split is used only as a pre-test sanity check (`MODE=controlled_dev`).
- Regenerate: `python scripts/generate_controlled.py --config configs/benchmark_frozen.yaml --output $RCM_DATA_DIR/controlled/controlled_v1.json` (sha256 must match `configs/controlled_manifest.json`).

Separately, `tests/fixtures/controlled_fixture.json` is a tiny **synthetic plumbing fixture** (`is_fixture: true`; every output file name is tagged `_FIXTURE`). It is used by tests and the pilot demonstration only. Never report its numbers.

**LoCoMo.**
- Source: `snap-research/locomo` at commit `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`, file `data/locomo10.json`, sha256 `79fa87e9…98ff4` (full value in `configs/locomo_manifest.json`).
- License: **CC BY-NC 4.0**, so the data is not committed to git.
- Contents: 10 conversations (369–689 turns) and 1,986 questions.
- Frozen split (`configs/locomo_split.json`): sorted IDs shuffled with seed 0, before any inference.
  - dev = conv-48 and conv-49: 435 questions.
  - test = the other 8 conversations: 1,551 questions (650 single-hop, 358 adversarial, 246 temporal, 224 multi-hop, 73 open-domain).

Conversion choices:
- Text is `"<speaker>: <text>"`, and a shared photo appends `[shares a photo: <blip_caption>]`.
- speaker_a maps to user and speaker_b to assistant.
- The timestamp is the session date and time.
- Summaries and observations are never indexed.
- Category 5 (adversarial) is **unanswerable**. Its evidence and adversarial answer are kept in `raw` only.
- Category-3 answers containing `;` get each part as an extra alias.
- Audit counts: 4 compound evidence strings split into valid IDs, 2 malformed IDs dropped (`"D"`, `"D:11:26"`), 3 IDs not found in the dialogue, and 5 answerable questions left with no gold source.

## Metrics (`evaluation/metrics.py`)

- **Normalization:** NFKC and lowercase; punctuation becomes a space except inside numbers (`3:30`, `12.5`, `1,000`); apostrophes are dropped; articles a, an and the are removed.
- **Controlled accuracy:** an alias appears as a contiguous token sequence in the prediction, so `12` does not match `123`. Known weakness: hedges and contradictions can still match; `scripts/sensitivity.py` reports a strict score that withholds that credit.
- **LoCoMo token F1:** max over aliases; this is the primary metric. EM is secondary, and so is `f1_multi_upstream_style` (category-1 sub-answer averaging).
  - Differences from upstream `task_eval/evaluation.py`: no Porter stemming; "and" and commas are not removed; `;` parts count as aliases (upstream uses only the first).
  - For binary rates, `correct_binary` means F1 ≥ 0.5.
- **Abstention:** a conservative phrase list ("I don't know", "not mentioned", "no information", "cannot determine", …).
  - A blank answer is **not** an abstention.
  - An abstention that still asserts the adversarial answer (F1 ≥ 0.5 against it) does not count.
  - The system prompt already says "If you do not know the answer, say that you do not know." It is used unchanged in every condition.
- **Strata** come from `window_coverage()` on the bounded pre-question cache. Precedence: unknown > unanswerable > old (all gold sources absent) > recent (all fully resident) > partial > mixed. Per-source coverage and gold positions are recorded in every row, including full-history rows.
- **Recall:** unique gold sources among the top-20 candidates and among inserted evidence, for all gold and for eligible gold (not fully resident). Any-hit and all-hit are also recorded. None means there is no annotation, which is not the same as zero.
- **Failure attribution** (wrong answerable old-fact questions only): archive_missing → retrieval_miss → selection_loss → partial_evidence → generation_failure_candidate. It is source-level only, so it is not a causal diagnosis.
- **Costs:** all `AnswerStats` fields are kept per row. Incremental displacement is `displaced(cond) − displaced(E=0)` for the same question (`plots.incremental_displacement`).
- **Statistics:** paired bootstrap with 2,000 seeded replicates. Conversation-cluster resampling is primary and question-level is a sensitivity check. There is no CI for empty strata, and no clustered CI with fewer than 2 clusters (LoCoMo dev has only 2, test has 8).

## Runner (`evaluation/runner.py`)

- The model loads once. The full-history backend (`capacity=None`) shares the same weights and is fed the same observed history. Its cache is freed between conversations.
- Each history prefix is fed once. Every question-condition then calls `backend.answer(..., commit=False)`.
- After each answer, the runner asserts that cache length, tags, coverage, transcript, next ID, eviction counter and archive size are unchanged. On drift it raises `StateDrift` and stops. A tiny-model test also checks K/V tensor equality.
- The E=0 and full-history conditions never call the retriever (tested by patching `archive.search`).
- The condition order rotates deterministically per question. The order ablation runs after its base condition and reuses the *same selected set* in rank order. If the rank-ordered block exceeds E, the row is skipped as `order_unmatched_budget`, and the token difference is logged.
- The oracle is source-level: gold-source chunks in source and chunk order, packed under the same strict budget, and never built from the answer string.
- Rows go to `rows_shardIIIofNNN.jsonl`, flushed after each row and keyed by `(run_id, dataset, conversation, question, condition)`.
- Failures are rows with `status` and `failure_code` (`oom`, `does_not_fit`, `question_does_not_fit`, `exception`, `budget_violation`, …). They are never scored.
- The manifest records config, data, model and question-set hashes. `--resume` refuses any mismatch.
- `merge_results` rejects mismatched shard manifests, rows from another config or model, and conflicting duplicates. It keeps the ok row when a failed row was retried.
- A test-split run with a provisional selection config is refused.

## Commands

`python reproduce.py --full` (repository root) runs the real-model steps below in order on one GPU,
and `python reproduce.py` runs the offline tiny-model check. These are the individual commands.

```bash
python -m pytest tests -q                                   # offline, about 20 s
# Offline check with the tiny random model and hashing encoder (plumbing only)
python scripts/run_benchmark.py --config configs/benchmark.yaml --dataset controlled_fixture --tiny \
    --capacity 512 --max-new-tokens 6 --output-dir /tmp/tiny_run
python scripts/analyze_results.py --input-dir /tmp/tiny_run --output-dir /tmp/tiny_analysis
python scripts/tune_threshold.py --config configs/benchmark.yaml --datasets controlled_fixture --tiny \
    --capacity 512 --max-new-tokens 6 --output-dir /tmp/tune --frozen-config /tmp/frozen.yaml
# Real models: caches and outputs on external storage
source .env.local.sh                                        # (copy the pattern from scripts/env_setup.example.sh)
python scripts/prepare_locomo.py                            # pinned fetch + checksum + conversion
python scripts/run_benchmark.py --config configs/benchmark.yaml --dataset locomo --split dev --dry-run
python scripts/generate_controlled.py --config configs/benchmark_frozen.yaml --output $RCM_DATA_DIR/controlled/controlled_v1.json
# MIT SuperCloud (produced every real-model result; submit from the repo root on a login node)
sbatch --export=ALL,MODE=pilot scripts/supercloud.sbatch              # also pilot_full, demo
sbatch --export=ALL,MODE=tune scripts/supercloud.sbatch               # writes configs/benchmark_frozen.yaml
sbatch --export=ALL,MODE=test --array=0-7 scripts/supercloud.sbatch
sbatch --export=ALL,MODE=controlled_dev scripts/supercloud.sbatch
sbatch --export=ALL,MODE=controlled_test --array=0-3 scripts/supercloud.sbatch
# Analysis (from saved rows, no inference; R=$RCM_RESULTS_DIR/supercloud)
python scripts/analyze_results.py --input-dir $R/test --output-dir $R/analysis
python scripts/analyze_results.py --input-dir $R/controlled_test --output-dir $R/analysis_controlled
python scripts/sensitivity.py --results $R --controlled-data $RCM_DATA_DIR/controlled/controlled_v1.json --output $R/sensitivity.json
```

**Storage.** `scripts/env_setup.example.sh` points `HF_HOME`, `HF_HUB_CACHE`, `HF_XET_CACHE`, `HF_DATASETS_CACHE`, `SENTENCE_TRANSFORMERS_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`, `PIP_CACHE_DIR`, `MPLCONFIGDIR` and `TMPDIR` at `$RCM_EXTERNAL_ROOT`.
- It refuses to continue if the volume is missing, unwritable or has less than 30 GB free.
- With `RCM_REQUIRE_EXTERNAL=1`, `evaluation.config.assert_external_storage()` refuses any real-model run whose caches are not on that root.
- Machine paths live only in the gitignored `.env.local.sh`.

**Cluster.** `scripts/supercloud.sbatch` is the MIT SuperCloud job used for every real-model run (V100, fp16 via `RCM_DTYPE`, offline Hugging Face cache, one backend per shard, sharded by conversation). It loads `anaconda/Python-ML-2025a` and uses `pip install --user` packages; models, data and results live under `RCM_EXTERNAL_ROOT=~/rcm_store`. Compute nodes have no internet access, so models must already be in `$HF_HOME`.

**Results in the repository.** `results/supercloud/` holds the analysis CSVs and figures, `sensitivity.json` and the pilot and controlled-dev audits (about 0.7 MB). Raw rows (`rows_*.jsonl`, `merged_rows.jsonl`) and the LoCoMo data are not in the repository, so recomputing summaries and bootstrap intervals needs the raw runs or a fresh benchmark run.

## Pilot run

Before tuning and testing, a pilot ran on SuperCloud (1× V100 32 GB, fp16, `MODE=pilot` and `pilot_full`) on 12 LoCoMo dev questions. Its audits are in `results/supercloud/audits/` (`audit_bounded.json`, `audit_full.json`).
- Bounded: 168 expected, 166 ok, 0 failed, 2 skipped (`oracle_source_E256` on the 2 adversarial questions, which have no gold sources). Budget compliant 154/154, estimate == actual cost 144/144, no leakage 166/166.
- Full history: 12/12 ok, 25,091 history tokens (cache 2.76 GB, peak GPU 12.2 GB, 2.8 s/answer).
- Bounded answers averaged 1.17 s, with peak GPU memory of 6.6 GB.
- n = 12 (10 answerable, 2 unanswerable), so its accuracy numbers are a smoke test, not results.

`scripts/audit_pilot.py` reports budget compliance, estimate == actual cost, leakage, retrieval timing, accuracy/F1, recall, latency, memory and an estimate of the full run's cost.

## Test runs

The test runs used the frozen config (`config_hash fcee79a1eb8ff4df`), 1× V100 per shard, fp16: LoCoMo test in 8 shards (34,122 rows) and the controlled test in 4 shards (4,400 rows). Every expected row is present and none failed. The only skips are by design: oracle conditions on unanswerable questions (`no_gold_sources`) and `order_given` where the production selector inserted nothing (`order_base_empty`). The analysis (`analyze_results.py`, 2,000 replicates, conversation-clustered) is in `results/supercloud/analysis/` and `analysis_controlled/`; [RESULTS.md](RESULTS.md) summarizes it.
