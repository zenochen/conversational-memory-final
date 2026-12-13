# Results: budgeted evidence selection for a streaming-cache chat model

Caleb, 2026-11-30. Every number here comes from saved rows. Paths are relative to `$RCM_RESULTS_DIR/supercloud/`
(Caleb's copy: `/Volumes/BackupDrive/reliable-conversational-memory/results/supercloud/`). Setup, gates and
reproduction commands are in [CALEB_HANDOFF.md](CALEB_HANDOFF.md).

## Summary

- **Retrieval recovers evicted facts.** On LoCoMo, every retrieval method beats the streaming cache alone on old (evicted) facts by +0.07 to +0.12 F1. Hybrid retrieval at a 512-token budget matches sending the full history (0.160 vs 0.159) with a 224 MB cache instead of 2.8 GB. On the controlled set, retrieval takes old facts from 0.00 to 0.92–0.96.
- **Inserting evidence unconditionally hurts everything else.** It roughly halves recent-fact performance (LoCoMo 0.226 → 0.101; controlled 0.90 → 0.57) and makes the model stop abstaining (LoCoMo 0.84 → 0.40).
- **The selector's query gate recovers most of that, at a cost on old facts.** On the controlled set at E=256 it improves on the plain hybrid baseline by recent +0.275 [0.10, 0.45] and abstention +0.10 [0.025, 0.20]. It loses old facts −0.092 [−0.150, −0.042], mostly paraphrased questions. On LoCoMo the same trade is much smaller (unanswerable +0.034, old −0.003), because the gate blocks insertion for only 9–18% of unanswerable and recent questions there.
- **Deduplication has no measurable benefit** on either dataset: LoCoMo 0.000 exactly; controlled +0.010 [0.000, 0.025] in favour of turning it *off*.
- **The ceiling is retrieval plus the 3B generator, not the budget.** Gold recall@20 is 0.69 on LoCoMo, and even oracle evidence reaches only 0.24 F1 on old facts there.

## Setup

| | |
|---|---|
| Model | Llama-3.2-3B-Instruct (unsloth, pinned revision), fp16, greedy, answer cap 128 tokens |
| Cache | StreamingLLM, capacity C = 2,048 tokens: 4 sink tokens plus an 86-token pinned system prompt |
| Retrieval | archive of evicted chunks; BM25, MiniLM embeddings, or hybrid (RRF); top-20 candidates packed into evidence budget E ∈ {128, 256, 512} |
| Selector ("production") | hybrid retrieval, then a query-level cosine gate (insert nothing unless some candidate's cosine > tau = 0.5), then exact/semantic (0.92)/containment dedup, then time order |
| Tuning | tau and the semantic threshold chosen on LoCoMo dev only (Gate D); frozen in `configs/benchmark_frozen.yaml` (config hash `fcee79a1eb8ff4df`) before any test run |
| Hardware | MIT SuperCloud, 1× V100 32 GB per shard |
| Statistics | paired bootstrap, 2,000 replicates, resampling conversations (primary); question-level resampling as a sensitivity check |

**Strata** are measured, not labelled: a question is *old* if its gold messages were evicted from the cache before the question, and *recent* if they were still resident.

**Conditions** (22 in total):
- **E0:** streaming cache only, no retrieval.
- **Baselines:** BM25, embedding and hybrid at each budget, with no gate and no dedup.
- **Production selector** at each budget.
- **References:**
  - full history (uncapped cache);
  - oracle (the gold source messages themselves).
- **Ablations at E=256:**
  - gate off;
  - dedup off;
  - exact-only dedup;
  - candidate-level gate;
  - retrieval-rank order.

### Datasets

| | LoCoMo (test) | Controlled (test) |
|---|---|---|
| Source | official LoCoMo, pinned revision; split frozen by conversation (2 dev / 8 test) | generated (`evaluation/controlled.py`, seed 0, sha256 `86910b72…`) |
| Conversations / questions | 8 / 1,551 | 40 / 200 (dev: 10 / 50) |
| Length | 14k–27k tokens | 9.6k–15.6k tokens |
| Strata | old 1,060, recent 91, unanswerable 358 (adversarial) | old 120 (24 each of old, paraphrase, distractor, repeated, correction), recent 40, unanswerable 40 |
| Metric | token F1; abstention rate for unanswerable | answer contained in the reply (token-boundary match); abstention rate |

The controlled set was built because no other one existed. It plants facts at exact token positions:
- **Old facts** are at least 3,000 tokens from the end, so they have been evicted.
- **Recent facts** are within the last 1,500 tokens, so they are still in the cache.
- **Uniqueness:** each answer string appears only in its gold messages.

The measured strata matched the design for all 250 questions.

**Completion:**
- LoCoMo: 34,122 rows.
- Controlled: 4,400 test rows plus 1,100 dev rows.
- 0 failures. The only skips are by design: oracle conditions on unanswerable questions, and the order ablation where the selector inserted nothing.

## LoCoMo

F1, or the abstention rate for the unanswerable column (`analysis/table7_references_locomo.csv`, `analysis/fig1_perf_vs_budget_locomo.csv`):

| Condition | old (1,060) | recent (91) | unanswerable (358) | all (1,551) |
|---|---|---|---|---|
| streaming only (E0) | 0.035 | **0.226** | **0.841** | **0.234** |
| BM25 E256 | 0.127 | 0.099 | n/a | n/a |
| embedding E256 | 0.124 | 0.109 | n/a | n/a |
| hybrid baseline E128 / E256 / E512 | 0.109 / 0.145 / **0.160** | 0.125 / 0.101 / 0.085 | 0.447 / 0.402 / 0.332 | 0.187 / 0.200 / 0.194 |
| **production** E128 / E256 / E512 | 0.107 / 0.142 / 0.156 | 0.136 / 0.120 / 0.103 | 0.475 / 0.436 / 0.360 | 0.192 / 0.207 / 0.199 |
| full history | 0.159 | 0.222 | 0.304 | 0.196 |
| oracle E256 | 0.238 | 0.298 | n/a | n/a |

Paired differences at E=256 (`analysis/table5_ablations_locomo.csv`), with conversation-clustered 95% CIs:

| Comparison | old | recent | unanswerable | all |
|---|---|---|---|---|
| production − E0 | +0.107 [0.094, 0.118] | −0.106 [−0.160, −0.058] | −0.405 [−0.472, −0.343] | −0.027 [−0.041, −0.012] |
| production − hybrid baseline | −0.003 [−0.006, −0.001] | +0.019 [−0.000, 0.038] | +0.034 [0.016, 0.053] | +0.007 [0.003, 0.010] |
| gate off − production | +0.003 | −0.020 | −0.034 | −0.007 |
| dedup off − production | 0.000 | 0.000 | 0.000 | 0.000 |

What the LoCoMo numbers show:
- **Old facts:** more budget helps (fig. 1). Hybrid beats BM25 and embedding retrieval alone at every budget, and at E=512 it reaches full history.
- **Recent facts and abstention get worse as the budget grows.**
  - The added evidence displaces only a little resident context: on average 110 / 228 / 467 tokens at E = 128 / 256 / 512, out of 2,048 (fig. 2).
  - The oracle injects about 125 tokens of gold evidence and *raises* recent F1 (0.30 vs 0.23).
  - So most of the damage comes from irrelevant evidence distracting the model, not from the context it displaces.
- **The gate is only weakly selective on LoCoMo.** At tau = 0.5 it blocked insertion for 18% of recent, 9% of unanswerable and 4.5% of old questions, and it removed the gold chunk in 39 cases (`fig3_recall_locomo.csv`). Max-cosine on LoCoMo barely separates answerable from unanswerable questions, which was already seen in tuning. The selector's whole LoCoMo gain over the baseline comes from the gate; turning the gate off reproduces the baseline.
- **Dedup removed 2 chunks in the entire run,** so LoCoMo cannot test it.
- **Failure attribution for wrong old-fact answers** (production E256, `table6`):
  - 405 had gold evidence selected but the answer was still wrong (counted as possible generation failures);
  - 262 lost the gold chunk to the budget or gate;
  - 248 never retrieved it;
  - 83 got only part of the evidence.

  The pipeline ceiling is visible in the oracle: perfect evidence gives 0.24 F1 on old facts.

## Controlled set

Answer-contained rate, or the abstention rate for unanswerable, at E=256 (`analysis_controlled/`, per-category values from `merged_rows.jsonl`):

| Condition | old | paraphrase | distractor | repeated | correction | recent | unanswerable |
|---|---|---|---|---|---|---|---|
| n | 24 | 24 | 24 | 24 | 24 | 40 | 40 |
| streaming only (E0) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.90** | 0.95 |
| full history | 0.79 | 0.17 | 0.62 | 1.00 | 0.38 | 0.72 | 0.95 |
| hybrid baseline | **0.96** | **0.75** | **0.96** | **1.00** | **0.62** | 0.57 | 0.88 |
| **production** | 0.92 | 0.54 | 0.92 | 0.92 | 0.54 | 0.85 | **0.97** |
| production, dedup off | 0.92 | 0.54 | 0.92 | 0.92 | 0.62 | 0.85 | 0.97 |
| oracle | 0.96 | 0.83 | 1.00 | 1.00 | 0.96 | 1.00 | n/a |

How often production inserted any evidence: old 0.96, paraphrase 0.67, distractor 0.92, repeated 0.92, correction 0.96, recent 0.07 and unanswerable 0.47. The baseline inserts evidence 100% of the time.

Paired differences at E=256:

| Comparison | old (120) | recent (40) | unanswerable (40) | all (200) |
|---|---|---|---|---|
| production − E0 | +0.767 [0.692, 0.842] | −0.050 [−0.125, 0.000] | +0.025 [−0.050, 0.125] | +0.455 [0.405, 0.510] |
| production − hybrid baseline | −0.092 [−0.150, −0.042] | **+0.275 [0.100, 0.450]** | **+0.100 [0.025, 0.200]** | +0.020 [−0.030, 0.070] |
| gate off − production | +0.067 [0.025, 0.108] | −0.275 [−0.450, −0.100] | −0.125 [−0.250, −0.025] | −0.040 [−0.090, 0.010] |
| dedup off − production | +0.017 [0.000, 0.042] | 0.000 | 0.000 | +0.010 [0.000, 0.025] |

What the controlled numbers show:
- **Here the gate works as designed.** For recent questions the evidence is already in the cache, and the gate suppresses insertion 93% of the time, which keeps recent performance close to E0 (0.85 vs 0.90). The baseline inserts evidence regardless and drops to 0.57.
- **The cost of the gate is paraphrased questions.** Their wording avoids the planted statement's words, so their cosine falls below 0.5 for a third of them (−0.21 vs the baseline). On the equal-weight old/recent objective used for tuning, production scores 0.81 and the baseline 0.72. The overall difference is not significant.
- **Distractors are handled well** by every retrieval condition (0.92–1.00). Full history is worse (0.62), but not through confusion: all 9 of its misses are "I don't have that information", not the relative's value.
- **Repeated facts are easy for everyone,** so this set gives dedup nothing to fix. One retrieved copy of the fact is enough, and the duplicates did not crowd anything useful out of the budget.
- **Corrections are the open problem.** The oracle answers 0.96, but retrieval drops to 0.54–0.62 and full history to 0.38. When retrieval gets a correction wrong, it is almost always by returning the superseded value: 10 of 11 failures for production and 9 of 9 for the baseline. Ordering evidence by time does not fix this. The dedup-off gain is two correction questions: the update was selected either way, but a different neighbouring chunk changed the answer. That is noise, not a dedup effect.
- **Full history is not an upper bound.** It is beaten by bounded retrieval on every old-fact type except repeated (a tie). A 3B model given the whole 12k-token history often fails to find a single planted fact, and usually says it has no information. With about 250 tokens of retrieved evidence it finds the fact.

## Costs

Medians over all questions (`fig4_latency_*.csv`, `fig2_tradeoff_*.csv`):

| Condition | retrieval ms | TTFT ms | evidence tokens | cache MB | peak GPU MB |
|---|---|---|---|---|---|
| E0, LoCoMo | 0 | 32 | 0 | 224 | 9,386 |
| production E128 / E256 / E512, LoCoMo | 69 / 76 / 86 | 120 / 173 / 236 | 119 / 244 / 500 | 224 | 9,389 |
| hybrid baseline E256, LoCoMo | 59 | 155 | 245 | 224 | 9,400 |
| full history, LoCoMo | 0 | 129 | 0 | 2,773 (p90 2,994) | 12,209 |
| production E256, controlled | 52 | 111 | 237 | 224 | 7,976 |
| full history, controlled | 0 | 71 | 0 | 1,351 | 9,213 |

- **Retrieval latency:** retrieval costs 50–90 ms, and evidence prefill grows linearly with E. Production is slightly slower than the baseline because of the gate and dedup encoding (+17 ms at E256).
- **Full history's cost is memory, not latency.** Its TTFT is low because only the question is prefilled. Its cache, though, grows with the conversation: 12× larger on LoCoMo, with 2.8 GB more peak GPU memory.
- **Bounded conditions use a fixed 224 MB cache** regardless of conversation length.
- **Peak GPU memory** covers answer generation only. Archive construction and indexing are not included.

## Robustness checks

Produced by `scripts/sensitivity.py`; output in `sensitivity.json`.

- **Question-level vs conversation-level resampling.** LoCoMo test has only 8 conversations, so clustered CIs could be optimistic. Question-level CIs come out about the same width, sometimes wider; for example production − baseline on unanswerable is [0.011, 0.056] vs [0.016, 0.053]. Every sign and every exclusion of zero stated above survives.
- **Controlled scoring audit (PRD section 6).** Contains-answer gives credit to replies that hedge. For example, "I don't see any information about the plane you're taking… [mentions UA 883]" counts as correct, and so does "you said apartment 147, but later 150". As a sensitivity check only, a strict score refuses credit when the reply also abstains or also states the superseded or relative's value. That rejected 271 of 2,685 credited answers across all conditions: 187 hedged abstentions and 84 that also gave the wrong value.

  | Strict score, E=256 | old (5 types) | recent | unanswerable |
  |---|---|---|---|
  | hybrid baseline | 0.78 | 0.42 | 0.88 |
  | production | 0.69 | 0.85 | 0.97 |
  | oracle | 0.84 | 1.00 | n/a |

  Under the strict score, production beats the baseline overall: +0.055 [0.01, 0.10], with recent +0.425 [0.225, 0.600] and old −0.083 [−0.142, −0.041]. The primary metric is not changed. These strict figures are reported alongside it.

## Limitations

1. **LoCoMo has only 8 test conversations,** and its recent stratum has only 91 questions. Recent-fact claims rest mostly on the controlled set.
2. **The controlled set uses template filler,** which is repetitive and easier than real dialogue. Each category has n = 24, so per-category CIs are wide (about ±0.15).
3. **Tau was tuned on LoCoMo dev only,** where the gate barely separates question types. Tuning it on controlled dev, or on both datasets, could move the old/recent trade-off. That has not been done, to keep the test runs clean.
4. **One generator.** All results are for a single 3B model. Its low oracle F1 on LoCoMo (0.24) caps the absolute numbers, and the effects may differ for larger models.
5. **The two primary metrics differ** (F1 vs contains-answer). The datasets are reported separately and should not be compared directly.
6. **Failure attribution is source-level.** "Generation failure" means the gold *message* was in the evidence, not that the exact fact span was.
7. **The memory comparison is within one device and method only.** Zeno's conversation-length memory profile (`results/profile/`, Apple M4) is a separate, attributed result and was not reproduced on the V100.

## What this means for the system

- **Keep the gate.** It is the only part of the selector with a measurable effect, and it protects resident context and abstention, which unconditional retrieval damages badly.
- **The gate's weakness is paraphrase.** A query-level cosine gate cannot tell "nothing relevant" apart from "relevant but differently worded". Possible fixes are a lower tau with a re-ranker, or gating on BM25 and cosine together.
- **Dedup can be turned off by default.** Neither dataset showed a benefit, and it adds latency.
- **Corrections need recency-aware selection or prompting** (for example, marking or preferring the newer of two conflicting facts). Retrieval finds the update, but the model often answers with the stale value.

## Figures and tables

| PRD item | LoCoMo | Controlled |
|---|---|---|
| 1. Performance vs budget | `analysis/fig1_perf_vs_budget_locomo.{png,csv}` | `analysis_controlled/fig1_perf_vs_budget_controlled.{png,csv}` |
| 2. Old-fact recovery vs displacement | `analysis/fig2_tradeoff_locomo.{png,csv}` | `analysis_controlled/fig2_tradeoff_controlled.{png,csv}` |
| 3. Recall@20 vs post-packing recall | `analysis/fig3_recall_locomo.{png,csv}` | `analysis_controlled/fig3_recall_controlled.{png,csv}` |
| 4. Latency | `analysis/fig4_latency_locomo.{png,csv}` | `analysis_controlled/fig4_latency_controlled.{png,csv}` |
| 5. Ablations | `analysis/table5_ablations_locomo.csv` | `analysis_controlled/table5_ablations_controlled.csv` |
| 6. Failure attribution, examples | `analysis/table6_failure_attribution_locomo.csv`, `examples_locomo.json` | `analysis_controlled/table6_failure_attribution_controlled.csv`, `examples_controlled.json` |
| 7. References | `analysis/table7_references_locomo.csv` | `analysis_controlled/table7_references_controlled.csv` |
| Sensitivity | `sensitivity.json` | (same file) |

To regenerate everything from rows, without inference:

```
python scripts/analyze_results.py --input-dir $R/test --output-dir $R/analysis
python scripts/analyze_results.py --input-dir $R/controlled_test --output-dir $R/analysis_controlled
python scripts/sensitivity.py --results $R --controlled-data $RCM_DATA_DIR/controlled/controlled_v1.json --output $R/sensitivity.json
```
