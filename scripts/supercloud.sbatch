#!/bin/bash
# MIT SuperCloud job for the benchmark. One job (or array task) = one V100 = one backend.
# Submit from the repo root on a login node. Pick the stage with MODE (default: pilot):
#
#   sbatch --export=ALL,MODE=pilot       scripts/supercloud.sbatch   # Gate C: bounded conditions, 12 dev Qs
#   sbatch --export=ALL,MODE=pilot_full  scripts/supercloud.sbatch   # Gate C: full-history reference, same Qs
#   sbatch --export=ALL,MODE=demo        scripts/supercloud.sbatch   # Gate C: planted-fact demo on the synthetic fixture
#   sbatch --export=ALL,MODE=tune        scripts/supercloud.sbatch   # Gate D: writes configs/benchmark_frozen.yaml
#   sbatch --export=ALL,MODE=test --array=0-7 scripts/supercloud.sbatch   # Gate E: 8 LoCoMo test shards
#   sbatch --export=ALL,MODE=controlled_dev scripts/supercloud.sbatch     # controlled set: dev check (50 Qs)
#   sbatch --export=ALL,MODE=controlled_test --array=0-3 scripts/supercloud.sbatch   # controlled test, 4 shards
#
# Compute nodes have no internet: models must already be in $HF_HOME (see docs/CALEB_HANDOFF.md).
#SBATCH --job-name=rcm
#SBATCH --gres=gpu:volta:1
#SBATCH -c 20                        # SuperCloud gives 20 cores (and their RAM share) per V100
#SBATCH --time=24:00:00              # re-size from audit_pilot.py's estimate after the pilot
#SBATCH --output=logs/%x_%j_%a.out

cd "$SLURM_SUBMIT_DIR"
MODE="${MODE:-pilot}"

# --- environment ------------------------------------------------------------------------------
# System profile and module scripts reference unset variables (e.g. LC_BYOBU), so load them before `set -u`.
source /etc/profile
module load "${RCM_MODULE:-anaconda/Python-ML-2025a}"   # check `module avail anaconda`; it must provide torch with CUDA
set -euo pipefail
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi   # optional; else uses `pip install --user` packages
python -c "import transformers, sentence_transformers" || { echo "missing deps: pip install --user transformers==4.52.4 sentence-transformers==4.1.0"; exit 2; }
export RCM_EXTERNAL_ROOT="${RCM_EXTERNAL_ROOT:-$HOME/rcm_store}"
export RCM_ALLOW_NON_VOLUME=1
source scripts/env_setup.example.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_TF=0 USE_JAX=0 TF_CPP_MIN_LOG_LEVEL=3        # the module ships TensorFlow; keep transformers from importing it
export RCM_DTYPE="${RCM_DTYPE:-float16}"               # V100 (sm70) has no native bf16
mkdir -p logs

echo "mode=$MODE host=$(hostname) dtype=$RCM_DTYPE start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

PILOT_SEL=(--dataset locomo --split dev --conversations conv-48 --per-category 2 --question-ids q0189,q0190)
BOUNDED=streaming_only_E0,bm25_baseline_E128,bm25_baseline_E256,bm25_baseline_E512,embedding_baseline_E128,embedding_baseline_E256,embedding_baseline_E512,hybrid_baseline_E128,hybrid_baseline_E256,hybrid_baseline_E512,hybrid_production_E128,hybrid_production_E256,hybrid_production_E512,oracle_source_E256
OUT="$RCM_RESULTS_DIR/supercloud"

case "$MODE" in
  pilot)
    python -u scripts/run_benchmark.py --config configs/benchmark.yaml "${PILOT_SEL[@]}" \
      --conditions "$BOUNDED" --output-dir "$OUT/pilot/locomo_bounded" --resume
    python scripts/audit_pilot.py --input-dir "$OUT/pilot/locomo_bounded" --output "$OUT/pilot/audit_bounded.json"
    ;;
  pilot_full)
    python -u scripts/run_benchmark.py --config configs/benchmark.yaml "${PILOT_SEL[@]}" \
      --conditions full_history --output-dir "$OUT/pilot/locomo_full" --resume
    python scripts/audit_pilot.py --input-dir "$OUT/pilot/locomo_full" --output "$OUT/pilot/audit_full.json"
    ;;
  demo)
    # Gate C planted-fact demonstration on the SYNTHETIC fixture (old/paraphrase/correction/recent/unanswerable).
    # Never report these numbers as benchmark results; output files are tagged _FIXTURE.
    python -u scripts/run_benchmark.py --config configs/benchmark_frozen.yaml \
      --dataset "$RCM_DATA_DIR/controlled_fixture_pilot.json" --split dev \
      --output-dir "$OUT/pilot/controlled_demo" --resume
    python scripts/audit_pilot.py --input-dir "$OUT/pilot/controlled_demo" --output "$OUT/pilot/audit_demo.json"
    ;;
  tune)
    python -u scripts/tune_threshold.py --config configs/benchmark.yaml --datasets locomo \
      --output-dir "$OUT/tuning" --resume
    ;;
  test)
    [ -f configs/benchmark_frozen.yaml ] || { echo "run MODE=tune first (no configs/benchmark_frozen.yaml)"; exit 2; }
    python -u scripts/run_benchmark.py --config configs/benchmark_frozen.yaml --dataset locomo --split test \
      --shard-index "${SLURM_ARRAY_TASK_ID:?use --array=0-7}" --shard-count 8 \
      --output-dir "$OUT/test" --resume
    # after every shard finishes:
    #   python scripts/analyze_results.py --input-dir $OUT/test --output-dir $OUT/analysis
    ;;
  controlled_dev)
    # Real-model check of the generated controlled set before its test run (dev is not used for tuning:
    # the frozen thresholds were tuned on LoCoMo dev only). Audit: strata should match the design.
    python -u scripts/run_benchmark.py --config configs/benchmark_frozen.yaml \
      --dataset "$RCM_DATA_DIR/controlled/controlled_v1.json" --split dev \
      --output-dir "$OUT/controlled_dev" --resume
    python scripts/audit_pilot.py --input-dir "$OUT/controlled_dev" --output "$OUT/controlled_dev/audit.json"
    ;;
  controlled_test)
    python -u scripts/run_benchmark.py --config configs/benchmark_frozen.yaml \
      --dataset "$RCM_DATA_DIR/controlled/controlled_v1.json" --split test \
      --shard-index "${SLURM_ARRAY_TASK_ID:?use --array=0-3}" --shard-count 4 \
      --output-dir "$OUT/controlled_test" --resume
    # after every shard finishes:
    #   python scripts/analyze_results.py --input-dir $OUT/controlled_test --output-dir $OUT/analysis_controlled
    ;;
  *) echo "unknown MODE=$MODE"; exit 2 ;;
esac
echo "end=$(date)"
