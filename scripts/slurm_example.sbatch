#!/bin/bash
# EXAMPLE ONLY - never submitted automatically. Partition/account/time/GPU type are placeholders:
# check your cluster's rules (e.g. MIT SuperCloud LLsub/sbatch conventions) and authorization first.
# One array task = one shard = one GPU = one backend. Shards split the test conversations.
#SBATCH --job-name=rcm-bench
#SBATCH --array=0-7                 # 8 LoCoMo test conversations -> 8 shards
#SBATCH --gres=gpu:1                # <placeholder: GPU type/count>
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=<HH:MM:SS>           # size from scripts/audit_pilot.py estimates on THIS hardware
#SBATCH --output=logs/%x_%A_%a.out
##SBATCH --partition=<placeholder>
##SBATCH --account=<placeholder>

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export RCM_EXTERNAL_ROOT=<path with space for models + caches>   # e.g. a scratch/project filesystem
export RCM_ALLOW_NON_VOLUME=1
source scripts/env_setup.example.sh
source .venv/bin/activate

# Models must already be in $HF_HOME (compute nodes often have no internet): pre-download on a login node with
#   hf download unsloth/Llama-3.2-3B-Instruct --include "*.json" "*.safetensors"
#   hf download sentence-transformers/all-MiniLM-L6-v2
export HF_HUB_OFFLINE=1

python scripts/run_benchmark.py --config configs/benchmark_frozen.yaml --dataset locomo --split test \
  --shard-index "$SLURM_ARRAY_TASK_ID" --shard-count 8 \
  --output-dir "$RCM_RESULTS_DIR/test" --resume
# After all shards: python scripts/analyze_results.py --input-dir $RCM_RESULTS_DIR/test --output-dir $RCM_RESULTS_DIR/analysis
