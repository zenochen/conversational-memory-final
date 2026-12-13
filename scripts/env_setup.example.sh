# Source this file (do not execute it) to keep every large download and cache on an external drive.
#
#   export RCM_EXTERNAL_ROOT=/Volumes/<YourDrive>/reliable-conversational-memory
#   source scripts/env_setup.example.sh
#
# Put the export in an untracked .env.local.sh (gitignored) so machine paths stay out of git:
#   echo 'export RCM_EXTERNAL_ROOT=/Volumes/<YourDrive>/reliable-conversational-memory' > .env.local.sh
#   echo 'source scripts/env_setup.example.sh' >> .env.local.sh
#   source .env.local.sh
#
# The script refuses to continue (return code 1) if the root is not on a mounted, writable volume
# with at least RCM_MIN_FREE_GB (default 30) free. It never falls back to the internal disk.

_rcm_fail() { echo "env_setup: $*" >&2; return 1; }

_rcm_setup() {
  [ -n "${RCM_EXTERNAL_ROOT:-}" ] || { _rcm_fail "set RCM_EXTERNAL_ROOT first"; return 1; }
  case "$RCM_EXTERNAL_ROOT" in
    /Volumes/*) ;;
    *) [ "${RCM_ALLOW_NON_VOLUME:-0}" = "1" ] || { _rcm_fail "RCM_EXTERNAL_ROOT must be under /Volumes/ (set RCM_ALLOW_NON_VOLUME=1 on Linux clusters)"; return 1; } ;;
  esac
  local vol
  vol=$(echo "$RCM_EXTERNAL_ROOT" | cut -d/ -f1-3)
  if [ "${RCM_ALLOW_NON_VOLUME:-0}" != "1" ]; then
    mount | grep -q " on $vol " || { _rcm_fail "$vol is not mounted"; return 1; }
  fi
  mkdir -p "$RCM_EXTERNAL_ROOT" 2>/dev/null || { _rcm_fail "cannot create $RCM_EXTERNAL_ROOT"; return 1; }
  [ -w "$RCM_EXTERNAL_ROOT" ] || { _rcm_fail "$RCM_EXTERNAL_ROOT is not writable"; return 1; }
  local free_gb
  free_gb=$(df -Pk "$RCM_EXTERNAL_ROOT" | awk 'NR==2 {print int($4/1048576)}')
  [ "$free_gb" -ge "${RCM_MIN_FREE_GB:-30}" ] || { _rcm_fail "only ${free_gb} GB free on $vol"; return 1; }

  local d
  for d in hf_home/hub hf_home/xet models datasets/hf cache/torch cache/pip cache/matplotlib cache/xdg tmp results; do
    mkdir -p "$RCM_EXTERNAL_ROOT/$d" || { _rcm_fail "cannot create $d"; return 1; }
  done
  export HF_HOME="$RCM_EXTERNAL_ROOT/hf_home"
  export HF_HUB_CACHE="$RCM_EXTERNAL_ROOT/hf_home/hub"
  export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
  export HF_XET_CACHE="$RCM_EXTERNAL_ROOT/hf_home/xet"
  export HF_DATASETS_CACHE="$RCM_EXTERNAL_ROOT/datasets/hf"
  export SENTENCE_TRANSFORMERS_HOME="$RCM_EXTERNAL_ROOT/models/sentence_transformers"
  export TORCH_HOME="$RCM_EXTERNAL_ROOT/cache/torch"
  export XDG_CACHE_HOME="$RCM_EXTERNAL_ROOT/cache/xdg"
  export PIP_CACHE_DIR="$RCM_EXTERNAL_ROOT/cache/pip"
  export MPLCONFIGDIR="$RCM_EXTERNAL_ROOT/cache/matplotlib"
  export TMPDIR="$RCM_EXTERNAL_ROOT/tmp"
  export RCM_DATA_DIR="$RCM_EXTERNAL_ROOT/datasets"
  export RCM_RESULTS_DIR="$RCM_EXTERNAL_ROOT/results"
  export RCM_REQUIRE_EXTERNAL=1
  export TOKENIZERS_PARALLELISM=false
  echo "env_setup: caches -> $RCM_EXTERNAL_ROOT (${free_gb} GB free)"
}

_rcm_setup
