"""Benchmark configuration: load YAML/JSON, defaults, stable hash, external-storage guard."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Dict

from streaming_backend.selection import PRODUCTION_PROVISIONAL, SelectionConfig

DEFAULTS: Dict[str, Any] = {
    "model": {"name": "unsloth/Llama-3.2-3B-Instruct", "dtype": "auto", "device": None,
              "transformers_version": "4.52.4"},
    "backend": {"capacity": 2048, "max_new_tokens": 128, "prefill_chunk": 256,
                "pin_system_prompt": True, "chat_template_kwargs": {"date_string": "20 Nov 2026"},
                "system_prompt": None},
    "retrieval": {"encoder": "sentence-transformers/all-MiniLM-L6-v2", "encoder_device": "cpu",
                  "chunk_tokens": 50, "chunk_overlap": 10, "k": 20, "per_ranker_k": 20, "rrf_constant": 60},
    "selection": PRODUCTION_PROVISIONAL.to_dict(),
    "conditions": {"groups": ["main", "reference", "ablation"], "budgets": [128, 256, 512]},
    "datasets": {},
    "warmup_questions": 1,
    "seed": 0,
    "bootstrap": {"replicates": 2000, "seed": 0},
}


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        import yaml
        raw = yaml.safe_load(text) or {}
    else:
        raw = json.loads(text)
    cfg = _merge(DEFAULTS, raw)
    SelectionConfig.from_dict(cfg["selection"])  # validate early
    return cfg


def expand_path(p: str) -> str:
    return os.path.expanduser(os.path.expandvars(p))


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


CACHE_VARS = ("HF_HOME", "HF_HUB_CACHE", "SENTENCE_TRANSFORMERS_HOME", "TORCH_HOME", "TMPDIR")


def assert_external_storage() -> None:
    """With RCM_REQUIRE_EXTERNAL=1, refuse to run (and so to download) unless every cache variable is
    set and lives under RCM_EXTERNAL_ROOT. Call before loading any model or dataset."""
    if os.environ.get("RCM_REQUIRE_EXTERNAL") != "1":
        return
    root = os.environ.get("RCM_EXTERNAL_ROOT")
    if not root or not os.path.isdir(root):
        raise RuntimeError(f"RCM_EXTERNAL_ROOT {root!r} is not available; refusing to fall back to the internal disk")
    root = os.path.realpath(root)
    bad = {v: os.environ.get(v) for v in CACHE_VARS
           if not os.environ.get(v) or not os.path.realpath(os.environ[v]).startswith(root + os.sep)}
    if bad:
        raise RuntimeError(f"cache variables not on {root}: {bad}. Run `source .env.local.sh` first.")
