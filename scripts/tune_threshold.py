"""Dev-only threshold tuning (PRD FR6). Writes every grid result and a FROZEN config.

    source .env.local.sh
    python scripts/tune_threshold.py --config configs/benchmark.yaml --datasets locomo \
        --output-dir $RCM_RESULTS_DIR/tuning            # add --tiny for an offline plumbing run

Runs the production selector at E=tuning.budget for every grid point on the DEV split only, plus
streaming_only_E0 for reference, then applies the predeclared rule from the config:
  maximize the equal-weight mean of old and recent primary score per dataset, averaged over
  datasets with equal weight; within 0.005 -> higher unanswerable abstention -> lower actual
  evidence tokens -> smaller tau (gate off counts as tau = -inf, i.e. "smaller" is preferred last).
Empty strata are dropped from the mean and reported. The frozen config gets provisional=false.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402

from evaluation.conditions import Condition  # noqa: E402
from evaluation.config import expand_path, load_config, stable_hash  # noqa: E402
from evaluation.datasets import check_disjoint_splits, file_sha256, load_dataset  # noqa: E402
from evaluation.runner import BenchmarkRunner, RunSpec, read_rows, resolve_duplicates  # noqa: E402
from evaluation.runtime import load_runtime  # noqa: E402
from streaming_backend.selection import SelectionConfig  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def grid_conditions(base: SelectionConfig, tune: dict):
    out = [Condition("streaming_only_E0", "none", "main", budget=0)]
    for tau in tune["gate_tau_grid"]:
        for st in tune["semantic_threshold_grid"]:
            sel = replace(base, name="tune", gate_tau=tau, semantic_threshold=st, provisional=True)
            cid = f"tune_tau{'off' if tau is None else tau}_sem{st}_E{tune['budget']}"
            out.append(Condition(cid, "retrieval", "tuning", tune["budget"], "hybrid", sel.to_dict()))
    return out


def score_grid(rows, conds):
    """Per (dataset, condition): old, recent, unanswerable means, evidence tokens, objective."""
    rows, _ = resolve_duplicates(rows)
    res = {}
    for c in conds:
        for ds in sorted({r["dataset"] for r in rows}):
            rs = [r for r in rows if r["condition_id"] == c.condition_id and r["dataset"] == ds and r["status"] == "ok"]
            m = {}
            for s in ("old", "recent"):
                v = [r["primary_score"] for r in rs if r["stratum"] == s]
                m[s] = float(np.mean(v)) if v else None
                m[f"n_{s}"] = len(v)
            u = [r["primary_score"] for r in rs if not r["answerable"]]
            m["unanswerable"] = float(np.mean(u)) if u else None
            m["n_unanswerable"] = len(u)
            m["evidence_tokens"] = float(np.mean([r["stats"]["evidence_tokens"] for r in rs])) if rs else None
            parts = [m[s] for s in ("old", "recent") if m[s] is not None]
            m["objective"] = float(np.mean(parts)) if parts else None
            m["objective_note"] = "" if len(parts) == 2 else "empty stratum dropped: fallback rule"
            res[(ds, c.condition_id)] = m
    return res


def choose(grid, conds, datasets):
    cands = []
    for c in conds:
        if c.kind != "retrieval":
            continue
        per = [grid.get((ds, c.condition_id), {}) for ds in datasets]
        obj = [p["objective"] for p in per if p.get("objective") is not None]
        if not obj:
            continue
        un = [p["unanswerable"] for p in per if p.get("unanswerable") is not None]
        ev = [p["evidence_tokens"] for p in per if p.get("evidence_tokens") is not None]
        tau = c.selection["gate_tau"]
        cands.append({"condition_id": c.condition_id, "selection": c.selection, "objective": float(np.mean(obj)),
                      "unanswerable": float(np.mean(un)) if un else 0.0, "evidence_tokens": float(np.mean(ev)) if ev else 0.0,
                      "tau_sort": -1e9 if tau is None else tau})
    if not cands:
        raise RuntimeError("no grid point produced a score")
    best = max(c["objective"] for c in cands)
    tied = [c for c in cands if c["objective"] >= best - 0.005]
    tied.sort(key=lambda c: (-c["unanswerable"], c["evidence_tokens"], c["tau_sort"] if c["tau_sort"] > -1e9 else 1e9))
    return tied[0], cands


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--datasets", default="locomo")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--frozen-config", default=os.path.join(ROOT, "configs/benchmark_frozen.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="pilot only; a frozen config from a limited run is labeled")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--capacity", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.capacity:
        cfg["backend"]["capacity"] = args.capacity
    if args.max_new_tokens:
        cfg["backend"]["max_new_tokens"] = args.max_new_tokens
    base = SelectionConfig.from_dict(cfg["selection"])
    conds = grid_conditions(base, cfg["tuning"])
    backend, encoder, _, model_id = load_runtime(cfg, tiny=args.tiny)
    all_rows, data_info = [], {}
    datasets = args.datasets.split(",")
    for name in datasets:
        path = expand_path(cfg["datasets"][name]["path"])
        path = path if os.path.isabs(path) else os.path.join(ROOT, path)
        ds = load_dataset(path)
        check_disjoint_splits(ds)
        qs = ds.select("dev", args.limit)
        if any(q.split != "dev" for q in qs):
            raise RuntimeError("tuning must only see dev questions")
        data_info[name] = {"path": path, "sha256": file_sha256(path), "dev_conversations": sorted({q.conversation_id for q in qs}),
                           "n_dev_questions": len(qs)}
        spec = RunSpec(f"tune-{name}-{stable_hash(cfg)[:8]}", ds.dataset, path, data_info[name]["sha256"], cfg,
                       stable_hash(cfg), model_id, "dev", args.limit)
        out = os.path.join(args.output_dir, name)
        runner = BenchmarkRunner(spec, ds, conds, out, backend=backend, encoder=encoder, resume=args.resume)
        runner.run(qs, warmup=cfg["warmup_questions"])
        all_rows += read_rows(runner.rows_path)
    grid = score_grid(all_rows, conds)
    chosen, cands = choose(grid, conds, [ (load_dataset(data_info[n]["path"]).dataset) for n in datasets])
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "tuning_grid.json"), "w") as f:
        json.dump({"grid": {f"{k[0]}|{k[1]}": v for k, v in grid.items()}, "candidates": cands, "chosen": chosen,
                   "rule": cfg["tuning"]["rule"], "data": data_info}, f, indent=1)
    frozen = copy.deepcopy(cfg)
    sel = dict(chosen["selection"], name="production", provisional=False)
    frozen["selection"] = sel
    frozen["frozen"] = {"date": datetime.date.today().isoformat(), "from_grid_point": chosen["condition_id"],
                        "tuning_output": os.path.abspath(args.output_dir), "data": data_info, "model_id": model_id,
                        "limited_pilot_tuning": args.limit is not None, "tiny_model": args.tiny,
                        "note": "dev-only tuning; do not edit after test runs start"}
    import yaml
    with open(args.frozen_config, "w") as f:
        yaml.safe_dump(frozen, f, sort_keys=False)
    print("chosen", chosen["condition_id"], "objective", round(chosen["objective"], 4), "->", args.frozen_config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
