"""Paired, conversation-clustered bootstrap confidence intervals. Torch-free, NumPy only.

Primary: resample *conversations* with replacement (questions sharing a history are not
independent), then take every paired question inside each drawn conversation. Sensitivity:
resample questions. Deltas are always computed on questions where BOTH conditions completed
(status ok) - paired completion coverage is reported with every estimate. Empty strata give no CI.
With fewer than two clusters a clustered CI is undefined and is reported as None.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

Row = Dict[str, Any]


def metric_value(row: Row, metric: str) -> Optional[float]:
    v = row
    for part in metric.split("."):
        if not isinstance(v, dict) or part not in v:
            return None
        v = v[part]
    if v is None:
        return None
    return float(v)


def _index(rows: Sequence[Row], condition: str, metric: str, where: Optional[Callable[[Row], bool]]):
    out = {}
    for r in rows:
        if r["condition_id"] != condition or r["status"] != "ok" or (where and not where(r)):
            continue
        v = metric_value(r, metric)
        if v is not None:
            out[(r["dataset"], r["conversation_id"], r["question_id"])] = v
    return out


def _attempted(rows, condition, where):
    return {(r["dataset"], r["conversation_id"], r["question_id"]) for r in rows
            if r["condition_id"] == condition and (where is None or where(r))}


def _boot(values_by_cluster: Dict[str, List[float]], n: int, seed: int, cluster: bool):
    rng = np.random.default_rng(seed)
    if cluster:
        keys = sorted(values_by_cluster)
        if len(keys) < 2:
            return None
        arrs = [np.asarray(values_by_cluster[k]) for k in keys]
        sums = np.array([a.sum() for a in arrs])
        cnts = np.array([len(a) for a in arrs])
        idx = rng.integers(0, len(keys), size=(n, len(keys)))
        stats = sums[idx].sum(1) / cnts[idx].sum(1)
    else:
        allv = np.concatenate([np.asarray(v) for v in values_by_cluster.values()])
        if len(allv) < 2:
            return None
        idx = rng.integers(0, len(allv), size=(n, len(allv)))
        stats = allv[idx].mean(1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_mean(rows: Sequence[Row], condition: str, metric: str, *, where=None, n: int = 2000,
                   seed: int = 0, cluster: bool = True) -> Dict[str, Any]:
    vals = _index(rows, condition, metric, where)
    attempted = len(_attempted(rows, condition, where))
    by: Dict[str, List[float]] = defaultdict(list)
    for (ds, conv, _), v in vals.items():
        by[f"{ds}:{conv}"].append(v)
    res = {"condition": condition, "metric": metric, "n": len(vals), "attempted": attempted,
           "clusters": len(by), "mean": None, "median": None, "ci95": None,
           "resampling": "conversation" if cluster else "question"}
    if vals:
        arr = np.array(list(vals.values()))
        res["mean"], res["median"] = float(arr.mean()), float(np.median(arr))
        res["ci95"] = _boot(by, n, seed, cluster)
    return res


def paired_delta(rows: Sequence[Row], cond_a: str, cond_b: str, metric: str, *, where=None, n: int = 2000,
                 seed: int = 0, cluster: bool = True) -> Dict[str, Any]:
    """mean(metric[b] - metric[a]) over questions where both completed, with a paired bootstrap CI."""
    a, b = _index(rows, cond_a, metric, where), _index(rows, cond_b, metric, where)
    common = sorted(set(a) & set(b))
    attempted = len(_attempted(rows, cond_a, where) | _attempted(rows, cond_b, where))
    by: Dict[str, List[float]] = defaultdict(list)
    for k in common:
        by[f"{k[0]}:{k[1]}"].append(b[k] - a[k])
    res = {"a": cond_a, "b": cond_b, "metric": metric, "n_paired": len(common), "attempted_union": attempted,
           "paired_coverage": (len(common) / attempted) if attempted else None, "clusters": len(by),
           "delta": None, "ci95": None, "resampling": "conversation" if cluster else "question"}
    if common:
        res["delta"] = float(np.mean([b[k] - a[k] for k in common]))
        res["ci95"] = _boot(by, n, seed, cluster)
    return res
