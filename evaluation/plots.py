"""Figures and tables from saved result rows only (no inference). Each figure has a CSV next to it.

    analyze(rows, out_dir, n_boot=2000, seed=0) -> list of written paths

Strata: "old" and "recent" are the primary estimates; partial / mixed / unknown are reported in
the CSVs but never folded into old/recent. Datasets are always reported separately, since token F1
(LoCoMo) and contains-answer accuracy (controlled) are different metrics.
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence

import numpy as np

from .statistics import bootstrap_mean, paired_delta

Row = Dict[str, Any]
METHODS = [("bm25_baseline", "BM25 + baseline"), ("embedding_baseline", "Embeddings + baseline"),
           ("hybrid_baseline", "Hybrid RRF + baseline"), ("hybrid_production", "Hybrid + production selection")]
E0 = "streaming_only_E0"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> str:
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys or ["empty"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})
    return path


def _ok(rows, **eq) -> List[Row]:
    return [r for r in rows if r["status"] == "ok" and all(r.get(k) == v for k, v in eq.items())]


def _budgets(rows) -> List[int]:
    return sorted({r["budget"] for r in rows if r.get("budget")})


def _q(vals, p):
    return float(np.percentile(vals, p)) if len(vals) else None


def incremental_displacement(rows: Sequence[Row]) -> Dict[tuple, float]:
    """(dataset, conv, qid, condition) -> displaced_tokens(cond) - displaced_tokens(E0), same question."""
    e0 = {(r["dataset"], r["conversation_id"], r["question_id"]): r["stats"]["displaced_tokens"]
          for r in rows if r["condition_id"] == E0 and r["status"] == "ok"}
    out = {}
    for r in rows:
        k = (r["dataset"], r["conversation_id"], r["question_id"])
        if r["status"] == "ok" and k in e0 and r["stats"]:
            out[k + (r["condition_id"],)] = r["stats"]["displaced_tokens"] - e0[k]
    return out


def analyze(rows: Sequence[Row], out_dir: str, n_boot: int = 2000, seed: int = 0) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    plt = _plt()
    written: List[str] = []
    datasets = sorted({r["dataset"] for r in rows})
    budgets = _budgets(rows)
    conds = sorted({r["condition_id"] for r in rows})
    boot = dict(n=n_boot, seed=seed)

    # ---- 0. completion coverage
    cov = []
    for ds in datasets:
        for c in conds:
            st = Counter(r["status"] for r in rows if r["dataset"] == ds and r["condition_id"] == c)
            codes = Counter(r["failure_code"] for r in rows if r["dataset"] == ds and r["condition_id"] == c and r.get("failure_code"))
            cov.append({"dataset": ds, "condition": c, "ok": st["ok"], "failed": st["failed"], "skipped": st["skipped"],
                        "failure_codes": dict(codes), "is_fixture": any(r.get("is_fixture") for r in rows if r["dataset"] == ds)})
    written.append(_write_csv(os.path.join(out_dir, "completion.csv"), cov))

    for ds in datasets:
        R = [r for r in rows if r["dataset"] == ds]
        tag = ds + ("_FIXTURE" if any(r.get("is_fixture") for r in R) else "")

        # ---- 1. old / recent performance vs E, per method, with E0 baseline and paired deltas
        fig1, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        t1 = []
        for ax, stratum in zip(axes, ("old", "recent")):
            where = (lambda s: (lambda r: r["stratum"] == s))(stratum)
            base = bootstrap_mean(R, E0, "primary_score", where=where, **boot)
            for prefix, label in METHODS:
                xs, ys, lo, hi, ns = [0], [base["mean"]], [], [], [base["n"]]
                lo.append(base["ci95"][0] if base["ci95"] else np.nan)
                hi.append(base["ci95"][1] if base["ci95"] else np.nan)
                for e in budgets:
                    cid = f"{prefix}_E{e}"
                    m = bootstrap_mean(R, cid, "primary_score", where=where, **boot)
                    d = paired_delta(R, E0, cid, "primary_score", where=where, **boot)
                    t1.append({"dataset": ds, "stratum": stratum, "method": prefix, "budget": e, **_flat(m, "m_"),
                               **_flat(d, "vsE0_")})
                    if m["mean"] is not None:
                        xs.append(e); ys.append(m["mean"]); ns.append(m["n"])
                        lo.append(m["ci95"][0] if m["ci95"] else np.nan); hi.append(m["ci95"][1] if m["ci95"] else np.nan)
                if len(xs) > 1 and ys[0] is not None:
                    ys_a = np.array(ys, dtype=float)
                    ax.errorbar(xs, ys_a, yerr=[ys_a - np.array(lo), np.array(hi) - ys_a], marker="o", capsize=3, label=label)
            t1.append({"dataset": ds, "stratum": stratum, "method": "streaming_only", "budget": 0, **_flat(base, "m_")})
            ax.set_title(f"{stratum} facts (n at E=0: {base['n']})")
            ax.set_xlabel("evidence budget E (tokens)")
        axes[0].set_ylabel("primary score (" + ("token F1" if ds == "locomo" else "accuracy") + ")")
        axes[0].legend(fontsize=7)
        fig1.suptitle(f"{tag}: answer performance vs E (95% cluster-bootstrap CIs)")
        written += _save(fig1, out_dir, f"fig1_perf_vs_budget_{tag}")
        written.append(_write_csv(os.path.join(out_dir, f"fig1_perf_vs_budget_{tag}.csv"), t1))

        # ---- 2. trade-off: old-fact recovery vs incremental displacement
        inc = incremental_displacement(R)
        t2 = []
        fig2, ax = plt.subplots(figsize=(6, 4.5))
        for c in sorted({r["condition_id"] for r in R}):
            old = _ok(R, condition_id=c, stratum="old")
            if not old:
                continue
            vals = [inc.get((r["dataset"], r["conversation_id"], r["question_id"], c)) for r in R
                    if r["condition_id"] == c and r["status"] == "ok"]
            vals = [v for v in vals if v is not None]
            m = bootstrap_mean(R, c, "primary_score", where=lambda r: r["stratum"] == "old", **boot)
            t2.append({"dataset": ds, "condition": c, "old_score": m["mean"], "old_n": m["n"],
                       "mean_incremental_displacement": float(np.mean(vals)) if vals else None,
                       "mean_actual_evidence_tokens": float(np.mean([r["stats"]["evidence_tokens"] for r in _ok(R, condition_id=c)]))})
            if vals and m["mean"] is not None:
                ref = c.startswith(("full_history", "oracle"))
                ax.scatter(np.mean(vals), m["mean"], marker="*" if ref else "o", s=80 if ref else 30)
                ax.annotate(c + (" (reference)" if ref else ""), (np.mean(vals), m["mean"]), fontsize=6)
        ax.set_xlabel("incremental displaced history tokens vs E=0 (same question)")
        ax.set_ylabel("old-fact score")
        ax.set_title(f"{tag}: recovery vs displacement")
        written += _save(fig2, out_dir, f"fig2_tradeoff_{tag}")
        written.append(_write_csv(os.path.join(out_dir, f"fig2_tradeoff_{tag}.csv"), t2))

        # ---- 3. recall@20 before packing vs after, with loss reasons for gold chunks
        t3 = []
        for prefix, _ in METHODS:
            for e in budgets:
                rs = [r for r in _ok(R, condition_id=f"{prefix}_E{e}") if r["answerable"] and r["gold_msg_ids"]]
                if not rs:
                    continue
                loss = Counter()
                for r in rs:
                    gold = set(r["gold_msg_ids"])
                    for rej in (r.get("trace") or {}).get("rejected", []):
                        if rej["source_id"] in gold:
                            loss[rej["reason"]] += 1
                pre = [r["recall_candidates_eligible"]["recall"] for r in rs if r["recall_candidates_eligible"]["recall"] is not None]
                post = [r["recall_selected_eligible"]["recall"] for r in rs if r["recall_selected_eligible"]["recall"] is not None]
                t3.append({"dataset": ds, "method": prefix, "budget": e, "n": len(rs),
                           "n_with_eligible_gold": len(pre),
                           "recall_at_20_eligible": float(np.mean(pre)) if pre else None,
                           "recall_inserted_eligible": float(np.mean(post)) if post else None,
                           "recall_at_20_all": float(np.mean([r["recall_candidates_all"]["recall"] for r in rs])),
                           "recall_inserted_all": float(np.mean([r["recall_selected_all"]["recall"] for r in rs])),
                           "any_hit_inserted": float(np.mean([bool(r["recall_selected_all"]["any_hit"]) for r in rs])),
                           "all_hit_inserted": float(np.mean([bool(r["recall_selected_all"]["all_hit"]) for r in rs])),
                           "gold_chunk_losses": dict(loss)})
        if t3:
            fig3, ax = plt.subplots(figsize=(8, 4))
            labels = [f"{t['method'].split('_')[0]}{'*' if 'production' in t['method'] else ''}\nE{t['budget']}" for t in t3]
            x = np.arange(len(t3))
            ax.bar(x - 0.2, [t["recall_at_20_eligible"] or 0 for t in t3], 0.4, label="top-20 candidates")
            ax.bar(x + 0.2, [t["recall_inserted_eligible"] or 0 for t in t3], 0.4, label="inserted evidence")
            ax.set_xticks(x, labels, fontsize=6)
            ax.set_ylabel("gold-source recall (eligible sources)")
            ax.set_title(f"{tag}: recall before vs after packing (* = production)")
            ax.legend(fontsize=7)
            written += _save(fig3, out_dir, f"fig3_recall_{tag}")
        written.append(_write_csv(os.path.join(out_dir, f"fig3_recall_{tag}.csv"), t3))

        # ---- 4. latency by condition; evidence tokens vs TTFT
        t4 = []
        for c in sorted({r["condition_id"] for r in R}):
            rs = _ok(R, condition_id=c)
            if not rs:
                continue
            row = {"dataset": ds, "condition": c, "n": len(rs)}
            for f in ("retrieval_ms", "prefill_ms", "ttft_ms", "decode_ms", "tokens_per_s", "evidence_tokens",
                      "peak_gpu_mem_mb", "cache_mb"):
                v = [r["stats"][f] for r in rs if r["stats"].get(f) is not None]
                row[f + "_median"] = _q(v, 50)
                row[f + "_p90"] = _q(v, 90) if len(v) >= 10 else None
            t4.append(row)
        if t4:
            fig4, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
            x = np.arange(len(t4))
            a1.bar(x, [t["retrieval_ms_median"] or 0 for t in t4], label="retrieval (median)")
            a1.bar(x, [t["prefill_ms_median"] or 0 for t in t4], bottom=[t["retrieval_ms_median"] or 0 for t in t4],
                   label="prefill (median)")
            a1.set_xticks(x, [t["condition"] for t in t4], rotation=90, fontsize=5)
            a1.set_ylabel("ms"); a1.legend(fontsize=7); a1.set_title("TTFT = retrieval + prefill")
            pts = [(r["stats"]["evidence_tokens"], r["stats"]["ttft_ms"]) for r in R if r["status"] == "ok" and r["stats"]]
            if pts:
                a2.scatter(*zip(*pts), s=6, alpha=0.5)
            a2.set_xlabel("actual evidence tokens"); a2.set_ylabel("TTFT (ms)")
            fig4.suptitle(f"{tag}: latency")
            written += _save(fig4, out_dir, f"fig4_latency_{tag}")
        written.append(_write_csv(os.path.join(out_dir, f"fig4_latency_{tag}.csv"), t4))

        # ---- 5. ablations: paired deltas vs the full selector at E=256
        t5 = []
        full = "hybrid_production_E256"
        for c in [c for c in sorted({r["condition_id"] for r in R}) if c.startswith(("ablate_", "order_"))] + ["hybrid_baseline_E256"]:
            for label, where in [("all", None), ("old", lambda r: r["stratum"] == "old"),
                                 ("recent", lambda r: r["stratum"] == "recent"),
                                 ("unanswerable", lambda r: not r["answerable"])] + \
                                [(f"category={k}", (lambda k: lambda r: r["category"] == k)(k))
                                 for k in sorted({r["category"] for r in R})]:
                d = paired_delta(R, full, c, "primary_score", where=where, **boot)
                if d["n_paired"]:
                    t5.append({"dataset": ds, "variant": c, "subset": label, **_flat(d, "")})
        written.append(_write_csv(os.path.join(out_dir, f"table5_ablations_{tag}.csv"), t5))

        # ---- 6. failure attribution and examples (deterministic, not cherry-picked)
        t6 = []
        for c in sorted({r["condition_id"] for r in R}):
            cnt = Counter(r.get("failure_attribution") for r in _ok(R, condition_id=c, stratum="old"))
            if cnt:
                t6.append({"dataset": ds, "condition": c, **{str(k): v for k, v in sorted(cnt.items(), key=str)}})
        written.append(_write_csv(os.path.join(out_dir, f"table6_failure_attribution_{tag}.csv"), t6))
        examples = []
        for cat_pred in (lambda r: r["category"] == "correction", lambda r: not r["answerable"]):
            rs = sorted([r for r in _ok(R, condition_id=full) if cat_pred(r)],
                        key=lambda r: (r["conversation_id"], r["question_id"]))
            for ok_flag in (True, False):
                for r in [r for r in rs if r.get("correct_binary") == ok_flag][:3]:
                    examples.append({k: r.get(k) for k in ("conversation_id", "question_id", "category", "question",
                                                           "gold_answers", "prediction", "correct_binary", "stratum",
                                                           "evidence", "failure_attribution")})
        with open(os.path.join(out_dir, f"examples_{tag}.json"), "w") as f:
            json.dump({"rule": "first 3 successes and 3 failures per type by (conversation, question) id, condition "
                               + full, "examples": examples}, f, indent=1, default=str)
        written.append(os.path.join(out_dir, f"examples_{tag}.json"))

        # ---- 7. reference-condition table
        t7 = []
        refs = [E0, "full_history"] + [f"{p}_E{e}" for e in budgets for p in ("oracle_source", "hybrid_baseline", "hybrid_production")]
        for c in refs:
            for label, where in [("all", None), ("old", lambda r: r["stratum"] == "old"),
                                 ("recent", lambda r: r["stratum"] == "recent"), ("unanswerable", lambda r: not r["answerable"])]:
                m = bootstrap_mean(R, c, "primary_score", where=where, **boot)
                if m["attempted"]:
                    t7.append({"dataset": ds, "condition": c, "subset": label, **_flat(m, "")})
        written.append(_write_csv(os.path.join(out_dir, f"table7_references_{tag}.csv"), t7))
    return written


def _flat(d: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if k == "ci95":
            out[prefix + "ci_lo"] = v[0] if v else None
            out[prefix + "ci_hi"] = v[1] if v else None
        else:
            out[prefix + k] = v
    return out


def _save(fig, out_dir: str, name: str) -> List[str]:
    p = os.path.join(out_dir, name + ".png")
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return [p]
