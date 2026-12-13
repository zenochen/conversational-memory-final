"""Audit a pilot run (Gate C) and estimate the full benchmark's inference count and time.

    python scripts/audit_pilot.py --input-dir $RCM_RESULTS_DIR/pilot/locomo --output $RCM_RESULTS_DIR/pilot/audit_locomo.json

Checks every completed row for: budget compliance (stats.evidence_tokens <= E), estimated cost ==
actual cost, no future leakage (evidence source_id < history cutoff), nonzero retrieval time for
retrieval conditions, no evidence for E=0 / full history. The runner itself already asserted cache /
coverage / transcript / archive restoration after every answer (it aborts on drift). Reports
accuracy/F1, recall, latency and memory per condition, and a measured-throughput runtime estimate.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.runner import merge_results  # noqa: E402


def med(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 2) if v else None


def mean(v):
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), 4) if v else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--full-questions", type=int, default=1551, help="test questions in the full run (LoCoMo test: 1551)")
    ap.add_argument("--full-conversations", type=int, default=8)
    ap.add_argument("--dev-questions", type=int, default=435)
    ap.add_argument("--tuning-grid", type=int, default=5)
    args = ap.parse_args(argv)
    rows, rep = merge_results(args.input_dir)
    checks = defaultdict(int)
    problems = []
    per = defaultdict(list)
    for r in rows:
        per[r["condition_id"]].append(r)
        if r["status"] != "ok":
            continue
        s, cid = r["stats"], r["condition_id"]
        checks["ok_rows"] += 1
        if r["budget"] and r["condition"]["kind"] in ("retrieval", "oracle", "order"):
            checks["budgeted_rows"] += 1
            if s["evidence_tokens"] <= r["budget"]:
                checks["budget_ok"] += 1
            else:
                problems.append(f"budget violation {cid} {r['question_id']}: {s['evidence_tokens']} > {r['budget']}")
        if r.get("trace"):
            checks["traced_rows"] += 1
            if r["trace"]["estimated_cost"] == s["evidence_tokens"]:
                checks["estimate_exact"] += 1
            if s["retrieval_ms"] > 0:
                checks["retrieval_ms_positive"] += 1
        if any(e["source_id"] >= r["history_messages"] for e in r["evidence"]):
            problems.append(f"future leakage {cid} {r['question_id']}")
        else:
            checks["no_leakage"] += 1
        if r["condition"]["kind"] in ("none", "full_history") and r["evidence"]:
            problems.append(f"evidence inserted without retrieval: {cid} {r['question_id']}")

    table = {}
    for cid, rs in sorted(per.items()):
        ok = [r for r in rs if r["status"] == "ok"]
        st = [r["stats"] for r in ok]
        ans = [r for r in ok if r["answerable"]]
        table[cid] = {
            "attempted": len(rs), "ok": len(ok), "failed": sum(r["status"] == "failed" for r in rs),
            "skipped": sum(r["status"] == "skipped" for r in rs),
            "failure_codes": sorted({r["failure_code"] for r in rs if r.get("failure_code")}),
            "answerable_f1": mean([r["f1"] for r in ans]), "answerable_contains": mean([float(r["contains_answer"]) for r in ans]),
            "old_f1": mean([r["f1"] for r in ans if r["stratum"] == "old"]),
            "recent_f1": mean([r["f1"] for r in ans if r["stratum"] == "recent"]),
            "n_old": sum(r["stratum"] == "old" for r in ans), "n_recent": sum(r["stratum"] == "recent" for r in ans),
            "n_other_strata": sum(r["stratum"] not in ("old", "recent") for r in ans),
            "unanswerable_abstention": mean([float(r["abstained"]) for r in ok if not r["answerable"]]),
            "recall_top20_all": mean([r["recall_candidates_all"]["recall"] for r in ans]),
            "recall_inserted_all": mean([r["recall_selected_all"]["recall"] for r in ans]),
            "evidence_tokens_median": med([s["evidence_tokens"] for s in st]),
            "displaced_tokens_median": med([s["displaced_tokens"] for s in st]),
            "retrieval_ms_median": med([s["retrieval_ms"] for s in st]),
            "prefill_ms_median": med([s["prefill_ms"] for s in st]),
            "ttft_ms_median": med([s["ttft_ms"] for s in st]),
            "decode_ms_median": med([s["decode_ms"] for s in st]),
            "answer_tokens_median": med([s["answer_tokens"] for s in st]),
            "tokens_per_s_median": med([s["tokens_per_s"] for s in st]),
            "peak_gpu_mem_mb_max": max([s["peak_gpu_mem_mb"] or 0 for s in st], default=None),
            "cache_mb_median": med([s["cache_mb"] for s in st]),
            "answer_wall_s_mean": mean([(s["ttft_ms"] + s["decode_ms"]) / 1000 for s in st]),
        }

    # ---- runtime estimate from measured per-answer time
    t = {cid: v["answer_wall_s_mean"] for cid, v in table.items() if v["answer_wall_s_mean"]}
    bounded = [v for k, v in t.items() if k != "full_history"]
    per_answer = float(np.mean(bounded)) if bounded else None
    full_hist = t.get("full_history")
    feed_s = mean([r["history_feed_s"] for r in rows])
    n_q, n_conv = args.full_questions, args.full_conversations
    est = None
    if per_answer:
        main_answers = 13 * n_q
        ref_answers = 3 * n_q  # oracle x3 (answerable only in practice)
        abl_answers = 5 * n_q
        tune_answers = (args.tuning_grid + 1) * args.dev_questions
        est = {
            "measured_mean_bounded_answer_s": round(per_answer, 2),
            "measured_mean_full_history_answer_s": round(full_hist, 2) if full_hist else None,
            "measured_history_feed_s_per_conversation": feed_s,
            "answers": {"main_matrix": main_answers, "oracle_refs": ref_answers, "full_history": n_q,
                        "ablations_E256": abl_answers, "dev_tuning": tune_answers},
            "hours": {
                "main_matrix": round(main_answers * per_answer / 3600, 1),
                "oracle_refs": round(ref_answers * per_answer / 3600, 1),
                "full_history": round(n_q * (full_hist or per_answer) / 3600, 1),
                "ablations_E256": round(abl_answers * per_answer / 3600, 1),
                "dev_tuning": round(tune_answers * per_answer / 3600, 1),
                "history_feeding": round(((feed_s or 0) * 2 * (n_conv + 2)) / 3600, 2),
            },
            "note": "Single-device sequential estimate from this machine's pilot; scales with answer length "
                    "(greedy, cap 128) and hardware. Re-measure on the cluster GPU before sizing jobs.",
        }
        est["hours"]["total"] = round(sum(est["hours"].values()), 1)
    out = {"merge_report": rep, "checks": dict(checks), "problems": problems, "per_condition": table, "estimate": est}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({"checks": dict(checks), "problems": problems[:10], "estimate": est}, indent=1, default=str))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
