"""Post-hoc sensitivity checks on merged results (no inference).

    python scripts/sensitivity.py --results $RCM_RESULTS_DIR/supercloud \
        --controlled-data $RCM_DATA_DIR/controlled/controlled_v1.json --output $RCM_RESULTS_DIR/supercloud/sensitivity.json

1. Question-level vs conversation-clustered paired bootstrap for the headline deltas (both datasets).
2. Controlled-set strict score: the primary contains-answer metric, except an answerable row is NOT credited if
   the model also abstained or also states the superseded (correction) / relative's (distractor) value.
   This is a sensitivity analysis only; the primary metric is unchanged (PRD section 6).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluation.metrics import contains_answer  # noqa: E402
from evaluation.statistics import paired_delta  # noqa: E402

PAIRS = [("streaming_only_E0", "hybrid_production_E256"), ("hybrid_baseline_E256", "hybrid_production_E256"),
         ("hybrid_production_E256", "ablate_gate_off_E256"), ("hybrid_production_E256", "ablate_dedup_off_E256")]
STRATA = ["all", "old", "recent", "unanswerable"]
CONTROLLED_CATS = ["old", "paraphrase", "distractor", "repeated", "correction", "recent", "unanswerable"]


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def deltas(rows, metric="primary_score"):
    out = []
    for a, b in PAIRS:
        for s in STRATA:
            where = None if s == "all" else (lambda r, s=s: r["stratum"] == s)
            c = paired_delta(rows, a, b, metric, where=where, cluster=True)
            q = paired_delta(rows, a, b, metric, where=where, cluster=False)
            out.append({"a": a, "b": b, "stratum": s, "n_paired": c["n_paired"], "delta_b_minus_a": c["delta"],
                        "ci_conversation": c["ci95"], "ci_question": q["ci95"]})
    return out


def strict_controlled(rows, questions):
    def strict(r):
        if not r["answerable"]:
            return r["primary_score"]
        if r["primary_score"] != 1 or r.get("abstained"):
            return 0.0
        raw = questions[(r["conversation_id"], r["question_id"])].get("raw", {})
        wrong = raw.get("superseded_answers") or raw.get("distractor_answers")
        return 0.0 if wrong and contains_answer(r["prediction"] or "", wrong) else 1.0

    by = collections.defaultdict(list)
    flags = collections.Counter()
    for r in rows:
        v = strict(r)
        by[(r["condition_id"], r["category"])].append(v)
        if r["answerable"] and r["primary_score"] == 1 and v == 0:
            flags["abstained" if r.get("abstained") else "also_wrong_value"] += 1
    table = {}
    for (c, k), v in sorted(by.items()):
        table.setdefault(c, {})[k] = {"n": len(v), "strict": sum(v) / len(v)}
    rows_s = [dict(r, strict_score=strict(r)) for r in rows]
    return table, dict(flags), deltas(rows_s, metric="strict_score")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="dir holding analysis/ and analysis_controlled/")
    ap.add_argument("--controlled-data", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    ok = lambda rs: [r for r in rs if r["status"] == "ok"]
    loc = ok(load(os.path.join(a.results, "analysis/merged_rows.jsonl")))
    ctl = ok(load(os.path.join(a.results, "analysis_controlled/merged_rows.jsonl")))
    with open(a.controlled_data) as f:
        qs = {(q["conversation_id"], q["question_id"]): q for q in json.load(f)["questions"]}
    table, flags, sdeltas = strict_controlled(ctl, qs)
    res = {"locomo_deltas": deltas(loc), "controlled_deltas": deltas(ctl),
           "controlled_strict": {"by_condition_category": table, "credited_rows_rejected": flags,
                                 "deltas": sdeltas}}
    with open(a.output, "w") as f:
        json.dump(res, f, indent=1)
    for name in ("locomo_deltas", "controlled_deltas"):
        print("==", name)
        for d in res[name]:
            print(f"  {d['b']} - {d['a']} {d['stratum']:12s} n={d['n_paired']} d={d['delta_b_minus_a']:+.3f} "
                  f"conv{d['ci_conversation']} q{d['ci_question']}")
    print("== controlled strict: rejected credited rows", flags)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
