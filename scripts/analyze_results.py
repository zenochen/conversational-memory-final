"""Merge shard results (with duplicate/conflict/manifest checks) and write figures + CSVs.

    python scripts/analyze_results.py --input-dir results/test --output-dir results/analysis
Several --input-dir values may be given (e.g. one per dataset); each is merged separately.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.plots import analyze  # noqa: E402
from evaluation.runner import ManifestMismatch, merge_results  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", action="append", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)
    rows, reports = [], []
    for d in args.input_dir:
        try:
            r, rep = merge_results(d)
        except ManifestMismatch as e:
            print(f"rejecting {d}: {e}", file=sys.stderr)
            return 2
        if not rep["complete"] and not args.allow_incomplete:
            print(f"{d} is incomplete ({rep['rows']}/{rep['expected_rows']} rows, missing shards "
                  f"{rep['shards_missing']}); pass --allow-incomplete to analyze anyway", file=sys.stderr)
            return 2
        rows += r
        reports.append(dict(rep, input_dir=d))
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "merged_rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    with open(os.path.join(args.output_dir, "merge_report.json"), "w") as f:
        json.dump(reports, f, indent=1, default=str)
    paths = analyze(rows, args.output_dir, n_boot=args.bootstrap, seed=args.seed)
    print(f"{len(rows)} rows -> {len(paths)} files in {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
