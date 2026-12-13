"""Run the benchmark (or a pilot / shard of it). Cluster-neutral: one process = one device worker.

    source .env.local.sh                                   # real models: caches on the external drive
    python scripts/run_benchmark.py --config configs/benchmark.yaml --dataset locomo --split dev --dry-run
    python scripts/run_benchmark.py --config configs/benchmark.yaml --dataset locomo --split dev \
        --conversations conv-48 --per-category 2 --groups main,reference --output-dir $RCM_RESULTS_DIR/pilot
    python scripts/run_benchmark.py --config configs/benchmark.yaml --dataset controlled_fixture --tiny \
        --output-dir /tmp/tiny_run                        # offline plumbing run: random tiny model

Shards split by conversation (``--shard-index i --shard-count n``); merge with analyze_results.py.
Exit status: 0 = every expected row completed, 1 = some rows failed or are missing, 2 = usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from evaluation.conditions import all_conditions, filter_conditions  # noqa: E402
from evaluation.config import assert_external_storage, expand_path, load_config, stable_hash  # noqa: E402
from evaluation.datasets import check_disjoint_splits, file_sha256, load_dataset, validate  # noqa: E402
from evaluation.runner import BenchmarkRunner, RunSpec, plan_jobs  # noqa: E402
from streaming_backend.selection import SelectionConfig  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True, help="name under `datasets:` in the config, or a JSON path")
    ap.add_argument("--split", default="dev", help="dev | test | all")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--model", default=None, help="override model.name")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, help="auto|bfloat16|float16|float32 (V100: float16)")
    ap.add_argument("--groups", default=None, help="comma list of main,reference,ablation")
    ap.add_argument("--conditions", default=None, help="comma list of condition ids")
    ap.add_argument("--budgets", default=None, help="comma list, e.g. 128,256")
    ap.add_argument("--conversations", default=None, help="comma list of conversation ids")
    ap.add_argument("--per-category", type=int, default=None, help="first N questions per category (file order)")
    ap.add_argument("--question-ids", default=None, help="comma list of extra question ids to include (union)")
    ap.add_argument("--limit", type=int, default=None, help="first N selected questions (file order)")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--run-id", default=None, help="default: derived from config/data/selection hash")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="offline random tiny model + hashing encoder (plumbing only)")
    ap.add_argument("--capacity", type=int, default=None, help="override backend.capacity (tiny runs)")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--allow-provisional-on-test", action="store_true")
    return ap.parse_args(argv)


def select_questions(ds, args):
    qs = ds.select(args.split)
    if args.conversations:
        keep = set(args.conversations.split(","))
        qs = [q for q in qs if q.conversation_id in keep]
    extra = set(args.question_ids.split(",")) if args.question_ids else set()
    if args.per_category:
        seen = Counter()
        out = []
        for q in qs:
            if seen[q.category] < args.per_category:
                out.append(q)
                seen[q.category] += 1
            elif q.question_id in extra:
                out.append(q)
        qs = out
    elif extra:
        qs = [q for q in qs if q.question_id in extra]
    if args.limit is not None:
        qs = qs[:args.limit]
    return qs


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.model:
        cfg["model"]["name"] = args.model
    if args.device:
        cfg["model"]["device"] = args.device
    if args.dtype:
        cfg["model"]["dtype"] = args.dtype
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.capacity:
        cfg["backend"]["capacity"] = args.capacity
    if args.max_new_tokens:
        cfg["backend"]["max_new_tokens"] = args.max_new_tokens
    if args.tiny:
        cfg["model"]["name"] = "tiny-random-llama (evaluation.tiny)"
        cfg["retrieval"]["encoder"] = "hashing-encoder (evaluation.tiny)"
    if not args.tiny and not args.dry_run:
        assert_external_storage()

    entry = cfg["datasets"].get(args.dataset)
    path = expand_path(entry["path"]) if entry else args.dataset
    if entry is not None and entry.get("path") is None:
        print(f"dataset {args.dataset!r} has no path yet (not delivered)", file=sys.stderr)
        return 2
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    ds = load_dataset(path)
    problems = validate(ds)
    check_disjoint_splits(ds)
    sel = SelectionConfig.from_dict(cfg["selection"])
    if args.split == "test" and sel.provisional and not args.allow_provisional_on_test and not ds.is_fixture:
        print("refusing a test-split run with a PROVISIONAL selection config; tune on dev and use the frozen config",
              file=sys.stderr)
        return 2

    groups = args.groups.split(",") if args.groups else cfg["conditions"]["groups"]
    budgets = [int(b) for b in args.budgets.split(",")] if args.budgets else None
    conds = filter_conditions(all_conditions(sel, groups), args.conditions.split(",") if args.conditions else None, budgets)
    questions = select_questions(ds, args)
    jobs = plan_jobs(ds, questions, conds, args.shard_index, args.shard_count)
    data_hash = file_sha256(path)
    config_hash = stable_hash(cfg)
    run_id = args.run_id or f"{ds.dataset}-{args.split}-{config_hash[:8]}"

    print(f"dataset {ds.dataset} ({'FIXTURE' if ds.is_fixture else 'data'}) {path}\n  sha256 {data_hash}")
    print(f"validation problems: {dict(Counter(p['kind'] for p in problems))}")
    print(f"questions selected: {len(questions)}  categories: {dict(Counter(q.category for q in questions))}")
    print(f"conditions ({len(conds)}): {[c.condition_id for c in conds]}")
    print(f"shard {args.shard_index}/{args.shard_count}: {len({q.conversation_id for q, _ in jobs})} conversations, "
          f"{len(jobs)} question-condition jobs")
    print(f"run_id {run_id}  config_hash {config_hash}  selection {sel.name} (provisional={sel.provisional})")
    if args.dry_run:
        print(json.dumps({"expected_per_condition": dict(Counter(c.condition_id for _, c in jobs))}, indent=1))
        return 0
    if not args.output_dir:
        print("--output-dir is required unless --dry-run", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    from evaluation.runtime import load_runtime
    try:
        backend, encoder, full_factory, model_id = load_runtime(cfg, tiny=args.tiny)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"models loaded in {time.perf_counter() - t0:.1f}s on {backend.device}; model_id {model_id}")

    spec = RunSpec(run_id, ds.dataset, path, data_hash, cfg, config_hash, model_id, args.split,
                   args.limit, args.shard_index, args.shard_count)
    runner = BenchmarkRunner(spec, ds, conds, args.output_dir, backend=backend, encoder=encoder,
                             full_backend_factory=full_factory, resume=args.resume, retry_failed=args.retry_failed)
    summary = runner.run(questions, warmup=cfg["warmup_questions"])
    print(json.dumps(summary["totals"]), f"elapsed {summary['elapsed_s']:.1f}s")
    for cid, v in summary["per_condition"].items():
        if v["failed"] or v["skipped"] or v["missing"]:
            print(f"  {cid}: {v}")
    return summary["exit_status"]


if __name__ == "__main__":
    sys.exit(main())
