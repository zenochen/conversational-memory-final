#!/usr/bin/env python3
"""Run the project's experiments and regenerate their results with one command.

    python reproduce.py              Quick check (default). Runs the test suite, then the whole
                                     benchmark pipeline (run, analyze) and the demo's wiring check on
                                     a tiny random model. CPU only, offline, about a minute. This
                                     checks the software; its numbers are not results.
    python reproduce.py --full       The real experiments on a GPU: fetch LoCoMo, build the controlled
                                     set, run both test sets with the frozen configuration, analyze
                                     them, then the attention-sink check and the memory/latency
                                     profile. Many hours; rerun the same command to resume.
    python reproduce.py --full --retune
                                     Also repeat the threshold tuning on LoCoMo dev. Its frozen config
                                     is written beside the outputs, for comparison only; the test runs
                                     always use the committed configs/benchmark_frozen.yaml.
    python reproduce.py --dry-run    Print the commands without running them (with or without --full).

Outputs go to runs/quick/ or runs/full/, which git ignores. The committed results in results/ and
configs/ are never overwritten. Data and model downloads go to $RCM_DATA_DIR (default: data/) and the
Hugging Face cache.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def script(name, *args):
    return [PY, os.path.join("scripts", name), *args]


def quick_steps(out):
    tiny_run = os.path.join(out, "tiny_run")
    replot = os.path.join(out, "profile_replot")
    return [
        ("tests", "unit and integration tests on tiny random models",
         [PY, "-m", "pytest", "tests", "-q"], None),
        ("benchmark (tiny)", "every benchmark condition on the synthetic fixture, tiny model",
         script("run_benchmark.py", "--config", "configs/benchmark.yaml", "--dataset", "controlled_fixture",
                "--tiny", "--capacity", "512", "--max-new-tokens", "6", "--output-dir", tiny_run), None),
        ("analysis (tiny)", "tables, figures and bootstrap intervals from those rows",
         script("analyze_results.py", "--input-dir", tiny_run, "--output-dir", os.path.join(out, "tiny_analysis")),
         None),
        ("demo check (tiny)", "the browser demo's replay, evidence and cache checks",
         [PY, "local_demo.py", "--tiny", "--check", "--report", os.path.join(out, "demo-tiny-check.json")], None),
        ("profile plot", "redraw the grouped-attention figure from the saved measurements",
         script("profile_memory.py", "--replot", "--out", replot),
         lambda: _copy_tree(os.path.join("results", "profile", "grouped_attention"), replot)),
    ]


def full_steps(out, data_dir, retune):
    controlled = os.path.join(data_dir, "controlled", "controlled_v1.json")
    frozen = os.path.join("configs", "benchmark_frozen.yaml")
    steps = [
        ("tests", "unit and integration tests",
         [PY, "-m", "pytest", "tests", "-q"], None),
        ("LoCoMo data", "pinned download, checksum and conversion",
         script("prepare_locomo.py", "--data-dir", data_dir), None),
        ("controlled data", "regenerate the controlled set (checksum must match the manifest)",
         script("generate_controlled.py", "--config", frozen, "--output", controlled), None),
    ]
    if retune:
        steps.append(("tuning (dev)", "repeat the threshold tuning on LoCoMo dev",
                      script("tune_threshold.py", "--config", os.path.join("configs", "benchmark.yaml"),
                             "--datasets", "locomo", "--output-dir", os.path.join(out, "tuning"),
                             "--frozen-config", os.path.join(out, "benchmark_frozen_retuned.yaml"), "--resume"),
                      None))
    steps += [
        ("LoCoMo test", "all conditions on the 8 held-out conversations (longest step)",
         script("run_benchmark.py", "--config", frozen, "--dataset", "locomo", "--split", "test",
                "--output-dir", os.path.join(out, "test"), "--resume"), None),
        ("controlled test", "all conditions on the 40 controlled test conversations",
         script("run_benchmark.py", "--config", frozen, "--dataset", controlled, "--split", "test",
                "--output-dir", os.path.join(out, "controlled_test"), "--resume"), None),
        ("LoCoMo analysis", "tables, figures and bootstrap intervals",
         script("analyze_results.py", "--input-dir", os.path.join(out, "test"),
                "--output-dir", os.path.join(out, "analysis")), None),
        ("controlled analysis", "tables, figures and bootstrap intervals (Table 1)",
         script("analyze_results.py", "--input-dir", os.path.join(out, "controlled_test"),
                "--output-dir", os.path.join(out, "analysis_controlled")), None),
        ("sensitivity", "strict scoring and other sensitivity checks",
         script("sensitivity.py", "--results", out, "--controlled-data", controlled,
                "--output", os.path.join(out, "sensitivity.json")), None),
        ("sink check", "perplexity with 0 and 4 sink tokens and the full cache, 20,000 tokens of PG-19",
         script("validate_sinks.py", "--out", os.path.join(out, "step1_sinks")), None),
        ("profile", "memory and latency against conversation length, default attention",
         script("profile_memory.py", "--out", os.path.join(out, "profile")), None),
        ("profile (grouped attention)", "the same profile with grouped attention and the preallocated cache",
         script("profile_memory.py", "--configs", "sdpa", "matmul", "matmul+prealloc",
                "--out", os.path.join(out, "profile", "grouped_attention")), None),
    ]
    return steps


COMPARE = [
    ("analysis_controlled/table7_references_controlled.csv",
     "results/supercloud/analysis_controlled/table7_references_controlled.csv"),
    ("analysis/fig1_perf_vs_budget_locomo.csv", "results/supercloud/analysis/fig1_perf_vs_budget_locomo.csv"),
    ("step1_sinks/summary.json", "results/step1_sinks/summary.json"),
    ("profile/profile.csv", "results/profile/profile.csv"),
    ("profile/grouped_attention/profile.csv", "results/profile/grouped_attention/profile.csv"),
]


def _copy_tree(src, dst):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.png"))


def _has_gpu():
    code = ("import torch, sys; mps = getattr(torch.backends, 'mps', None); "
            "sys.exit(0 if torch.cuda.is_available() or (mps is not None and mps.is_available()) else 1)")
    return subprocess.run([PY, "-c", code], cwd=ROOT).returncode == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="run the real experiments (GPU, many hours)")
    ap.add_argument("--retune", action="store_true", help="with --full: also repeat the dev threshold tuning")
    ap.add_argument("--out", default=None, help="output folder (default: runs/quick or runs/full)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    args = ap.parse_args(argv)
    if args.retune and not args.full:
        ap.error("--retune needs --full")

    os.chdir(ROOT)
    out = args.out or os.path.join("runs", "full" if args.full else "quick")
    env = dict(os.environ)
    if args.full:
        data_dir = env.setdefault("RCM_DATA_DIR", os.path.join(ROOT, "data"))
        steps = full_steps(out, data_dir, args.retune)
    else:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")   # the quick check needs no downloads
        steps = quick_steps(out)

    mode = "full" if args.full else "quick"
    print(f"reproduce.py: {mode} mode, {len(steps)} steps, outputs in {out}/")
    if args.dry_run:
        for i, (name, what, cmd, _) in enumerate(steps, 1):
            print(f"\n[{i}/{len(steps)}] {name}: {what}\n    " + " ".join(cmd))
        return 0
    if args.full and not _has_gpu():
        print("Full mode needs an NVIDIA GPU (or an Apple-silicon GPU); PyTorch sees neither. "
              "Run `python reproduce.py` for the CPU-only quick check.")
        return 2

    os.makedirs(out, exist_ok=True)
    done = []
    for i, (name, what, cmd, prepare) in enumerate(steps, 1):
        print(f"\n=== [{i}/{len(steps)}] {name}: {what}\n    {' '.join(cmd)}", flush=True)
        t0 = time.time()
        try:
            if prepare:
                prepare()
            code = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        except OSError as e:
            print(f"    {e}")
            code = 1
        secs = time.time() - t0
        done.append((name, code, secs))
        if code != 0:
            print(f"\nStep {i} ({name}) failed with exit code {code} after {secs:.0f} s. "
                  f"Fix the error above, then rerun the same command"
                  + (" (finished benchmark rows are kept)." if args.full else "."))
            _summary(done)
            return code

    _summary(done)
    if args.full:
        print("\nCompare the new outputs with the committed ones:")
        for new, old in COMPARE:
            print(f"  {os.path.join(out, new)}  vs  {old}")
    else:
        print("\nQuick check passed. The tiny-model numbers check the pipeline only; never report them.")
        print("Run `python reproduce.py --full` on a GPU machine for the real experiments.")
    return 0


def _summary(done):
    print("\nstep                          result   seconds")
    for name, code, secs in done:
        print(f"  {name:<28}{'ok' if code == 0 else 'FAILED':<9}{secs:>7.0f}")


if __name__ == "__main__":
    sys.exit(main())
