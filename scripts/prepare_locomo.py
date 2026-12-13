"""Fetch LoCoMo at the pinned revision, verify its checksum, convert with the frozen split.

    source .env.local.sh && python scripts/prepare_locomo.py
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.config import assert_external_storage  # noqa: E402
from evaluation.datasets import check_disjoint_splits, file_sha256, validate  # noqa: E402
from evaluation.locomo import convert, fetch_locomo, load_split  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "configs/locomo_manifest.json"))
    ap.add_argument("--split", default=os.path.join(ROOT, "configs/locomo_split.json"))
    ap.add_argument("--data-dir", default=os.environ.get("RCM_DATA_DIR"))
    args = ap.parse_args()
    assert_external_storage()
    if not args.data_dir:
        sys.exit("set RCM_DATA_DIR (source .env.local.sh) or pass --data-dir")
    man = json.load(open(args.manifest))
    d = os.path.join(args.data_dir, "locomo", man["revision"])
    path = fetch_locomo(d, man["revision"], man["sha256"])
    split = load_split(args.split)
    ds = convert(json.load(open(path)), split, man)
    problems = validate(ds)
    check_disjoint_splits(ds)
    out = os.path.join(d, "locomo_normalized.json")
    ds.save(out)
    print("wrote", out, file_sha256(out))
    print("questions per split/category:", dict(collections.Counter((q.split, q.category) for q in ds.questions)))
    print("conversion audit:", dict(collections.Counter(a["kind"] for a in ds.audit)))
    print("validation:", dict(collections.Counter(p["kind"] for p in problems)))


if __name__ == "__main__":
    main()
