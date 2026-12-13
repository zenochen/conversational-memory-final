"""Generate the controlled planted-fact benchmark (evaluation/controlled.py) with exact token positions.

    source .env.local.sh
    python scripts/generate_controlled.py --config configs/benchmark.yaml \
        --output $RCM_DATA_DIR/controlled/controlled_v1.json

Token counts use the benchmark model's tokenizer and chat template (ChatFormat.message_ids), i.e. the
exact tokens each message adds to the streaming cache. Only the tokenizer is loaded (no weights).
Writes the dataset JSON and configs/controlled_manifest.json (sha256, counts, generator settings).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluation.config import load_config  # noqa: E402
from evaluation.controlled import GENERATOR_VERSION, generate_controlled  # noqa: E402
from evaluation.datasets import check_disjoint_splits, file_sha256, validate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/benchmark.yaml"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--manifest", default=os.path.join(ROOT, "configs/controlled_manifest.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    from transformers import AutoTokenizer
    from streaming_backend.chat_format import ChatFormat

    name = cfg["model"]["name"]
    tok = AutoTokenizer.from_pretrained(name)
    fmt = ChatFormat(tok, cfg["backend"]["chat_template_kwargs"])
    cache = {}

    def count(role: str, text: str) -> int:
        k = (role, text)
        if k not in cache:
            cache[k] = len(fmt.message_ids(role, text))
        return cache[k]

    ds = generate_controlled(count, tokenizer_id=f"{name} (transformers ChatFormat.message_ids)", seed=args.seed)
    problems = validate(ds)
    if problems:
        print(json.dumps(problems[:20], indent=1), file=sys.stderr)
        return 1
    check_disjoint_splits(ds)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    ds.save(args.output)
    sha = file_sha256(args.output)
    by_split = collections.Counter(q.split for q in ds.questions)
    by_cat = {s: dict(collections.Counter(q.category for q in ds.questions if q.split == s)) for s in ("dev", "test")}
    manifest = {
        "dataset": "controlled", "generator_version": GENERATOR_VERSION, "seed": args.seed,
        "file": os.path.basename(args.output), "sha256": sha,
        "conversations": {s: sorted(c.conversation_id for c in ds.conversations.values() if c.split == s)
                          for s in ("dev", "test")},
        "questions": dict(by_split), "categories": by_cat,
        "token_stats": ds.source["token_stats"], "tokenizer": ds.source["tokenizer"],
        "rejected_draws": {k: len(v) for k, v in ds.source.get("rejected_draws", {}).items()},
        "config": ds.source["config"],
    }
    with open(args.manifest, "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    print(json.dumps({k: manifest[k] for k in ("sha256", "questions", "categories", "token_stats",
                                               "rejected_draws")}, indent=1))
    print(f"wrote {args.output}\nwrote {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
