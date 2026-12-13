"""Step 1 of the proposal: validate the StreamingLLM cache on Llama-3.2-3B-Instruct.

Port of examples/eval_long_ppl.py from https://github.com/mit-han-lab/streaming-llm.
Streams one long PG-19 book through the cache and records the teacher-forced
next-token loss (NLL) at every position, for:

  k=0  window attention: the first tokens are evicted like any other (expected to break)
  k=4  StreamingLLM: 4 attention-sink tokens are always kept (expected to stay flat)
  full the whole history is kept (reference; no eviction at all)

Expected result: at position C (=2048) the cache fills up and eviction starts.
k=0's loss should jump there; k=4 should stay close to the full-cache line.
The script also records the peak cache length, to confirm the cap.

  python scripts/validate_sinks.py                         # exact, token by token (~45 min on an M4 Pro)
  python scripts/validate_sinks.py --chunk 16              # ~16x faster approximation, for a first look
  python scripts/validate_sinks.py --plot-only             # re-draw the figure from saved results

Outputs (in --out): nll_<condition>.npy, summary.json, sink_validation.png
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from streaming_backend.backend import DEFAULT_MODEL, default_dtype, pick_device  # noqa: E402
from streaming_backend.cache import RopeRotator, StreamingKVCache  # noqa: E402


def load_book_ids(tok, args):
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            text, title = f.read(), os.path.basename(args.text_file)
        ids = tok(text, add_special_tokens=False)["input_ids"]
    else:
        from datasets import load_dataset

        ds = load_dataset("emozilla/pg19-test", split="test")
        found = -1
        for row in ds:
            ids = tok(row["text"], add_special_tokens=False)["input_ids"]
            if len(ids) >= args.num_tokens:
                found += 1
                if found == args.book_index:
                    title = row.get("short_book_title", "PG-19 test book")
                    break
        else:
            raise SystemExit(f"no PG-19 test book with >= {args.num_tokens} tokens")
    if len(ids) < args.num_tokens:
        print(f"note: text has only {len(ids)} tokens")
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    return bos + ids[: args.num_tokens], title


@torch.no_grad()
def run_condition(model, ids, capacity, n_protected, chunk, device):
    cache = StreamingKVCache(RopeRotator(model.model.rotary_emb), capacity=capacity, n_protected=n_protected)
    ids_t = torch.tensor(ids, device=device)
    n = len(ids) - 1  # number of next-token predictions
    nll = torch.empty(n, device=device)
    t0 = time.time()
    last_print = t0
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        cache.evict_for_space(j - i)
        cache.add_tags([0] * (j - i))
        position_ids, cache_position = cache.positions(j - i, device)
        logits = model(input_ids=ids_t[i:j].unsqueeze(0), past_key_values=cache, use_cache=True,
                       position_ids=position_ids, cache_position=cache_position).logits[0].float()
        nll[i:j] = F.cross_entropy(logits, ids_t[i + 1:j + 1], reduction="none")
        if time.time() - last_print > 30:
            last_print = time.time()
            rate = j / (last_print - t0)
            print(f"    {j}/{n} tokens, {rate:.0f} tok/s, ~{(n - j) / rate / 60:.1f} min left", flush=True)
    return nll.cpu().numpy(), cache.peak_len, time.time() - t0


def ppl(x):
    return float(math.exp(float(np.mean(x)))) if len(x) else float("nan")


def plot(out_dir, capacity, model_name):
    from _plot import COLORS, end_labels, legend_above, new_figure

    with open(os.path.join(out_dir, "summary.json")) as f:
        summary = json.load(f)
    fig, (ax,) = new_figure(1, width_per_panel=7.0, height=3.6)
    win = summary["smooth_window"]
    order = [("full", "full cache"), ("k=4", "k=4 (StreamingLLM)"), ("k=0", "k=0 (window attention)")]
    color_of = {"full": COLORS["full"], "k=4": COLORS["stream"], "k=0": COLORS["window"]}
    labels = []
    for key, label in order:
        path = os.path.join(out_dir, f"nll_{key}.npy")
        if not os.path.exists(path):
            continue
        nll = np.load(path)
        sm = np.convolve(nll, np.ones(win) / win, mode="valid")
        x = np.arange(len(sm)) + win  # position of the last token in each averaging window
        ax.plot(x, sm, color=color_of[key], linewidth=1.6, label=label)
        labels.append((x[-1], sm[-1], key))
    ax.axvline(capacity, color="#898781", linewidth=1, linestyle="--")
    ax.annotate(f"cache full (C={capacity}): eviction starts", (capacity, ax.get_ylim()[1]),
                xytext=(4, -10), textcoords="offset points", fontsize=8.5, color="#52514e")
    ax.set_xlabel("position in the stream (tokens)")
    ax.set_ylabel(f"next-token NLL ({win}-token moving average)")
    ax.set_title(f"{model_name.split('/')[-1]} on one PG-19 book", fontsize=10.5, loc="left", pad=22)
    legend_above(ax, ncol=3)
    fig.tight_layout()
    end_labels(ax, labels)
    path = os.path.join(out_dir, "sink_validation.png")
    fig.savefig(path, dpi=200)
    print("saved", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default=None, help="default: cuda > mps (Apple GPU) > cpu")
    p.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"],
                   help="default: bfloat16 on a GPU, float32 on cpu")
    p.add_argument("--capacity", type=int, default=2048, help="C, total cache size")
    p.add_argument("--sinks", type=int, nargs="+", default=[0, 4], help="k values to test")
    p.add_argument("--no-full", action="store_true", help="skip the full-cache reference run")
    p.add_argument("--num-tokens", type=int, default=20000)
    p.add_argument("--chunk", type=int, default=1,
                   help="tokens per forward pass for k=0/k=4; 1 = exact (as in the paper), larger = faster approximation")
    p.add_argument("--full-chunk", type=int, default=64,
                   help="tokens per forward pass for the full cache (nothing is evicted, so any size is exact)")
    p.add_argument("--text-file", default=None, help="use a local .txt instead of PG-19")
    p.add_argument("--book-index", type=int, default=0, help="which long-enough PG-19 test book to use")
    p.add_argument("--smooth", type=int, default=256, help="moving-average window for the plot")
    p.add_argument("--out", default="results/step1_sinks")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.plot_only:
        plot(args.out, args.capacity, args.model)
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.device = pick_device(args.device)
    args.dtype = args.dtype or str(default_dtype(args.device)).replace("torch.", "")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype), attn_implementation="sdpa").to(args.device).eval()
    ids, title = load_book_ids(tok, args)
    print(f"book: {title!r}, {len(ids)} tokens (incl. BOS); capacity C={args.capacity}; chunk={args.chunk}; "
          f"device={args.device} {args.dtype}")

    conditions = [(f"k={k}", args.capacity, k) for k in args.sinks]
    if not args.no_full:
        conditions.append(("full", None, 0))

    summary = {"model": args.model, "book": title, "num_tokens": len(ids), "capacity": args.capacity,
               "chunk": args.chunk, "dtype": args.dtype, "smooth_window": args.smooth, "conditions": {}}
    for name, cap, k in conditions:
        print(f"== {name} (capacity={cap}, protected={k})")
        chunk = args.chunk if cap is not None else args.full_chunk
        nll, peak, secs = run_condition(model, ids, cap, k, chunk, args.device)
        np.save(os.path.join(args.out, f"nll_{name}.npy"), nll)
        C = args.capacity
        summary["conditions"][name] = {
            "ppl_all": ppl(nll), "ppl_before_C": ppl(nll[: C - 1]), "ppl_after_C": ppl(nll[C - 1:]),
            "peak_cache_len": peak, "seconds": round(secs, 1), "chunk": chunk,
        }
        print(f"   ppl before C {ppl(nll[:C - 1]):.2f} | after C {ppl(nll[C - 1:]):.2f} | "
              f"peak cache length {peak} | {secs / 60:.1f} min")
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    print("\ncondition   ppl(before C)  ppl(after C)  peak cache")
    for name, s in summary["conditions"].items():
        print(f"{name:10s} {s['ppl_before_C']:13.2f} {s['ppl_after_C']:13.2f} {s['peak_cache_len']:11d}")
    plot(args.out, args.capacity, args.model)


if __name__ == "__main__":
    main()
