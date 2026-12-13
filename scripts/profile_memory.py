"""Profile memory and latency: streaming cache (capacity C) vs. full history.

A filler conversation (a PG-19 book cut into ~200-token messages, alternating
user/assistant) is streamed into the backend. At each checkpoint length a fixed
question is answered WITHOUT changing the conversation (commit=False), and we record
the KV-cache size, peak GPU memory, prefill time (= time to first answer token when
there is no retrieval), and decode speed. At the longest checkpoint we also sweep the
evidence budget E in streaming mode, to measure the prefill cost of inserting evidence.

  python scripts/profile_memory.py                                  # 1k..32k tokens, both modes
  python scripts/profile_memory.py --lengths 2048 8192 32768 65536  # longer (full mode needs more memory)
  python scripts/profile_memory.py --configs sdpa matmul matmul+prealloc --out results/profile/grouped_attention
        # time several attention/cache implementations on the same conversation (one row each)
  python scripts/profile_memory.py --replot --out results/profile/grouped_attention
        # redraw profile.png from the saved profile.csv (no model, no GPU)

Configs (--configs):
  sdpa             transformers' default path: copies the 8 KV heads to 24 (repeat_kv) in every
                   layer for every token, and torch.cat-copies the cache to add each token
  matmul           grouped-query attention without the head copy (streaming_backend/attention.py)
  matmul+prealloc  ... and new tokens written into spare room instead of torch.cat (cache.py)
The conversation is filled (untimed) with the last config listed.

Outputs (in --out): profile.csv, profile.png. With one config the plot shows memory, time to first
token and the cost of evidence. With several it shows generation speed, one panel per config, and
adds the rows of <out>/recheck/profile.csv (if there is one) as hollow markers.
"""
import argparse
import csv
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from streaming_backend.attention import NAME as MATMUL_GQA, use_attention  # noqa: E402
from streaming_backend.backend import DEFAULT_MODEL, StreamingChatBackend  # noqa: E402
from streaming_backend.records import EvidenceRecord  # noqa: E402

QUESTION = "What did we talk about at the very beginning of this conversation?"

CONFIGS = {  # name -> (attention implementation, preallocated cache)
    "sdpa": ("sdpa", False),
    "matmul": (MATMUL_GQA, False),
    "matmul+prealloc": (MATMUL_GQA, True),
}


def apply_config(backend, name):
    attn, prealloc = CONFIGS[name]
    use_attention(backend.model, attn)
    backend.preallocate_cache = prealloc   # used by reset()
    backend.cache.preallocate = prealloc   # the current cache switches over at its next token


def filler_messages(tok, n_tokens_needed, msg_tokens, text_file=None):
    if text_file:
        with open(text_file, encoding="utf-8") as f:
            text = f.read()
    else:
        from datasets import load_dataset

        text = ""
        for row in load_dataset("emozilla/pg19-test", split="test"):
            text += row["text"] + "\n"
            if len(text) > 6 * n_tokens_needed:  # ~4 characters per token, with margin
                break
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return [tok.decode(ids[i:i + msg_tokens]).strip() for i in range(0, len(ids), msg_tokens)]


def filler_evidence(backend, texts, budget, piece_tokens=None):
    """Evidence records (~40-token pieces of filler text) that fill up to `budget` tokens (for timing only)."""
    piece_tokens = piece_tokens or min(40, max(8, budget // 4))
    pieces = []
    for t in texts:
        ids = backend.fmt.encode(t)
        pieces += [backend.tok.decode(ids[i:i + piece_tokens]).strip() for i in range(0, len(ids), piece_tokens)]
        if len(pieces) * piece_tokens > 2 * budget:
            break
    chosen = []
    for i, piece in enumerate(pieces):
        cand = chosen + [EvidenceRecord(i, "user", "2026-11-20 10:00", piece)]
        if backend.evidence_cost(cand) > budget:
            break
        chosen = cand
    return chosen


def measure(backend, repeats, evidence=None):
    rows = []
    for _ in range(repeats):
        r = backend.answer(QUESTION, evidence=evidence, commit=False)
        rows.append(r.stats)
    s = rows[-1]
    return {
        "cache_len": s.cache_len_before,
        "kv_cache_mb": round(s.cache_mb, 1),
        "peak_gpu_mb": round(max(x.peak_gpu_mem_mb for x in rows), 1) if s.peak_gpu_mem_mb is not None else "",
        "prefill_ms": round(statistics.median(x.prefill_ms for x in rows[1:] or rows), 2),
        "tokens_per_s": round(statistics.median(x.tokens_per_s for x in rows[1:] or rows), 2),
        "displaced_tokens": s.displaced_tokens,
        "evidence_tokens": s.evidence_tokens,
        "answer_tokens": s.answer_tokens,
    }


def plot(rows, out_dir, capacity, model_name):
    from _plot import COLORS, end_labels, legend_above, new_figure

    fig, (a1, a2, a3) = new_figure(3, width_per_panel=4.3, height=3.4)
    modes = [("full", "full history", COLORS["full"]), ("stream", f"streaming (C={capacity})", COLORS["stream"])]
    use_gpu = any(r["peak_gpu_mb"] != "" for r in rows)
    mem_key = "peak_gpu_mb" if use_gpu else "kv_cache_mb"
    lab1, lab2 = [], []
    for mode, label, color in modes:
        rs = [r for r in rows if r["mode"] == mode and r["E"] == 0 and r.get("status") == "ok"]
        if not rs:
            continue
        x = [r["conv_tokens"] for r in rs]
        mem = [float(r[mem_key]) / 1024 for r in rs]
        pre = [float(r["prefill_ms"]) for r in rs]
        a1.plot(x, mem, color=color, linewidth=1.6, marker="o", markersize=4.5, label=label)
        a2.plot(x, pre, color=color, linewidth=1.6, marker="o", markersize=4.5, label=label)
        lab1.append((x[-1], mem[-1], mode))
        lab2.append((x[-1], pre[-1], mode))
    xmax = max([r["conv_tokens"] for r in rows if r.get("status") == "ok"] or [1])
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ax.set_xlim(right=xmax * 1.7)  # room for the direct labels inside the plot
        ax.set_xlabel("conversation length (tokens)")
        ax.xaxis.set_major_formatter(
            __import__("matplotlib").ticker.FuncFormatter(lambda v, _: f"{int(v) // 1024}k" if v >= 1024 else str(int(v))))
    a1.set_ylabel("peak GPU memory (GB)" if use_gpu else "KV cache (GB)")
    a1.set_title("Memory", fontsize=10.5, loc="left", pad=22)
    a2.set_ylabel("time to first token (ms)")
    a2.set_title("Prefill latency", fontsize=10.5, loc="left", pad=22)
    legend_above(a1, ncol=2)
    legend_above(a2, ncol=2)

    ev = sorted((r for r in rows if r["mode"] == "stream" and r["sweep"] == "E" and r.get("status") == "ok"
                 and (r["E"] == 0 or r["evidence_tokens"] > 0)),  # drop budgets too small for any record
                key=lambda r: r["E"])
    if ev:
        a3.plot([r["evidence_tokens"] for r in ev], [float(r["prefill_ms"]) for r in ev],
                color=COLORS["stream"], linewidth=1.6, marker="o", markersize=4.5)
        a3.set_xlabel("evidence tokens inserted (budget E)")
        a3.set_ylabel("prefill time (ms)")
        a3.set_title(f"Streaming, cost of evidence at {ev[0]['conv_tokens'] // 1024}k tokens",
                     fontsize=10.5, loc="left", pad=22)
    else:
        a3.set_visible(False)
    fig.tight_layout(w_pad=2.5)
    end_labels(a1, lab1)
    end_labels(a2, lab2)
    path = os.path.join(out_dir, "profile.png")
    fig.savefig(path, dpi=200)
    print("saved", path)


def plot_configs(rows, out_dir, capacity, recheck=()):
    """Generation speed against conversation length, one panel per config, same y-axis.

    recheck: rows of a later re-measurement, drawn as hollow markers on top of the first run.
    """
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    from _plot import COLORS, INK2, end_labels, new_figure

    titles = {"sdpa": "Default attention (sdpa)", "matmul": "Grouped attention (matmul)",
              "matmul+prealloc": "Grouped + preallocated cache"}
    modes = [("stream", f"streaming (C={capacity})"), ("full", "full history")]

    def points(some_rows, cfg, mode):
        rs = [r for r in some_rows if r["config"] == cfg and r["mode"] == mode and r["sweep"] == "length"
              and r.get("status") == "ok"]
        return [int(r["conv_tokens"]) for r in rs], [float(r["tokens_per_s"]) for r in rs]

    configs = list(dict.fromkeys(r["config"] for r in rows))
    ok = [r for r in rows if r.get("status") == "ok"]
    ymax = max(float(r["tokens_per_s"]) for r in ok) * 1.1
    xs = sorted({int(r["conv_tokens"]) for r in ok})
    fig, axes = new_figure(len(configs), width_per_panel=4.3, height=3.4)
    labels = []
    for ax, cfg in zip(axes, configs):
        ends = []
        for mode, label in modes:
            x, y = points(rows, cfg, mode)
            if not x:
                continue
            ax.plot(x, y, color=COLORS[mode], linewidth=1.6, marker="o", markersize=4.5, label=label)
            ends.append((x[-1], y[-1], f"{y[-1]:.2f}"))
            x2, y2 = points(recheck, cfg, mode)
            if x2:
                ax.plot(x2, y2, linestyle="none", marker="o", markersize=8, markerfacecolor="none",
                        markeredgecolor=COLORS[mode], markeredgewidth=1.4, label=f"{label}, re-measured")
        ax.set_xscale("log", base=2)
        ax.set_xlim(xs[0] * 0.85, xs[-1] * 2.1)  # room for the direct labels inside the plot
        ax.set_ylim(0, ymax)
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v) // 1024}k" if v >= 1024 else str(int(v))))
        ax.set_xlabel("conversation length (tokens)")
        ax.set_title(titles.get(cfg, cfg), fontsize=10.5, loc="left")
        labels.append((ax, ends))
    axes[0].set_ylabel("generation speed (tokens/s)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left",
               bbox_to_anchor=(0.035, 1.0), ncol=len(names), handlelength=1.6)
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.93))  # the top strip is for the shared legend
    for ax, ends in labels:
        end_labels(ax, ends)
    path = os.path.join(out_dir, "profile.png")
    fig.savefig(path, dpi=200)
    print("saved", path)


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def draw(rows, args):
    """One config: the memory / latency plot. Several: the generation-speed comparison."""
    if len({r["config"] for r in rows}) == 1:
        plot(rows, args.out, args.capacity, args.model)
    else:
        recheck = os.path.join(args.out, "recheck", "profile.csv")
        plot_configs(rows, args.out, args.capacity, read_rows(recheck) if os.path.exists(recheck) else ())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default=None)
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768])
    p.add_argument("--modes", nargs="+", default=["stream", "full"], choices=["stream", "full"])
    p.add_argument("--evidence-sizes", type=int, nargs="+", default=[0, 128, 256, 512])
    p.add_argument("--msg-tokens", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--repeats", type=int, default=4, help="first repeat is warm-up; median of the rest")
    p.add_argument("--text-file", default=None)
    p.add_argument("--configs", nargs="+", default=["sdpa"], choices=list(CONFIGS),
                   help="attention/cache implementations to time at every checkpoint (see top of file)")
    p.add_argument("--out", default="results/profile")
    p.add_argument("--replot", action="store_true",
                   help="only redraw profile.png from <out>/profile.csv; runs nothing")
    args = p.parse_args()
    if args.replot:
        rows = read_rows(os.path.join(args.out, "profile.csv"))
        for r in rows:
            r.setdefault("config", "sdpa")  # files written before --configs existed
            r["conv_tokens"], r["E"] = int(r["conv_tokens"]), int(r["E"])
            r["evidence_tokens"] = int(r["evidence_tokens"] or 0)
        draw(rows, args)
        return
    os.makedirs(args.out, exist_ok=True)

    first = StreamingChatBackend.from_pretrained(args.model, device=args.device, capacity=args.capacity,
                                                 max_new_tokens=args.max_new_tokens, keep_replay=0)
    model, tok = first.model, first.tok
    msgs = filler_messages(tok, max(args.lengths) + 4096, args.msg_tokens, args.text_file)
    rows = []
    for mode in args.modes:
        be = first if mode == "stream" else StreamingChatBackend(
            model, tok, capacity=None, max_new_tokens=args.max_new_tokens, keep_replay=0)
        apply_config(be, args.configs[-1])
        be.reset()
        it = iter(enumerate(msgs))
        print(f"== mode: {mode}")
        for target in sorted(args.lengths):
            cfg = args.configs[-1]  # fill (untimed) with the last config
            try:
                apply_config(be, cfg)
                while be.status()["tokens_seen"] < target:
                    i, text = next(it)
                    be.add_message("user" if i % 2 == 0 else "assistant", text)
                new_rows = []
                for cfg in args.configs:
                    apply_config(be, cfg)
                    m = measure(be, args.repeats)
                    new_rows.append(dict(mode=mode, config=cfg, sweep="length",
                                         conv_tokens=be.status()["tokens_seen"], E=0, status="ok", **m))
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:  # Apple GPUs raise RuntimeError
                if "out of memory" not in str(e).lower():
                    raise
                be.reset()  # free this mode's cache before moving on
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                row = dict(mode=mode, config=cfg, sweep="length", conv_tokens=target, E=0, status="OOM")
                rows.append(row)
                print("   OOM at", target)
                break
            for row in new_rows:
                rows.append(row)
                print("  ", {k: row[k] for k in ("config", "conv_tokens", "cache_len", "kv_cache_mb", "peak_gpu_mb",
                                                 "prefill_ms", "tokens_per_s")}, flush=True)
        if mode == "stream":
            for E in args.evidence_sizes:
                if E == 0:
                    continue
                ev = filler_evidence(be, msgs[:200], E)
                for cfg in args.configs:
                    apply_config(be, cfg)
                    try:
                        m = measure(be, args.repeats, evidence=ev)
                    except ValueError as e:  # evidence larger than the recent window
                        print(f"   E={E}: skipped ({e})")
                        break
                    row = dict(mode=mode, config=cfg, sweep="E", conv_tokens=be.status()["tokens_seen"], E=E,
                               status="ok", **m)
                    rows.append(row)
                    print(f"   {cfg} E={E}: evidence_tokens={m['evidence_tokens']} prefill={m['prefill_ms']}ms "
                          f"displaced={m['displaced_tokens']}", flush=True)
            for cfg in args.configs:  # E = 0 point of the sweep is the last length measurement
                base = [r for r in rows if r["mode"] == "stream" and r["sweep"] == "length" and r["config"] == cfg]
                if base:
                    rows.append(dict(base[-1], sweep="E"))

    keys = ["mode", "config", "sweep", "conv_tokens", "E", "status", "cache_len", "kv_cache_mb", "peak_gpu_mb",
            "prefill_ms", "tokens_per_s", "displaced_tokens", "evidence_tokens", "answer_tokens"]
    with open(os.path.join(args.out, "profile.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.join(args.out, "profile.csv"))
    draw(rows, args)


if __name__ == "__main__":
    main()
