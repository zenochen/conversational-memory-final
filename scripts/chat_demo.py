"""Chat with the streaming backend in the terminal (manual testing without the browser UI).

  python scripts/chat_demo.py --capacity 512 --budget 128     # small cache: eviction happens quickly

Commands:
  /status            cache occupancy, evicted messages
  /history           transcript with [evicted] marks
  /retrieval on|off  toggle retrieval for the next questions
  /replay <id> on|off  re-run an earlier question from the cache as it was then
  /reset             start a new conversation
  /quit
Uses the toy keyword retriever unless you pass --retriever path/to/file.py:ClassName.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from _load import load_retriever  # noqa: E402
from streaming_backend.adapter import ChatAdapter  # noqa: E402
from streaming_backend.backend import DEFAULT_MODEL, StreamingChatBackend  # noqa: E402


def show(updates):
    printed = ""
    final = None
    for u in updates:
        if u.done:
            final = u
            break
        print(u.text[len(printed):], end="", flush=True)
        printed = u.text
    print(final.text[len(printed):])
    s = final.stats
    ev = final.evidence
    print(f"  [replay id {final.replay_id} | retrieval {'on' if final.retrieval_used else 'off'} | "
          f"evidence {len(ev)} records, {s['evidence_tokens']} tokens | displaced {s['displaced_tokens']} | "
          f"TTFT {s['ttft_ms']:.0f} ms (retrieval {s['retrieval_ms']:.0f} + prefill {s['prefill_ms']:.0f}) | "
          f"{s['tokens_per_s']:.1f} tok/s]")
    for e in ev:
        print(f"    evidence #{e['source_id']} ({e['speaker']}, {e['timestamp']}): {e['text'][:90]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--retriever", default="toy", help="'toy' or path/to/file.py:ClassName")
    p.add_argument("--device", default=None)
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--budget", type=int, default=256, help="evidence budget E (tokens)")
    p.add_argument("--max-new-tokens", type=int, default=256)
    args = p.parse_args()

    be = StreamingChatBackend.from_pretrained(args.model, device=args.device, capacity=args.capacity,
                                              max_new_tokens=args.max_new_tokens)
    retriever = load_retriever(args.retriever, be)
    be.on_message_evicted.append(lambda m: print(f"  [message #{m.msg_id} left the cache -> archive]"))
    chat = ChatAdapter(be, retriever=retriever, evidence_budget=args.budget)
    use_retrieval = True
    print(f"ready: capacity {args.capacity}, {be.cache.n_protected} pinned system-prompt tokens. /quit to exit")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/status":
            print(chat.status())
        elif line == "/history":
            for m in chat.transcript():
                print(f"  #{m['msg_id']} {m['role']:9s} {'[evicted] ' if m['evicted'] else ''}{m['text'][:80]}")
        elif line.startswith("/retrieval"):
            use_retrieval = line.endswith("on")
            print("retrieval", "on" if use_retrieval else "off")
        elif line.startswith("/replay"):
            parts = line.split()
            print("bot (replay)> ", end="")
            show(chat.replay(int(parts[1]), use_retrieval=len(parts) < 3 or parts[2] == "on"))
        elif line == "/reset":
            print(chat.reset())
        else:
            print("bot> ", end="")
            show(chat.send(line, use_retrieval=use_retrieval))


if __name__ == "__main__":
    main()
