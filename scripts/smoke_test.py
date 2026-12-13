"""End-to-end check of the backend on a real model (Day 3-4 milestone in miniature).

Plants a fact, chats until the fact is evicted from the StreamingLLM cache, then asks
for it with retrieval off and on, and checks that every mechanism did its job:
eviction callback, retrieval of the evicted source, evidence insertion, displacement
counting, snapshot restore, commit, and replay.

  python scripts/smoke_test.py                                   # Llama-3.2-3B on the Mac GPU
  python scripts/smoke_test.py --retriever my_retriever.py:MyRetriever   # test your own retriever
  python scripts/smoke_test.py --model HuggingFaceTB/SmolLM2-135M-Instruct --device cpu   # 1-minute check
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from _load import load_retriever  # noqa: E402
from streaming_backend.backend import DEFAULT_MODEL, StreamingChatBackend  # noqa: E402

FILLER_USER = [
    "Can you suggest a good book about the history of {x}?",
    "I'm thinking about learning to cook {x}. Where should I start?",
    "What do you think about visiting {x} in the spring?",
    "Give me one fun fact about {x}.",
    "How would you explain {x} to a ten year old?",
]
TOPICS = ["volcanoes", "Portugal", "jazz", "octopuses", "bridges", "tea", "glaciers", "chess",
          "lighthouses", "bees", "Kyoto", "violins", "deserts", "comets", "bread", "sailing"]

QUESTION = "What is my gym locker code?"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--retriever", default="toy", help="'toy' or path/to/file.py:ClassName")
    p.add_argument("--device", default=None)
    p.add_argument("--capacity", type=int, default=512, help="small, so eviction happens quickly")
    p.add_argument("--budget", type=int, default=128, help="evidence budget E")
    p.add_argument("--max-new-tokens", type=int, default=40)
    args = p.parse_args()

    be = StreamingChatBackend.from_pretrained(
        args.model, device=args.device, capacity=args.capacity, max_new_tokens=args.max_new_tokens)
    retriever = load_retriever(args.retriever, be)
    evicted = []
    be.on_message_evicted.append(lambda m: evicted.append(m.msg_id))
    checks = []

    def check(name, ok):
        checks.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name)

    print(f"system prompt pinned: {be.cache.n_protected} protected tokens, capacity {be.capacity}")
    fact = be.add_message("user", "Note for later: my gym locker code is 4719.", "2026-11-20 09:00")
    be.add_message("assistant", "Got it. Your gym locker code is 4719.", "2026-11-20 09:00")

    # Chat about other things until the fact is pushed out of the cache.
    i = 0
    while fact.msg_id not in evicted and i < 400:
        topic = TOPICS[i % len(TOPICS)]
        be.add_message("user", FILLER_USER[i % len(FILLER_USER)].format(x=topic), f"2026-11-20 10:{i % 60:02d}")
        be.add_message("assistant", f"Here is a short thought about {topic}: it has a long and "
                                    f"interesting story, and many people enjoy learning about it.",
                       f"2026-11-20 10:{i % 60:02d}")
        i += 1
    print(f"added {2 * i} filler messages; status: {be.status()}")
    check("planted fact was evicted (archive callback fired)", fact.msg_id in evicted)
    check("cache never exceeded capacity", be.cache.peak_len <= args.capacity)

    state_before = (be.cache.get_seq_length(), list(be.cache.tags), len(be.messages))

    r_off = be.answer(QUESTION, commit=False)
    r_on = be.answer(QUESTION, retriever=retriever, evidence_budget=args.budget, commit=False)
    for name, r in (("retrieval OFF", r_off), ("retrieval ON ", r_on)):
        s = r.stats
        print(f"\n[{name}] answer: {r.answer!r}")
        print(f"   evidence: {[(e.source_id, e.text[:40]) for e in r.evidence]}")
        print(f"   evidence_tokens={s.evidence_tokens} displaced={s.displaced_tokens} "
              f"history {s.history_tokens_before}->{s.history_tokens_at_first_token} "
              f"prefill={s.prefill_ms:.0f}ms ttft={s.ttft_ms:.0f}ms tok/s={s.tokens_per_s:.1f}")

    check("retrieval found the evicted source", any(e.source_id == fact.msg_id for e in r_on.evidence))
    check("evidence fits budget E", r_on.stats.evidence_tokens <= args.budget + 2)
    check("evidence displaced extra history tokens",
          r_on.stats.displaced_tokens - r_off.stats.displaced_tokens == r_on.stats.evidence_tokens)
    check("commit=False leaves the cache exactly as before",
          (be.cache.get_seq_length(), list(be.cache.tags), len(be.messages)) == state_before)
    print("\nretrieval ON answer mentions 4719:", "4719" in r_on.answer,
          "| retrieval OFF answer mentions 4719:", "4719" in r_off.answer)

    # Live turn (commit=True) and replay.
    n_msgs = len(be.messages)
    live = be.answer(QUESTION, retriever=retriever, evidence_budget=args.budget)
    check("commit=True appends question + answer", len(be.messages) == n_msgs + 2)
    state_live = (be.cache.get_seq_length(), list(be.cache.tags))
    rep = be.replay(live.replay_id)  # retrieval off
    check("replay ran from the pre-question cache", rep.stats.cache_len_before == state_before[0])
    check("replay left the live conversation untouched",
          (be.cache.get_seq_length(), list(be.cache.tags)) == state_live)

    failed = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
