"""Inspect tokenizer output and archive chunks without loading model weights.

Run from the repository root: python scripts/archive_demo.py
Use --model /path/to/tokenizer --local-files-only for an offline tokenizer.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from streaming_backend.archive import (  # noqa: E402
    DEFAULT_TOKENIZER_MODEL, MessageArchive, load_tokenizer,
)
from streaming_backend.records import Message  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_TOKENIZER_MODEL)
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--overlap-tokens", type=int, default=10)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model, local_files_only=args.local_files_only)
    archive = MessageArchive(
        tokenizer, max_tokens=args.max_tokens, overlap_tokens=args.overlap_tokens,
    )
    msg = Message(
        msg_id=17,
        role="user",
        text=("  My gym locker code is 4719.\n"
              "Practice is on Tuesday. I keep my shoes in the locker. "
              "The gym opens early in the morning. "
              "I usually go there after working in the laboratory. "
              "Please remember the locker code for our next conversation.  "),
        timestamp="2026-11-29 10:00",
    )

    # Print the intermediate variables discussed in the tutorial.
    encoded = tokenizer(
        msg.text, add_special_tokens=False, truncation=True,
        max_length=args.max_tokens, stride=args.overlap_tokens,
        return_overflowing_tokens=True, return_offsets_mapping=True,
    )
    print("Tokenizer:", type(tokenizer).__name__, "is_fast:", tokenizer.is_fast)
    print("encoded keys:", list(encoded.keys()))
    for index, (ids, offsets) in enumerate(zip(
        encoded["input_ids"], encoded["offset_mapping"],
    )):
        print(f"Window {index}: {len(ids)} tokens; offsets = {offsets}")

    archive.add(msg)
    assert archive.get(17) == msg
    print("Original message preserved:", archive.get(17) == msg)
    for chunk in archive.get_chunks(17):
        print(json.dumps(chunk.to_dict(), ensure_ascii=False))


if __name__ == "__main__":
    main()
