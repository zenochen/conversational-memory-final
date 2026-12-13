"""Generate real chunk embeddings and retrieve paraphrased questions on CPU.

Run from the repository root: python scripts/embedding_demo.py
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from streaming_backend.archive import MessageArchive, load_tokenizer  # noqa: E402
from streaming_backend.embeddings import DEFAULT_EMBEDDING_MODEL, load_embedding_model  # noqa: E402
from streaming_backend.records import Message  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    tokenizer = load_tokenizer(local_files_only=args.local_files_only)
    encoder = load_embedding_model(args.model, local_files_only=args.local_files_only)
    archive = MessageArchive(tokenizer, encoder=encoder)
    texts = [
        "My gym locker code is 4719.",
        "I adopted a rabbit named Luna.",
        "The project meeting is on Thursday at 3 PM.",
        "My gym locker code is 0000.",  # future source: excluded below
    ]
    for source_id, text in enumerate(texts):
        archive.add(Message(source_id, "user", text, f"2026-11-29 10:0{source_id}"))

    vector = archive.get_embedding("0:0000")
    print("Embedding model:", args.model)
    print("Vector shape:", vector.shape)
    print("First five values:", vector[:5].tolist())
    print("Vector norm:", float(np.linalg.norm(vector)))

    queries = [
        ("What is the PIN for my locker at the fitness center?", 0),
        ("What is the name of my pet bunny?", 1),
        ("When is the team meeting scheduled?", 2),
    ]
    for question, expected_source in queries:
        results = archive.semantic_search(question, k=3, before_msg_id=3)
        print("\nQuestion:", question)
        for record in results:
            print(f"  {record.chunk_id}: cosine={record.score:.4f}; {record.text}")
        assert results[0].source_id == expected_source
        assert all(record.source_id < 3 for record in results)
    print("\nPASS: all three paraphrases retrieved their sources; future source excluded.")


if __name__ == "__main__":
    main()
