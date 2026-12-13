"""Run the three retrieval modes on four synthetic messages using MiniLM."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from streaming_backend.archive import MessageArchive, load_tokenizer  # noqa: E402
from streaming_backend.embeddings import DEFAULT_EMBEDDING_MODEL, load_embedding_model  # noqa: E402
from streaming_backend.records import Message  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    tokenizer = load_tokenizer(local_files_only=args.local_files_only)
    encoder = load_embedding_model(local_files_only=args.local_files_only)
    archive = MessageArchive(tokenizer, encoder=encoder)
    texts = [
        "My gym locker code is 4719.",
        "I adopted a rabbit named Luna.",
        "The project meeting is on Thursday at 3 PM.",
        "My locker PIN at the fitness center is 0000.",  # Future source.
    ]
    for source_id, text in enumerate(texts):
        archive.add(Message(source_id, "user", text, f"2026-11-29 10:0{source_id}"))

    print(f"Embedding model: {DEFAULT_EMBEDDING_MODEL}")
    examples = [
        ("What is my gym locker code?", 0, ("bm25", "embedding", "hybrid")),
        ("Identify the pet bunny by name.", 1, ("embedding", "hybrid")),
        ("What is the name of my pet bunny?", 1, ()),
    ]
    for question, expected_source, expected_modes in examples:
        if not expected_modes:
            print("\nDiagnostic: common-word BM25 matches can outrank a paraphrase in hybrid search.")
        print(f"\nQuestion: {question}")
        for mode in ("bm25", "embedding", "hybrid"):
            results = archive.search(question, mode=mode, k=2, before_msg_id=3, exclude_ids={2})
            assert all(record.source_id < 3 and record.source_id != 2 for record in results)
            print(f"  {mode}:")
            for record in results:
                print(f"    {record.chunk_id} ({record.score:.6f}) {record.text}")
            if mode in expected_modes:
                assert results and results[0].source_id == expected_source, (question, mode, results)
    print("\nPASS: expected lexical and paraphrase matches; future and recent sources excluded.")


if __name__ == "__main__":
    main()
