"""BM25 candidate ranking and temporal filtering tests."""
import math
import unittest
from fractions import Fraction

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from streaming_backend.archive import MessageArchive
from streaming_backend.bm25 import BM25Index, lexical_terms
from streaming_backend.records import EvidenceRecord, Message


def chunk(source, text, suffix="0000"):
    return EvidenceRecord(source, "assistant", "original timestamp", text,
                          chunk_id=f"{source}:{suffix}")


class BM25Tests(unittest.TestCase):
    def test_known_scores(self):
        index = BM25Index([
            chunk(0, "locker code 4719"),
            chunk(1, "gym closes nine"),
            chunk(2, "locker near gym entrance"),
        ])
        self.assertEqual(index.n_documents, 3)
        self.assertAlmostEqual(index.avg_length, 10 / 3)
        hits = index.search("locker code")
        self.assertEqual([hit.source_id for hit in hits], [0, 2])
        self.assertAlmostEqual(hits[0].score, 1.512717, places=6)
        self.assertAlmostEqual(hits[1].score, .434457, places=6)

    def test_lexical_terms_retain_repetitions_and_numbers(self):
        self.assertEqual(lexical_terms(" LOCKER, Locker #4719! "), ["locker", "locker", "4719"])
        index = BM25Index([chunk(0, "locker door"), chunk(1, "locker locker 4719")], b=0)
        hits = index.search("locker locker")
        self.assertEqual([hit.source_id for hit in hits], [1, 0])
        self.assertEqual(hits, index.search("LOCKER"))
        self.assertEqual([hit.source_id for hit in index.search("4719")], [1])

    def test_cutoff_filters_statistics_and_exclusion_only_filters_candidates(self):
        records = [
            chunk(0, "locker"),
            chunk(1, "locker locker recent"),
            chunk(2, "locker " * 40 + "future"),
        ]
        index = BM25Index(records, before_msg_id=2)
        self.assertEqual(index.n_documents, 2)
        self.assertEqual(index.avg_length, 2)
        self.assertAlmostEqual(index.idf("locker"), math.log1p(.5 / 2.5))
        self.assertEqual(index.idf("future"), 0)
        top = index.search("recent locker", k=1)
        self.assertEqual([hit.source_id for hit in top], [1])
        filtered = index.search("recent locker", k=1, exclude_ids={1})
        self.assertEqual(filtered, index.search("recent locker")[1:])
        self.assertEqual(index.search("recent locker"), BM25Index(records[:2]).search("recent locker"))

    def test_copies_and_duplicate_content_with_stable_ties(self):
        records = [chunk(2, " Locker "), chunk(1, " Locker ", "0001"), chunk(1, " Locker ")]
        index = BM25Index(records)
        records[0].text = "changed"
        first = index.search("locker")
        self.assertEqual([hit.chunk_id for hit in first], ["1:0000", "1:0001", "2:0000"])
        self.assertTrue(all((hit.text, hit.speaker, hit.timestamp) ==
                            (" Locker ", "assistant", "original timestamp") for hit in first))
        self.assertTrue(all(record.score == 0 for record in records))
        first[0].speaker = "changed"
        self.assertEqual(index.search("locker")[0].speaker, "assistant")

    def test_empty_term_free_and_unseen_queries(self):
        for records in ([], [chunk(0, "...")], [chunk(0, "locker")]):
            index = BM25Index(records)
            self.assertEqual(index.idf("missing"), 0)
            for query in ("missing", "", "  ", "..."):
                self.assertEqual(index.search(query), [])
            self.assertEqual(index.search("locker", k=0), [])
        self.assertEqual(BM25Index([chunk(0, "...")]).search("locker"), [])

    def test_invalid_chunk_ids(self):
        for chunk_id in (None, "", " "):
            record = chunk(0, "locker")
            record.chunk_id = chunk_id
            with self.subTest(chunk_id=chunk_id), self.assertRaises(ValueError):
                BM25Index([record])
        first, second = chunk(0, "locker"), chunk(1, "door")
        second.chunk_id = first.chunk_id
        with self.assertRaises(ValueError):
            BM25Index([first, second])

    def test_invalid_parameters(self):
        for k in (-1, 1.5, True, "1"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                BM25Index([]).search("locker", k=k)
        for key, values in (
            ("k1", (-1, math.inf, math.nan, True, "1")),
            ("b", (-1, 1.01, math.inf, math.nan, True, "1")),
        ):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    BM25Index([], **{key: value})

    def test_finite_rational_k1(self):
        records = [chunk(0, "locker"), chunk(1, "locker locker")]
        self.assertEqual(BM25Index(records, k1=Fraction(3, 2)).search("locker"),
                         BM25Index(records, k1=1.5).search("locker"))
        large_float_hits = BM25Index(records, k1=1e300).search("locker")
        for k1 in (10**400, Fraction(10**400, 3)):
            with self.subTest(k1=k1):
                self.assertEqual(BM25Index(records, k1=k1).search("locker"), large_float_hits)

    def test_archive_integration_without_embedding_encoder(self):
        backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        archive = MessageArchive(tokenizer)
        archive.add(Message(0, "user", "  Locker code 4719 ", "old timestamp"))
        archive.add(Message(1, "assistant", "code code", "recent timestamp"))
        archive.add(Message(2, "user", "4719 4719 4719", "future timestamp"))
        hits = archive.bm25_search("4719 code", k=1, before_msg_id=2, exclude_ids={1},
                                  k1=0, b=1)
        self.assertEqual(hits, BM25Index(archive.get_chunks()[:2], k1=0, b=1).search(
            "4719 code", k=1, exclude_ids={1},
        ))
        self.assertEqual([(hit.source_id, hit.speaker, hit.timestamp, hit.text) for hit in hits],
                         [(0, "user", "old timestamp", "  Locker code 4719 ")])
        hits[0].text = "changed"
        self.assertEqual(archive.get_chunks(0)[0].text, "  Locker code 4719 ")
        archive.clear()
        self.assertEqual(archive.bm25_search("4719"), [])
