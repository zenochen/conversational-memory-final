"""Archive tests using real Hugging Face fast tokenizers built locally.

Run: python -m unittest discover -s tests -p 'test_archive.py' -v
No model weights, internet access, or pytest are required.
"""
import tempfile
import unittest
from unittest.mock import Mock, patch

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from streaming_backend.archive import MessageArchive, load_tokenizer, split_message
from streaming_backend.records import Message


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        words = "zero one two three four five six seven alpha beta gamma delta".split()
        vocab = {"[UNK]": 0, **{word: i + 1 for i, word in enumerate(words)}}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")

    def message(self, text, source=17):
        return Message(source, "user", text, "original timestamp", 123)

    def test_real_token_windows_and_overlap(self):
        msg = self.message("zero one two three four five six seven")
        encoded = self.tokenizer(
            msg.text, add_special_tokens=False, truncation=True,
            max_length=4, stride=1, return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )
        self.assertEqual([len(ids) for ids in encoded["input_ids"]], [4, 4, 2])
        for previous, current in zip(encoded["input_ids"], encoded["input_ids"][1:]):
            self.assertEqual(previous[-1], current[0])
        chunks = split_message(msg, self.tokenizer, max_tokens=4, overlap_tokens=1)
        self.assertEqual([c.text for c in chunks], [
            "zero one two three", "three four five six", "six seven",
        ])
        self.assertEqual([c.chunk_id for c in chunks], ["17:0000", "17:0001", "17:0002"])
        self.assertTrue(all((c.source_id, c.speaker, c.timestamp) ==
                            (17, "user", "original timestamp") for c in chunks))

    def test_short_message_keeps_all_whitespace(self):
        msg = self.message("  alpha\t beta\n  ")
        chunks = split_message(msg, self.tokenizer, max_tokens=4, overlap_tokens=1)
        self.assertEqual([c.text for c in chunks], [msg.text])

    def test_left_truncation_windows_are_restored_to_source_order(self):
        backend = Tokenizer.from_str(self.tokenizer.backend_tokenizer.to_str())
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        tokenizer.truncation_side = "left"
        msg = self.message("zero one two three four five six seven")
        chunks = split_message(msg, tokenizer, max_tokens=4, overlap_tokens=1)
        self.assertEqual([c.text for c in chunks], [
            "zero one", "one two three four", "four five six seven",
        ])
        self.assertEqual(tokenizer.truncation_side, "left")
        self.assertTrue(all(len(tokenizer(c.text)["input_ids"]) <= 4 for c in chunks))

    def test_zero_overlap_preserves_spaces_between_windows(self):
        msg = self.message("  alpha \t beta\n gamma  delta  ")
        chunks = split_message(msg, self.tokenizer, max_tokens=2, overlap_tokens=0)
        self.assertEqual(len(chunks), 2)
        self.assertEqual("".join(c.text for c in chunks), msg.text)

    def test_exact_boundary_has_no_extra_chunk(self):
        chunks = split_message(self.message("zero one two three"), self.tokenizer,
                               max_tokens=4, overlap_tokens=1)
        self.assertEqual(len(chunks), 1)

    def test_empty_and_token_free_text(self):
        for text in ("", " \t\n"):
            with self.subTest(text=text):
                self.assertEqual(split_message(self.message(text), self.tokenizer), [])

    def test_unicode_raw_slices_and_input_are_preserved(self):
        msg = self.message("  中文密码 4719\n emoji🙂 alpha  ")
        original = msg.to_dict()
        chunks = split_message(msg, self.tokenizer, max_tokens=2, overlap_tokens=1)
        self.assertTrue(chunks)
        self.assertTrue(all(c.text in msg.text for c in chunks))
        self.assertTrue(chunks[0].text.startswith("  "))
        self.assertTrue(chunks[-1].text.endswith("  "))
        self.assertEqual(msg.to_dict(), original)
        self.assertEqual(chunks, split_message(msg, self.tokenizer,
                                             max_tokens=2, overlap_tokens=1))

    def test_byte_level_unicode_boundaries_never_decode_replacement_characters(self):
        vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
        backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        msg = self.message("中🙂文 hello")
        chunks = split_message(msg, tokenizer, max_tokens=2, overlap_tokens=1)
        self.assertTrue(chunks)
        self.assertTrue(all(c.text and c.text in msg.text for c in chunks))
        self.assertFalse(any("\ufffd" in c.text for c in chunks))

    def test_invalid_sizes(self):
        for size, overlap in [(0, 0), (-1, 0), (3, -1), (3, 3), (3, 4),
                              (True, 0), (3.5, 0), (3, False)]:
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    split_message(self.message("alpha"), self.tokenizer,
                                  max_tokens=size, overlap_tokens=overlap)

    def test_slow_tokenizer_rejected(self):
        with self.assertRaisesRegex(ValueError, "fast tokenizer"):
            MessageArchive(Mock(is_fast=False))

    def test_archive_roundtrip_and_mutation_isolation(self):
        archive = MessageArchive(self.tokenizer, max_tokens=2, overlap_tokens=1)
        msg = self.message("alpha beta gamma")
        expected = msg.to_dict()
        archive.add(msg)
        msg.text = "changed outside"
        archive.get(17).text = "changed after reading"
        chunks = archive.get_chunks(17)
        chunks[0].text = "changed chunk"
        self.assertEqual(archive.get(17).to_dict(), expected)
        self.assertEqual(archive.get_chunks(17)[0].text, "alpha beta")

    def test_duplicate_and_missing_ids(self):
        archive = MessageArchive(self.tokenizer)
        msg = self.message("alpha")
        archive.add(msg)
        with self.assertRaises(ValueError):
            archive.add(self.message("beta"))
        self.assertEqual(archive.get(17), msg)
        for operation in (archive.get, archive.get_chunks):
            with self.assertRaises(KeyError):
                operation(999)

    def test_tokenization_failure_does_not_partially_save(self):
        archive = MessageArchive(self.tokenizer)
        archive.tokenizer = Mock(is_fast=True, side_effect=RuntimeError("encoding failed"))
        with self.assertRaisesRegex(RuntimeError, "encoding failed"):
            archive.add(self.message("alpha"))
        with self.assertRaises(KeyError):
            archive.get(17)
        self.assertEqual(archive.get_chunks(), [])

    def test_multiple_messages_empty_message_and_clear(self):
        archive = MessageArchive(self.tokenizer)
        archive.add(self.message("alpha", source=0))
        archive.add(self.message("beta", source=1))
        archive.add(self.message("", source=2))
        self.assertEqual([c.source_id for c in archive.get_chunks()], [0, 1])
        self.assertEqual(archive.get(2).text, "")
        self.assertEqual(archive.get_chunks(2), [])
        archive.clear()
        self.assertEqual(archive.get_chunks(), [])
        with self.assertRaises(KeyError):
            archive.get(0)
        archive.add(self.message("gamma", source=0))
        self.assertEqual(archive.get(0).text, "gamma")

    def test_load_real_tokenizer_from_local_files(self):
        with tempfile.TemporaryDirectory() as folder:
            self.tokenizer.save_pretrained(folder)
            loaded = load_tokenizer(folder, local_files_only=True)
            self.assertTrue(loaded.is_fast)
            self.assertEqual(loaded("alpha beta")["input_ids"],
                             self.tokenizer("alpha beta")["input_ids"])

    def test_default_constructor_loads_tokenizer_once(self):
        with patch("streaming_backend.archive.load_tokenizer", return_value=self.tokenizer) as load:
            archive = MessageArchive()
            archive.add(self.message("alpha"))
            archive.add(self.message("beta", source=18))
            load.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
