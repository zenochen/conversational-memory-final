"""Offline encoder and semantic-index tests. The demo checks the trained model.

Run: python -m unittest discover -s tests -p 'test_embeddings.py' -v
"""
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, models as st_models
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from streaming_backend.archive import MessageArchive
from streaming_backend.embeddings import encode_texts, load_embedding_model
from streaming_backend.records import Message


class ControlledEncoder:
    """Known vectors isolate cosine ranking/filtering from model quality."""
    default_prompt_name = None
    max_seq_length = 100

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.encode = Mock(side_effect=self._encode)

    def get_sentence_embedding_dimension(self):
        return 2

    def _encode(self, texts, **kwargs):
        vectors = {"alpha": [2, 0], "beta": [0, 3], "gamma": [-2, 0], "question": [1, 0]}
        return np.asarray([vectors[text] for text in texts], dtype=np.float32)


class EmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vocab = {"[PAD]": 0, "[UNK]": 1, "alpha": 2, "beta": 3, "gamma": 4}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        cls.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
        )
        # A real, small Transformer validates forward + pooling + normalization
        # offline. Random weights are not used to claim semantic accuracy.
        with tempfile.TemporaryDirectory() as folder:
            torch.manual_seed(7)
            cls.tokenizer.save_pretrained(folder)
            model = BertModel(BertConfig(
                vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=32,
                max_position_embeddings=32, pad_token_id=0,
            ))
            model.save_pretrained(folder)
            transformer = st_models.Transformer(folder, max_seq_length=12)
            cls.encoder = SentenceTransformer(
                modules=[transformer, st_models.Pooling(16)], device="cpu",
            )

    def archive(self):
        return MessageArchive(self.tokenizer, encoder=ControlledEncoder(self.tokenizer))

    def test_real_encoder_shape_normalization_and_determinism(self):
        vectors = encode_texts(self.encoder, ["alpha beta", "gamma"])
        self.assertEqual(vectors.shape, (2, 16))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1], atol=1e-6)
        np.testing.assert_allclose(vectors, encode_texts(self.encoder, ["alpha beta", "gamma"]), atol=1e-6)

    def test_empty_batch(self):
        self.assertEqual(encode_texts(self.encoder, []).shape, (0, 16))

    def test_encoder_input_limit_prevents_silent_truncation(self):
        with self.assertRaisesRegex(ValueError, "encoder tokens"):
            encode_texts(self.encoder, ["alpha " * 13])

    def test_invalid_text_input(self):
        for texts in ("alpha", None, [123]):
            with self.subTest(texts=texts):
                with self.assertRaises(TypeError):
                    encode_texts(self.encoder, texts)

    def test_real_model_local_load(self):
        with tempfile.TemporaryDirectory() as folder:
            self.encoder.save(folder)
            loaded = load_embedding_model(folder, local_files_only=True)
            np.testing.assert_allclose(encode_texts(loaded, ["alpha"]),
                                       encode_texts(self.encoder, ["alpha"]), atol=1e-6)

    def test_precompute_vectors_and_return_isolated_copy(self):
        archive = self.archive()
        archive.add(Message(0, "user", "alpha", "original", 9))
        archive.encoder.encode.assert_called_once()
        vector = archive.get_embedding("0:0000")
        np.testing.assert_array_equal(vector, [1, 0])
        vector[:] = 0
        np.testing.assert_array_equal(archive.get_embedding("0:0000"), [1, 0])
        self.assertEqual(archive.get(0).n_tokens, 9)

    def test_cosine_order_scores_and_candidate_metadata(self):
        archive = self.archive()
        for source_id, text in enumerate(["gamma", "beta", "alpha"]):
            archive.add(Message(source_id, "user", text, "original"))
        records = archive.semantic_search("question", k=3)
        self.assertEqual([r.source_id for r in records], [2, 1, 0])
        self.assertEqual([r.score for r in records], [1.0, 0.0, -1.0])
        self.assertEqual(records[0].chunk_id, "2:0000")
        self.assertEqual(records[0].timestamp, "original")
        records[0].text = "changed outside"
        self.assertEqual(archive.get_chunks(2)[0].text, "alpha")
        self.assertEqual(archive.get_chunks(2)[0].score, 0.0)

    def test_future_and_recent_source_filters_run_before_ranking(self):
        archive = self.archive()
        for source_id, text in enumerate(["gamma", "beta", "alpha"]):
            archive.add(Message(source_id, "user", text, "time"))
        records = archive.semantic_search("question", k=1, before_msg_id=2, exclude_ids={1})
        self.assertEqual([r.source_id for r in records], [0])
        self.assertEqual(records[0].score, -1.0)

    def test_empty_results_do_not_encode_question(self):
        archive = self.archive()
        self.assertEqual(archive.semantic_search("question"), [])
        archive.encoder.encode.assert_not_called()
        archive.add(Message(0, "user", "alpha", "time"))
        archive.encoder.encode.reset_mock()
        for kwargs in ({"k": 0}, {"before_msg_id": 0}, {"exclude_ids": {0}}):
            self.assertEqual(archive.semantic_search("question", **kwargs), [])
        self.assertEqual(archive.semantic_search(" \n"), [])
        archive.encoder.encode.assert_not_called()

    def test_invalid_k_and_unconfigured_encoder(self):
        archive = self.archive()
        for value in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                archive.semantic_search("question", k=value)
        with self.assertRaisesRegex(RuntimeError, "encoder"):
            MessageArchive(self.tokenizer).semantic_search("question")

    def test_failed_embedding_add_is_atomic(self):
        archive = self.archive()
        archive.encoder.encode.side_effect = RuntimeError("encoder failed")
        with self.assertRaisesRegex(RuntimeError, "encoder failed"):
            archive.add(Message(0, "user", "alpha", "time"))
        self.assertEqual(archive.get_chunks(), [])
        with self.assertRaises(KeyError):
            archive.get(0)
        with self.assertRaises(KeyError):
            archive.get_embedding("0:0000")

    def test_invalid_vectors_rejected(self):
        archive = self.archive()
        for values in ([[0, 0]], [[float("nan"), 1]], [[1, 2, 3]]):
            archive.encoder.encode.side_effect = None
            archive.encoder.encode.return_value = np.asarray(values)
            with self.assertRaises(ValueError):
                archive.add(Message(0, "user", "alpha", "time"))
            self.assertEqual(archive.get_chunks(), [])

    def test_automatic_prompts_rejected_until_adapter_exists(self):
        encoder = ControlledEncoder(self.tokenizer)
        encoder.default_prompt_name = "query"
        with self.assertRaisesRegex(ValueError, "prompt"):
            encode_texts(encoder, ["alpha"])

    def test_clear_removes_vectors_and_allows_reused_source_ids(self):
        archive = self.archive()
        archive.add(Message(0, "user", "alpha", "time"))
        archive.clear()
        with self.assertRaises(KeyError):
            archive.get_embedding("0:0000")
        archive.add(Message(0, "user", "beta", "new time"))
        np.testing.assert_array_equal(archive.get_embedding("0:0000"), [0, 1])


if __name__ == "__main__":
    unittest.main()
