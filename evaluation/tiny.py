"""Offline stand-ins for tests and ``--tiny`` runs: no downloads, CPU, deterministic.

* ``tiny_tokenizer()``: a byte-level BPE fast tokenizer trained in-process, with a ChatML template
  (prefix-stable, so ``ChatFormat`` can split it per message; fast, so the archive gets offsets).
* ``tiny_model(tokenizer)``: a random 2-layer Llama (answers are gibberish by design).
* ``HashingEncoder``: a bag-of-words hashing encoder with the SentenceTransformer surface that
  ``streaming_backend.embeddings.encode_texts`` uses. Similar wording -> similar vectors.

Results produced with these are plumbing checks only and must never be reported as model results.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Dict, List

import numpy as np

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

_CORPUS = [
    "My gym locker code is 4719 and the gym closes at nine on Tuesday.",
    "The dentist appointment moved from Tuesday to Thursday at 3:30 pm.",
    "Retrieved earlier messages from this conversation (oldest first): End of retrieved messages.",
    "user assistant system You are a helpful assistant. I do not know. What is my favorite color?",
    "Alice met Bob in Paris in May 2023; Carol has a cat named Mochi and a rabbit named Biscuit.",
    "0 1 2 3 4 5 6 7 8 9 10 11 12 123 2023 2024 January February March April June July August",
    "the a an and or but of to in on at for with by from is are was were be it this that",
    # The backend's default system prompt (copied, not imported, to keep this module torch-free).
    "You are a helpful assistant in a long conversation. Older messages may be shown to you as "
    "retrieved memory, labeled with their time and speaker. Use them when relevant; if two of them "
    "conflict, trust the more recent one. If you do not know the answer, say that you do not know.",
]


@lru_cache(maxsize=1)
def _trained_tokenizer_json() -> str:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=800, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    tok.train_from_iterator(_CORPUS * 4, trainer=trainer)
    return tok.to_str()


def tiny_tokenizer():
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    t = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(_trained_tokenizer_json()),
        eos_token="<|im_end|>", bos_token="<|endoftext|>", pad_token="<|endoftext|>",
    )
    t.chat_template = CHATML
    return t


def tiny_model(tokenizer, seed: int = 0, layers: int = 2):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=65536,
        rope_theta=500000.0, eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return LlamaForCausalLM(cfg).eval()


def tiny_backend(capacity=512, max_new_tokens=6, **kwargs):
    """A ``StreamingChatBackend`` on the tiny model (CPU). Short answers keep tests fast."""
    from streaming_backend.backend import StreamingChatBackend

    tok = tiny_tokenizer()
    return StreamingChatBackend(tiny_model(tok), tok, capacity=capacity, max_new_tokens=max_new_tokens,
                                **kwargs)


class _WordTokenizer:
    def __call__(self, texts, **kwargs) -> Dict[str, List[List[int]]]:
        return {"input_ids": [[0] + [1] * len(text.split()) + [2] for text in texts]}


class HashingEncoder:
    """Deterministic bag-of-words encoder (sha1 feature hashing), unit-normalized rows."""

    _WORD = re.compile(r"[a-z0-9]+")

    def __init__(self, dimension: int = 256, max_seq_length: int = 256):
        self.dimension = dimension
        self.max_seq_length = max_seq_length
        self.tokenizer = _WordTokenizer()
        self.default_prompt_name = None
        self.calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dimension, dtype=np.float32)
        for w in self._WORD.findall(text.lower()):
            h = int.from_bytes(hashlib.sha1(w.encode()).digest()[:8], "little")
            v[h % self.dimension] += 1.0 if (h >> 63) & 1 == 0 else -1.0
        if not v.any():
            v[0] = 1.0
        return v / np.linalg.norm(v)

    def encode(self, texts, **kwargs) -> np.ndarray:
        self.calls += 1
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)
