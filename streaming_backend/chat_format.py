"""Turn chat messages into token ids, one message at a time.

A streaming cache is fed message by message, so we need the exact tokens each
message adds on top of the conversation so far. We get them from the model's own
chat template by rendering the conversation with and without the message and
taking the difference. This works for Llama-3.x (<|start_header_id|>...<|eot_id|>)
and ChatML models (<|im_start|>...<|im_end|>, e.g. SmolLM2 for laptop tests).
"""
from __future__ import annotations

from typing import Dict, List


class ChatFormat:
    def __init__(self, tokenizer, template_kwargs=None):
        if getattr(tokenizer, "chat_template", None) is None:
            raise ValueError("tokenizer has no chat template; use an *-Instruct model")
        self.tok = tokenizer
        # e.g. {"date_string": "20 Nov 2026"}: Llama-3.2's template otherwise writes *today's* date
        # into the system prompt, which would change the pinned prefix from day to day.
        self.template_kwargs = dict(template_kwargs or {})
        self._probe_system = {"role": "system", "content": "S"}
        self._probe_user = {"role": "user", "content": "U"}
        self._gen_prompt_ids: List[int] = []
        a = self._render([self._probe_system, self._probe_user])
        b = self._render([self._probe_system, self._probe_user], add_generation_prompt=True)
        self._gen_prompt_ids = self.encode(self._suffix(a, b))

    # ------------------------------------------------------------------ helpers
    def _render(self, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            **self.template_kwargs)

    @staticmethod
    def _suffix(prefix: str, full: str) -> str:
        if not full.startswith(prefix):
            raise ValueError("chat template is not prefix-stable; cannot split it into per-message tokens")
        return full[len(prefix):]

    def encode(self, text: str) -> List[int]:
        # add_special_tokens=False: the template text already contains <|begin_of_text|> etc.
        return self.tok(text, add_special_tokens=False)["input_ids"]

    # ------------------------------------------------------------------ public
    def system_ids(self, system_prompt: str) -> List[int]:
        """BOS + system block. This is what gets pinned in the protected prefix."""
        return self.encode(self._render([{"role": "system", "content": system_prompt}]))

    def message_ids(self, role: str, content: str) -> List[int]:
        """Tokens one user/assistant message adds to the conversation (header + text + end-of-turn)."""
        base = [self._probe_system]
        if role == "assistant":
            base = base + [self._probe_user]
        a = self._render(base)
        b = self._render(base + [{"role": role, "content": content}])
        return self.encode(self._suffix(a, b))

    def generation_prompt_ids(self) -> List[int]:
        """The assistant header that asks the model to start answering."""
        return list(self._gen_prompt_ids)
