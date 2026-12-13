"""Streaming chat backend: model + StreamingLLM cache + evidence insertion + timing.

This is the "backend" box of the proposal (Zeno's part):

  Step 1  StreamingLLM cache with the system prompt pinned in the protected prefix
  Step 2  evidence insertion: snapshot -> append evidence + question -> greedy answer
          -> restore snapshot -> append only question + answer
  Step 3  per-answer measurements: displaced tokens, history tokens left at the first
          answer token, time to first token split into retrieval and prefill, peak memory

Retrieval (Heyi) and evidence selection/packing (Caleb) plug in from outside:
  * archive:   backend.on_message_added / on_message_evicted callbacks receive `Message`s
  * retriever: any function  retriever(RetrievalRequest) -> List[EvidenceRecord]
"""
from __future__ import annotations

import time
from collections import Counter, OrderedDict
from datetime import datetime
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Union

import torch

from .cache import CacheSnapshot, RopeRotator, StreamingKVCache
from .chat_format import ChatFormat
from .records import AnswerResult, AnswerStats, EvidenceRecord, Message, RetrievalRequest

# Tags stored per cached token (see StreamingKVCache.tags). Non-negative tags are msg_ids.
TAG_SYSTEM = -1     # system prompt / sink tokens
TAG_QUESTION = -2   # the question turn being answered (with its evidence), temporary
TAG_ANSWER = -3     # answer tokens while they are generated, temporary

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant in a long conversation. Older messages may be shown to you as "
    "retrieved memory, labeled with their time and speaker. Use them when relevant; if two of them "
    "conflict, trust the more recent one. If you do not know the answer, say that you do not know."
)
# Byte-identical weights to meta-llama/Llama-3.2-3B-Instruct (sha256 of both safetensors shards checked
# 2026-11-25), but not gated, so no Hugging Face login is needed. Only pad-token/config metadata differ.
DEFAULT_MODEL = "unsloth/Llama-3.2-3B-Instruct"

EVIDENCE_HEADER = "Retrieved earlier messages from this conversation (oldest first):"
EVIDENCE_FOOTER = "End of retrieved messages."

Retriever = Callable[[RetrievalRequest], List[EvidenceRecord]]


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def pick_device(device: Optional[str] = None) -> str:
    """'cuda' (NVIDIA) > 'mps' (Apple-silicon GPU) > 'cpu', unless a device is given."""
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_dtype(device: str) -> torch.dtype:
    return torch.float32 if device == "cpu" else torch.bfloat16


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class StreamingChatBackend:
    """One chat session on top of a StreamingLLM cache.

    Args:
        model, tokenizer: a Hugging Face Llama-family *-Instruct model and its tokenizer.
        capacity: C, total KV-cache size in tokens (protected prefix + recent window).
            None = keep everything (the full-history reference condition).
        n_sink: attention-sink tokens kept when the system prompt is not pinned.
        pin_system_prompt: keep the whole system prompt (which starts with BOS, the
            main sink) in the protected prefix, so it is never evicted.
        prefill_chunk: feed long inputs in pieces of this many tokens (each piece evicts
            room for itself first, as in the authors' repo).
        max_new_tokens: answer length limit (greedy decoding).
        evidence_order: "time" (sort evidence by message id, oldest first) or "given"
            (keep the retriever's rank order) - the proposal's time-vs-rank ablation.
        keep_replay: how many pre-question cache snapshots to keep (in CPU RAM) for replay.
        chat_template_kwargs: extra variables for the chat template. For experiments pass
            {"date_string": "20 Nov 2026"} so Llama-3.2's system prompt does not change daily.
        preallocate_cache: write new tokens into spare room in the cache instead of copying the
            whole cache every token (see StreamingKVCache). Off by default.
    """

    def __init__(
        self,
        model,
        tokenizer,
        capacity: Optional[int] = 2048,
        n_sink: int = 4,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        pin_system_prompt: bool = True,
        prefill_chunk: int = 256,
        max_new_tokens: int = 128,
        evidence_order: str = "time",
        keep_replay: int = 8,
        chat_template_kwargs: Optional[dict] = None,
        preallocate_cache: bool = False,
    ):
        self.model = model.eval()
        self.tok = tokenizer
        self.fmt = ChatFormat(tokenizer, chat_template_kwargs)
        self.device = next(model.parameters()).device
        self.rope = RopeRotator(model.model.rotary_emb)
        self.capacity = capacity
        self.n_sink = n_sink
        self.pin_system_prompt = pin_system_prompt
        self.prefill_chunk = prefill_chunk
        self.max_new_tokens = max_new_tokens
        if evidence_order not in ("time", "given"):
            raise ValueError("evidence_order must be 'time' or 'given'")
        self.evidence_order = evidence_order
        self.keep_replay = keep_replay
        self.system_prompt = system_prompt
        self.preallocate_cache = preallocate_cache

        self._peak_bytes = 0
        self.on_message_added: List[Callable[[Message], None]] = []
        self.on_message_evicted: List[Callable[[Message], None]] = []

        stop = set()
        eos = getattr(model.generation_config, "eos_token_id", None)
        if isinstance(eos, int):
            stop.add(eos)
        elif eos is not None:
            stop.update(eos)
        if tokenizer.eos_token_id is not None:
            stop.add(tokenizer.eos_token_id)
        for t in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
            tid = tokenizer.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid != tokenizer.unk_token_id and tid is not None:
                stop.add(tid)
        self.stop_ids: Set[int] = stop

        self.reset(system_prompt)

    # ================================================================== construction
    @classmethod
    def from_pretrained(
        cls,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        attn_implementation: str = "sdpa",
        **kwargs,
    ) -> "StreamingChatBackend":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = pick_device(device)
        if dtype is None:
            dtype = default_dtype(device.split(":")[0])
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, attn_implementation=attn_implementation
        ).to(device)
        return cls(model, tok, **kwargs)

    # ================================================================== session
    def reset(self, system_prompt: Optional[str] = None) -> None:
        """Start a new conversation: empty cache, then the system prompt as the protected prefix."""
        if system_prompt is not None:
            self.system_prompt = system_prompt
        self.cache = StreamingKVCache(self.rope, capacity=self.capacity, n_protected=0,
                                      preallocate=self.preallocate_cache)
        self.messages: Dict[int, Message] = {}
        self._next_id = 0
        self._evicted_ids: Set[int] = set()
        self._transient = False   # True while evidence is temporarily in the cache
        self.replay_points: "OrderedDict[int, tuple]" = OrderedDict()
        self._next_replay = 0
        sys_ids = self.fmt.system_ids(self.system_prompt)
        if self.capacity is not None and len(sys_ids) >= self.capacity // 2:
            raise ValueError(f"system prompt is {len(sys_ids)} tokens; too long for capacity {self.capacity}")
        self._feed(sys_ids, TAG_SYSTEM)
        protected = len(sys_ids) if self.pin_system_prompt else min(self.n_sink, len(sys_ids))
        self.cache.set_protected(protected)

    # ================================================================== low-level feeding
    @torch.no_grad()
    def _feed(self, ids: Sequence[int], tag: int) -> Optional[torch.Tensor]:
        """Append tokens to the cache (evicting the oldest window tokens as needed).

        Returns the logits at the last position (the model's prediction for the next token).
        """
        if len(ids) == 0:
            return None
        chunk = self.prefill_chunk
        if self.capacity is not None:
            chunk = max(1, min(chunk, self.capacity - self.cache.n_protected))
        last = None
        for i in range(0, len(ids), chunk):
            piece = list(ids[i:i + chunk])
            self._handle_evicted(self.cache.evict_for_space(len(piece)))
            self.cache.add_tags([tag] * len(piece))
            position_ids, cache_position = self.cache.positions(len(piece), self.device)
            out = self.model(
                input_ids=torch.tensor([piece], device=self.device),
                past_key_values=self.cache,
                use_cache=True,
                position_ids=position_ids,
                cache_position=cache_position,
                logits_to_keep=1,
            )
            last = out.logits[0, -1]
            self._mem_sample()
        return last

    # ------------------------------------------------------------------ memory accounting
    def _mem_reset(self) -> None:
        self._peak_bytes = 0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self._mem_sample()

    def _mem_sample(self) -> None:
        # PyTorch keeps no peak counter for Apple GPUs, so sample after every forward pass.
        if self.device.type == "mps":
            self._peak_bytes = max(self._peak_bytes, torch.mps.current_allocated_memory())

    def _mem_peak_mb(self) -> Optional[float]:
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 2**20  # exact peak
        if self.device.type == "mps":
            return self._peak_bytes / 2**20                              # sampled peak
        return None

    def _check_idle(self) -> None:
        if self._transient:
            raise RuntimeError("an answer is still streaming (its evidence is in the cache); "
                               "finish iterating it or call .close() on the generator first")

    def _handle_evicted(self, tags: List[int]) -> None:
        if self._transient:  # evidence evictions are undone by restore(); don't tell the archive
            return
        for t in tags:
            if t >= 0 and t not in self._evicted_ids:
                self._evicted_ids.add(t)
                for cb in self.on_message_evicted:
                    cb(self.messages[t])

    # ================================================================== conversation
    def add_message(self, role: str, text: str, timestamp: Optional[str] = None) -> Message:
        """Append one message to the conversation (no generation). Used for history and to commit turns."""
        if role not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        self._check_idle()
        ids = self.fmt.message_ids(role, text)
        msg = Message(self._next_id, role, text, timestamp or _now(), len(ids))
        self._next_id += 1
        self.messages[msg.msg_id] = msg
        for cb in self.on_message_added:  # archive gets the text before any of it can be evicted
            cb(msg)
        self._feed(ids, msg.msg_id)
        return msg

    def answer(self, question: str, **kwargs) -> AnswerResult:
        """Non-streaming version of `answer_stream` (returns only the final result)."""
        result = None
        for item in self.answer_stream(question, **kwargs):
            if isinstance(item, AnswerResult):
                result = item
        return result

    @torch.no_grad()
    def answer_stream(
        self,
        question: str,
        evidence: Optional[List[EvidenceRecord]] = None,
        retriever: Optional[Retriever] = None,
        evidence_budget: Optional[int] = None,
        timestamp: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        commit: bool = True,
        _before_msg_id: Optional[int] = None,
    ) -> Iterator[Union[str, AnswerResult]]:
        """Answer a question, yielding text pieces as they are generated and finally an AnswerResult.

        evidence: records to insert (already selected/packed). Or pass `retriever` instead.
        evidence_budget: E, passed to the retriever. The backend reports the exact tokens used.
        commit: True = live chat (question + answer are appended to the conversation afterwards).
                False = benchmark/replay (the cache is left exactly as it was before the question).
        """
        self._check_idle()
        max_new = max_new_tokens or self.max_new_tokens
        before_id = self._next_id if _before_msg_id is None else _before_msg_id

        # ---- 1. retrieval (timed separately: TTFT = retrieval + prefill)
        t0 = time.perf_counter()
        if retriever is not None:
            req = RetrievalRequest(
                question=question,
                budget_tokens=evidence_budget,
                in_window_ids=self.in_window_ids(),
                before_msg_id=before_id,
                evidence_cost=self.evidence_cost,
            )
            evidence = retriever(req)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        evidence = self.order_evidence(list(evidence or []))

        # ---- 2. snapshot, then insert evidence + question
        snap = self.cache.snapshot()
        cache_len_before = self.cache.get_seq_length()
        history_before = self.history_tokens()
        plain_ids = self.fmt.message_ids("user", question) + self.fmt.generation_prompt_ids()
        turn_ids = self.fmt.message_ids("user", self.user_turn_text(question, evidence)) \
            + self.fmt.generation_prompt_ids()
        evidence_tokens = len(turn_ids) - len(plain_ids) if evidence else 0
        if self.capacity is not None and len(turn_ids) > self.capacity - self.cache.n_protected:
            raise ValueError(
                f"evidence + question ({len(turn_ids)} tokens) do not fit in the recent window "
                f"({self.capacity - self.cache.n_protected} tokens): the evidence would evict itself. Reduce E.")

        self._mem_reset()
        self._transient = True
        try:
            _sync(self.device)
            t1 = time.perf_counter()
            logits = self._feed(turn_ids, TAG_QUESTION)
            next_id = int(torch.argmax(logits))
            _sync(self.device)
            prefill_ms = (time.perf_counter() - t1) * 1000
            history_at_first = self.history_tokens()
            cache_mb = self.cache.nbytes() / 2**20

            # ---- 3. greedy decoding
            gen: List[int] = []
            emitted = ""
            t2 = time.perf_counter()
            while next_id not in self.stop_ids:
                gen.append(next_id)
                text = self.tok.decode(gen, skip_special_tokens=True)
                if not text.endswith("\ufffd"):  # don't emit half of a multi-byte character
                    yield text[len(emitted):]
                    emitted = text
                if len(gen) >= max_new:
                    break
                logits = self._feed([next_id], TAG_ANSWER)
                next_id = int(torch.argmax(logits))
            _sync(self.device)
            decode_ms = (time.perf_counter() - t2) * 1000
            peak_mb = self._mem_peak_mb()
        finally:
            # ---- 4. restore: evidence (and the draft answer) leave the cache
            self.cache.restore(snap, device=self.device)
            self._transient = False

        answer_text = self.tok.decode(gen, skip_special_tokens=True).strip()
        if len(emitted) < len(answer_text):
            yield answer_text[len(emitted):]

        result = AnswerResult(question=question, answer=answer_text, evidence=evidence)
        result.stats = AnswerStats(
            capacity=self.capacity,
            n_protected=self.cache.n_protected,
            cache_len_before=cache_len_before,
            history_tokens_before=history_before,
            history_tokens_at_first_token=history_at_first,
            displaced_tokens=history_before - history_at_first,
            evidence_tokens=evidence_tokens,
            question_tokens=len(plain_ids),
            answer_tokens=len(gen),
            retrieval_ms=retrieval_ms,
            prefill_ms=prefill_ms,
            ttft_ms=retrieval_ms + prefill_ms,
            decode_ms=decode_ms,
            tokens_per_s=(len(gen) - 1) / (decode_ms / 1000) if len(gen) > 1 and decode_ms > 0 else 0.0,
            peak_gpu_mem_mb=peak_mb,
            cache_mb=cache_mb,
            evicted_total=self.cache.evicted_total,
        )

        # ---- 5. commit: append only the plain question and the answer
        if commit:
            if self.keep_replay > 0:
                result.replay_id = self._store_replay_point(snap, question, before_id)
            del snap
            q = self.add_message("user", question, timestamp)
            a = self.add_message("assistant", answer_text, timestamp)
            result.question_msg_id, result.answer_msg_id = q.msg_id, a.msg_id
        yield result

    # ================================================================== replay
    def _store_replay_point(self, snap: CacheSnapshot, question: str, before_id: int) -> int:
        cpu = CacheSnapshot(
            keys=[k.to("cpu") for k in snap.keys], values=[v.to("cpu") for v in snap.values],
            tags=snap.tags, n_protected=snap.n_protected, pos_offset=snap.pos_offset, seen_tokens=snap.seen_tokens,
            evicted_total=snap.evicted_total, peak_len=snap.peak_len,
        )
        rid = self._next_replay
        self._next_replay += 1
        self.replay_points[rid] = (cpu, question, before_id)
        while len(self.replay_points) > self.keep_replay:
            self.replay_points.popitem(last=False)
        return rid

    def replay_stream(self, replay_id: int, **kwargs) -> Iterator[Union[str, AnswerResult]]:
        """Re-ask an earlier question from the cache exactly as it was just before that question.

        Pass `retriever=None` (retrieval off) or a retriever / evidence (retrieval on).
        The live conversation is untouched afterwards.
        """
        if replay_id not in self.replay_points:
            raise KeyError(f"replay point {replay_id} not kept (only the last {self.keep_replay} are)")
        snap, question, before_id = self.replay_points[replay_id]
        live = self.cache.snapshot()
        try:
            self.cache.restore(snap, device=self.device)
            kwargs["commit"] = False
            yield from self.answer_stream(question, _before_msg_id=before_id, **kwargs)
        finally:
            self.cache.restore(live, device=self.device)

    def replay(self, replay_id: int, **kwargs) -> AnswerResult:
        result = None
        for item in self.replay_stream(replay_id, **kwargs):
            if isinstance(item, AnswerResult):
                result = item
        return result

    # ================================================================== evidence formatting
    def order_evidence(self, records: List[EvidenceRecord]) -> List[EvidenceRecord]:
        if self.evidence_order == "time":
            return sorted(records, key=lambda r: (r.source_id, r.chunk_id or ""))
        return records

    @staticmethod
    def evidence_line(r: EvidenceRecord) -> str:
        return f"[#{r.source_id} | {r.timestamp} | {r.speaker}] {r.text.strip()}"

    def evidence_block(self, records: List[EvidenceRecord]) -> str:
        if not records:
            return ""
        lines = [EVIDENCE_HEADER] + [self.evidence_line(r) for r in records] + [EVIDENCE_FOOTER]
        return "\n".join(lines)

    def user_turn_text(self, question: str, records: List[EvidenceRecord]) -> str:
        if not records:
            return question
        return self.evidence_block(records) + "\n\n" + question

    def count_tokens(self, text: str) -> int:
        return len(self.fmt.encode(text))

    def evidence_cost(self, records: List[EvidenceRecord]) -> int:
        """Tokens the evidence block will occupy (for packing into budget E).

        Matches the number reported as `stats.evidence_tokens` up to a token or two of
        tokenizer boundary effects; the reported number is the exact one.
        """
        if not records:
            return 0
        return self.count_tokens(self.evidence_block(self.order_evidence(list(records))) + "\n\n")

    # ================================================================== cache inspection
    def history_tokens(self) -> int:
        """Conversation-history tokens currently in the cache (excludes system/sinks/question/evidence)."""
        return sum(1 for t in self.cache.tags if t >= 0)

    def window_coverage(self) -> Dict[int, float]:
        """msg_id -> fraction of that message's tokens still in the cache (only messages with >0)."""
        counts = Counter(t for t in self.cache.tags if t >= 0)
        return {mid: c / max(1, self.messages[mid].n_tokens) for mid, c in counts.items()}

    def in_window_ids(self) -> Set[int]:
        """msg_ids whose tokens are all still in the cache (retrieval should skip these)."""
        return {mid for mid, frac in self.window_coverage().items() if frac >= 1.0}

    def evicted_ids(self) -> Set[int]:
        return set(self._evicted_ids)

    def status(self) -> Dict[str, object]:
        """Numbers for the UI status panel."""
        return {
            "cache_len": self.cache.get_seq_length(),
            "capacity": self.capacity,
            "protected": self.cache.n_protected,
            "history_tokens": self.history_tokens(),
            "messages": len(self.messages),
            "messages_fully_in_window": len(self.in_window_ids()),
            "messages_evicted": len(self._evicted_ids),
            "tokens_evicted": self.cache.evicted_total,
            "tokens_seen": self.cache._seen_tokens,
            "cache_mb": round(self.cache.nbytes() / 2**20, 1),
        }
