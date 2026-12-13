"""One local conversation. Share model weights between tabs, never caches or archives."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path

from streaming_backend.selection_pipeline import make_production_adapter

CASE = json.loads((Path(__file__).with_name("storage_unit.json")).read_text(encoding="utf-8"))
CAPACITY = 2048
BUDGET = 256
MODEL = "unsloth/Llama-3.2-3B-Instruct"
MODEL_REV = "006f5dcd1393c3add266de40994ba96225e9689d"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def model_paths(prepare=False):
    from huggingface_hub import snapshot_download
    common = ["*.json", "*.safetensors", "*.jinja", "tokenizer.model", "vocab.txt"]
    return tuple(snapshot_download(repo_id=name, revision=revision, allow_patterns=common,
                                   ignore_patterns=["onnx/*", "openvino/*"], local_files_only=not prepare)
                 for name, revision in ((MODEL, MODEL_REV), (ENCODER, ENCODER_REV)))


def make_factory(device, tiny=False):
    import torch
    from streaming_backend.backend import StreamingChatBackend

    settings = dict(capacity=CAPACITY, keep_replay=1, max_new_tokens=128,
                    chat_template_kwargs={"date_string": "20 Nov 2026"})
    if tiny:
        from evaluation.tiny import HashingEncoder, tiny_model, tiny_tokenizer
        tok = tiny_tokenizer()
        model, encoder = tiny_model(tok), HashingEncoder()
        settings["max_new_tokens"] = 4
        label = "CPU wiring test · tiny random model"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from streaming_backend.embeddings import load_embedding_model
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch installation.")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS unavailable in this PyTorch installation.")
        model_path, encoder_path = model_paths()
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        dtype = torch.float16 if device == "cuda" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, attn_implementation="sdpa", local_files_only=True,
        ).to(device).eval()
        encoder = load_embedding_model(encoder_path, device="cpu", local_files_only=True)
        hardware = torch.cuda.get_device_name(device) if device == "cuda" else "Apple MPS"
        label = f"Llama 3.2 3B Instruct · {hardware} · {str(dtype).split('.')[-1]} · MiniLM on CPU"

    def new_session():
        backend = StreamingChatBackend(model, tok, **settings)
        return Session(make_production_adapter(backend, encoder=encoder, evidence_budget=BUDGET))

    return new_session, label


class Session:
    def __init__(self, adapter):
        self.adapter = adapter
        self.chat = []
        self.replay_id = None
        self.last_question = ""
        self.case_sources = {}

    def reset(self):
        self.adapter.reset()
        self.chat.clear()
        self.replay_id = None
        self.last_question = ""
        self.case_sources.clear()

    def load_case(self, progress=None):
        self.reset()
        backend = self.adapter.backend
        try:
            messages = CASE["messages"]
            for index, row in enumerate(messages, 1):
                msg = backend.add_message(row["role"], row["text"], row["timestamp"])
                if row["external_id"] in CASE["gold_source_ids"]:
                    self.case_sources[row["external_id"]] = msg.msg_id
                if progress and (index % 20 == 0 or index == len(messages)):
                    progress(index / len(messages), desc=f"Loading history · {index}/{len(messages)}")
            coverage = backend.window_coverage()
            if set(self.case_sources) != set(CASE["gold_source_ids"]) or any(
                coverage.get(mid, 0) > 0 for mid in self.case_sources.values()
            ):
                raise RuntimeError("The correction must exist in the archive and be fully evicted before replay.")
            for mid in self.case_sources.values():
                self.adapter.retriever.archive.get(mid)
        except BaseException:
            self.reset()
            raise
        return backend.status()

    def send(self, question, use_retrieval):
        question = question.strip()
        if not question:
            raise ValueError("Enter a question.")
        with closing(self.adapter.send(question, use_retrieval)) as stream:
            for update in stream:
                if update.done:
                    self.replay_id = update.replay_id
                    self.last_question = question
                    self.chat.extend([{"role": "user", "content": question},
                                      {"role": "assistant", "content": update.text}])
                yield update

    def replay(self, use_retrieval):
        if self.replay_id is None:
            raise ValueError("Send a question before comparing it.")
        return self.adapter.replay(self.replay_id, use_retrieval)
