"""LoCoMo: pinned download, conversion to the normalized schema, audit, frozen split. Torch-free.

Source: https://github.com/snap-research/locomo (``data/locomo10.json``), CC BY-NC 4.0
(``LICENSE.txt`` in the upstream repository). Non-commercial research use only; the data is
NOT committed to this repository. Pinned revision and checksum live in ``configs/locomo_manifest.json``.

Upstream structure (inspected at revision 3eb6f2c, 10 conversations, 1,986 QA):
  sample["conversation"]: speaker_a, speaker_b, session_<n>_date_time, session_<n>: list of turns
      {speaker, dia_id "D<session>:<turn>", text, optional img_url / blip_caption / query}
  sample["qa"]: {question, answer (str|int; absent for category 5), evidence [dia_id...],
      category 1..5, adversarial_answer (category 5 only)}
  sample["event_summary" | "observation" | "session_summary"]: generated summaries - NEVER indexed.

Conversion choices (documented in docs/CALEB_HANDOFF.md):
  * Messages are the dialogue turns only, in session order. Text is ``"<speaker>: <text>"`` so speaker
    names survive the user/assistant role mapping (speaker_a -> user, speaker_b -> assistant).
    Shared photos append ``" [shares a photo: <blip_caption>]"`` - the caption is the observed image
    description in the upstream evaluation prompts; the image URL and search query are dropped.
  * Timestamp = the session's ``date_time`` string (turn-level times do not exist upstream).
  * external_id = dia_id. History cutoff = the full observed conversation (upstream defines no
    question-specific cutoff), identical for every condition.
  * Category names follow the upstream evaluation code: 1 multi-hop, 2 temporal, 3 open-domain,
    4 single-hop, 5 adversarial. Category 5 is scored as UNANSWERABLE (proposal): answerable=False,
    gold_answers=[], its evidence and adversarial_answer kept in ``raw`` only.
  * Category 3 answers containing ';' get each part as an extra alias (upstream uses only the first
    part); category 1 keeps comma parts in raw["answer_parts"] for upstream-style secondary F1.
  * Evidence strings: a well-formed ``D<int>:<int>`` is used as-is. A string holding several
    well-formed IDs separated by ';' or spaces is split (audit kind ``compound_evidence_split``).
    Anything else (e.g. ``"D"``, ``"D:11:26"``) and IDs absent from the dialogue are dropped from
    gold_source_ids and recorded as audit entries - never repaired by guessing.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .datasets import SCHEMA_VERSION, Conversation, Dataset, Question, Turn

UPSTREAM_REPO = "https://github.com/snap-research/locomo"
RAW_URL = "https://raw.githubusercontent.com/snap-research/locomo/{rev}/{path}"
DATA_PATH = "data/locomo10.json"
CATEGORY_NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop", 5: "adversarial"}
_DIA = re.compile(r"D\d+:\d+")


def fetch_locomo(dest_dir: str, revision: str, expected_sha256: Optional[str] = None) -> str:
    """Download ``data/locomo10.json`` and ``LICENSE.txt`` at a pinned commit; verify the checksum."""
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, "locomo10.json")
    for path, local in ((DATA_PATH, out), ("LICENSE.txt", os.path.join(dest_dir, "LICENSE.txt"))):
        if not os.path.exists(local):
            tmp = local + ".part"
            urllib.request.urlretrieve(RAW_URL.format(rev=revision, path=path), tmp)
            os.replace(tmp, local)
    if expected_sha256:
        got = hashlib.sha256(open(out, "rb").read()).hexdigest()
        if got != expected_sha256:
            raise ValueError(f"locomo10.json sha256 {got} != pinned {expected_sha256}")
    return out


def _sessions(conv: Dict[str, Any]) -> List[Tuple[int, str, List[Dict[str, Any]]]]:
    out = []
    for k, v in conv.items():
        m = re.fullmatch(r"session_(\d+)", k)
        if m and isinstance(v, list):
            out.append((int(m.group(1)), conv.get(f"session_{m.group(1)}_date_time", ""), v))
    return sorted(out)


def turn_text(turn: Dict[str, Any]) -> str:
    text = f"{turn['speaker']}: {turn['text']}"
    if turn.get("blip_caption"):
        text += f" [shares a photo: {turn['blip_caption']}]"
    return text


def parse_evidence(items: List[Any]) -> Tuple[List[str], List[Tuple[str, str]]]:
    """(well-formed dia_ids in order, [(raw_item, issue)]). Splits compound strings of valid IDs."""
    ids: List[str] = []
    issues: List[Tuple[str, str]] = []
    for item in items or []:
        s = str(item).strip()
        if _DIA.fullmatch(s):
            ids.append(s)
            continue
        parts = [p for p in re.split(r"[;,\s]+", s) if p]
        if len(parts) > 1 and all(_DIA.fullmatch(p) for p in parts):
            ids.extend(parts)
            issues.append((s, "compound_evidence_split"))
        else:
            issues.append((s, "malformed_evidence"))
    return list(dict.fromkeys(ids)), issues


def convert(raw: List[Dict[str, Any]], split_of: Dict[str, str], source: Optional[Dict[str, Any]] = None) -> Dataset:
    """Upstream JSON -> normalized ``Dataset``. ``split_of`` maps sample_id -> "dev"/"test"."""
    convs: Dict[str, Conversation] = {}
    questions: List[Question] = []
    audit: List[Dict[str, Any]] = []
    for sample in raw:
        cid = sample["sample_id"]
        c = sample["conversation"]
        roles = {c["speaker_a"]: "user", c["speaker_b"]: "assistant"}
        turns: List[Turn] = []
        for _, date_time, session in _sessions(c):
            for t in session:
                if t["speaker"] not in roles:
                    audit.append({"kind": "unknown_speaker", "conversation_id": cid, "question_id": None,
                                  "detail": f"{t.get('dia_id')}: {t['speaker']}"})
                turns.append(Turn(roles.get(t["speaker"], "user"), turn_text(t), date_time,
                                  t["dia_id"], t["speaker"]))
        split = split_of.get(cid)
        convs[cid] = Conversation(cid, turns, split)
        known = {t.external_id for t in turns}
        for i, qa in enumerate(sample["qa"]):
            qid = f"q{i:04d}"
            cat = qa["category"]
            ev, issues = parse_evidence(qa.get("evidence", []))
            for item, issue in issues:
                audit.append({"kind": issue, "conversation_id": cid, "question_id": qid, "detail": item})
            missing = [e for e in ev if e not in known]
            for e in missing:
                audit.append({"kind": "unknown_gold_source", "conversation_id": cid, "question_id": qid, "detail": e})
            ev = [e for e in ev if e in known]
            raw_fields = {k: v for k, v in qa.items()}
            if cat == 5:
                gold, gold_ids, answerable = [], [], False
                raw_fields["distractor_source_ids"] = ev
            else:
                ans = qa.get("answer")
                if ans is None or not str(ans).strip():
                    audit.append({"kind": "missing_answer", "conversation_id": cid, "question_id": qid, "detail": ""})
                    gold = []
                else:
                    gold = [str(ans).strip()]
                    if cat == 3 and ";" in gold[0]:
                        gold += [p.strip() for p in gold[0].split(";") if p.strip()]
                    if cat == 1:
                        raw_fields["answer_parts"] = [p.strip() for p in gold[0].split(",") if p.strip()]
                gold_ids, answerable = ev, True
                if not ev:
                    audit.append({"kind": "missing_gold_source", "conversation_id": cid, "question_id": qid, "detail": ""})
            questions.append(Question(
                question_id=qid, conversation_id=cid, question=qa["question"], gold_answers=gold,
                gold_source_ids=gold_ids, answerable=answerable, category=CATEGORY_NAMES.get(cat, f"cat{cat}"),
                split=split or "unassigned", raw_category=cat, history_cutoff=None, raw=raw_fields,
            ))
    return Dataset("locomo", convs, questions, False, dict(source or {}), audit, SCHEMA_VERSION)


def make_split(conversation_ids: List[str], n_dev: int = 2, seed: int = 0) -> Dict[str, str]:
    """Deterministic conversation-level split: sort IDs, shuffle with ``seed``, first ``n_dev`` = dev."""
    ids = sorted(conversation_ids)
    random.Random(seed).shuffle(ids)
    return {cid: ("dev" if i < n_dev else "test") for i, cid in enumerate(ids)}


def load_split(path: str) -> Dict[str, str]:
    with open(path) as f:
        d = json.load(f)
    return {cid: split for split, ids in d["splits"].items() for cid in ids}
