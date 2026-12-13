"""Benchmark runner: prefix reuse, condition execution, state checks, JSONL checkpoints, resume, merge.

One process = one model + one bounded backend (+ a full-history backend sharing the same weights,
only when the full-history reference is requested) + one session archive. Never run two workers on
one device. Per conversation (or per distinct history cutoff), the history is fed ONCE; every
question-condition then calls ``backend.answer(..., commit=False)``, which restores the
pre-question cache, and the runner asserts that the cache, coverage, transcript and archive are
unchanged after every answer. Generated answers never enter the history.

Rows: one JSON line per attempted (question, condition), flushed immediately, keyed by
``(run_id, dataset, conversation_id, question_id, condition_id)``. Failures (OOM, does-not-fit,
exceptions, missing data) are rows with ``status`` "failed"/"skipped" and a ``failure_code`` - they
are never scored as wrong answers and never silently dropped.
"""
from __future__ import annotations

import datetime as _dt
import glob
import json
import os
import subprocess
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from streaming_backend.archive import MessageArchive
from streaming_backend.records import EvidenceRecord
from streaming_backend.selection import SelectionConfig, pack_greedy
from streaming_backend.selection_pipeline import (
    QueryAwareRetriever, QuestionDoesNotFit, attach_archive, effective_budget, question_aware_cost, window_room,
)

from . import metrics as M
from .config import stable_hash
from .conditions import Condition
from .datasets import Dataset, Question, valid_gold_ids

ROW_KEY = ("run_id", "dataset", "conversation_id", "question_id", "condition_id")


class ManifestMismatch(RuntimeError):
    pass


class StateDrift(RuntimeError):
    pass


def row_key(row: Dict[str, Any]) -> Tuple:
    return tuple(row[k] for k in ROW_KEY)


def git_head() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def shard_conversations(conv_ids: Sequence[str], shard_index: int, shard_count: int) -> List[str]:
    if not 0 <= shard_index < shard_count:
        raise ValueError("need 0 <= shard_index < shard_count")
    return [c for i, c in enumerate(sorted(conv_ids)) if i % shard_count == shard_index]


def plan_jobs(ds: Dataset, questions: Sequence[Question], conditions: Sequence[Condition],
              shard_index: int = 0, shard_count: int = 1) -> List[Tuple[Question, Condition]]:
    convs = shard_conversations(sorted({q.conversation_id for q in questions}), shard_index, shard_count)
    keep = set(convs)
    return [(q, c) for q in questions if q.conversation_id in keep for c in conditions]


def _is_oom(e: BaseException) -> bool:
    name = type(e).__name__
    return "OutOfMemory" in name or "out of memory" in str(e).lower()


def _state(backend, archive) -> Tuple:
    return (backend.cache.get_seq_length(), tuple(backend.cache.tags), tuple(sorted(backend.window_coverage().items())),
            len(backend.messages), backend._next_id, len(archive.get_chunks()) if archive is not None else None,
            backend.cache.evicted_total)


@dataclass
class RunSpec:
    run_id: str
    dataset_name: str
    data_path: str
    data_hash: str
    config: Dict[str, Any]
    config_hash: str
    model_id: str
    split: Optional[str]
    limit: Optional[int]
    shard_index: int = 0
    shard_count: int = 1

    def manifest(self, conditions: Sequence[Condition], expected: int) -> Dict[str, Any]:
        return {
            "run_id": self.run_id, "dataset": self.dataset_name, "data_path": self.data_path,
            "data_hash": self.data_hash, "config_hash": self.config_hash, "model_id": self.model_id,
            "split": self.split, "limit": self.limit, "shard_index": self.shard_index,
            "shard_count": self.shard_count, "conditions": [c.condition_id for c in conditions],
            "expected_rows": expected, "git_head": git_head(), "config": self.config,
        }


MATCH_FIELDS = ("run_id", "dataset", "data_hash", "config_hash", "model_id", "split", "limit",
                "shard_index", "shard_count", "conditions", "questions_hash")


class BenchmarkRunner:
    def __init__(self, spec: RunSpec, ds: Dataset, conditions: Sequence[Condition], output_dir: str, *,
                 backend, encoder, full_backend_factory: Optional[Callable[[], Any]] = None,
                 resume: bool = False, retry_failed: bool = False, log: Callable[[str], None] = print):
        self.spec, self.ds, self.conditions = spec, ds, list(conditions)
        self.out = output_dir
        self.backend = backend
        self.full_backend_factory = full_backend_factory
        self.full_backend = None
        self.resume, self.retry_failed, self.log = resume, retry_failed, log
        rc = spec.config["retrieval"]
        self.archive = MessageArchive(backend.tok, encoder=encoder, max_tokens=rc["chunk_tokens"],
                                      overlap_tokens=rc["chunk_overlap"])
        # The runner owns the backend's archive callbacks: drop archives left by an earlier runner on the
        # same backend (e.g. tuning several datasets in one process), which would reject re-fed msg_ids.
        backend.on_message_added[:] = [cb for cb in backend.on_message_added
                                       if not isinstance(getattr(cb, "__self__", None), MessageArchive)]
        attach_archive(backend, self.archive)
        self._retrievers: Dict[str, QueryAwareRetriever] = {}
        os.makedirs(output_dir, exist_ok=True)
        tag = f"shard{spec.shard_index:03d}of{spec.shard_count:03d}"
        self.rows_path = os.path.join(output_dir, f"rows_{tag}.jsonl")
        self.manifest_path = os.path.join(output_dir, f"manifest_{tag}.json")

    # ------------------------------------------------------------------ retrievers
    def retriever(self, cond: Condition) -> QueryAwareRetriever:
        r = self._retrievers.get(cond.condition_id)
        if r is None:
            rc = self.spec.config["retrieval"]
            r = QueryAwareRetriever(self.archive, cond.selection_config or SelectionConfig(), mode=cond.mode,
                                    k=rc["k"], per_ranker_k=rc["per_ranker_k"], rrf_constant=rc["rrf_constant"],
                                    backend=self.backend)
            self._retrievers[cond.condition_id] = r
        return r

    # ------------------------------------------------------------------ resume / manifest
    def _prepare_output(self, jobs) -> set:
        manifest = self.spec.manifest(self.conditions, len(jobs))
        manifest["questions_hash"] = stable_hash(sorted({(q.conversation_id, q.question_id) for q, _ in jobs}))
        done = set()
        if os.path.exists(self.manifest_path):
            if not self.resume:
                raise ManifestMismatch(f"{self.manifest_path} exists; pass --resume or use a new output dir")
            old = json.load(open(self.manifest_path))
            diff = {k: (old.get(k), manifest.get(k)) for k in MATCH_FIELDS if old.get(k) != manifest.get(k)}
            if diff:
                raise ManifestMismatch(f"cannot resume: manifest differs in {diff}")
            for row in read_rows(self.rows_path):
                if row["status"] == "ok" or not self.retry_failed:
                    done.add(row_key(row))
        else:
            json.dump(manifest, open(self.manifest_path, "w"), indent=1, default=str)
        return done

    # ------------------------------------------------------------------ history
    def _feed(self, backend, turns, with_archive: bool) -> Dict[str, int]:
        backend.reset()
        if with_archive:
            self.archive.clear()
        mapping = {}
        for t in turns:
            m = backend.add_message(t.role, t.text, t.timestamp)
            mapping[t.external_id] = m.msg_id
        return mapping

    # ------------------------------------------------------------------ main loop
    def run(self, questions: Sequence[Question], warmup: int = 1) -> Dict[str, Any]:
        jobs = plan_jobs(self.ds, questions, self.conditions, self.spec.shard_index, self.spec.shard_count)
        done = self._prepare_output(jobs)
        by_prefix: Dict[Tuple[str, Optional[int]], List[Question]] = defaultdict(list)
        seen_q = set()
        for q, _ in jobs:  # unique questions, file order, grouped by shared history prefix
            if (q.conversation_id, q.question_id) not in seen_q:
                seen_q.add((q.conversation_id, q.question_id))
                by_prefix[(q.conversation_id, q.history_cutoff)].append(q)
        warm_left = warmup
        t_start = time.perf_counter()
        with open(self.rows_path, "a") as fh:
            for (cid, cutoff), qs in by_prefix.items():
                pending = [q for q in qs if any((self.spec.run_id, self.spec.dataset_name, cid, q.question_id,
                                                 c.condition_id) not in done for c in self.conditions)]
                if not pending:
                    continue
                turns = self.ds.history(qs[0])
                t0 = time.perf_counter()
                mapping = self._feed(self.backend, turns, with_archive=True)
                feed_s = time.perf_counter() - t0
                self.log(f"[{cid}] fed {len(turns)} turns in {feed_s:.1f}s; cache {self.backend.cache.get_seq_length()}"
                         f" tokens; {len(pending)} questions")
                full_mapping = None
                if any(c.kind == "full_history" for c in self.conditions):
                    if self.full_backend is None and self.full_backend_factory is not None:
                        self.full_backend = self.full_backend_factory()
                    if self.full_backend is not None:
                        try:
                            full_mapping = self._feed(self.full_backend, turns, with_archive=False)
                        except Exception as e:  # e.g. OOM on a long conversation: recorded per row below
                            self.log(f"[{cid}] full-history prefill failed: {type(e).__name__}: {e}")
                            full_mapping = e
                            self.full_backend.reset()
                if warm_left > 0:
                    self._warmup(pending[0])
                    warm_left -= 1
                for qi, q in enumerate(pending):
                    tq = time.perf_counter()
                    n_rows = Counter()
                    for row in self._run_question(q, qi, mapping, full_mapping, turns, done, feed_s):
                        fh.write(json.dumps(row, default=str) + "\n")
                        fh.flush()
                        n_rows[row["status"]] += 1
                    self.log(f"[{cid}] {qi + 1}/{len(pending)} {q.question_id}: {dict(n_rows)} "
                             f"in {time.perf_counter() - tq:.1f}s")
                if self.full_backend is not None:
                    self.full_backend.reset()  # free the long cache between conversations
        summary = summarize(read_rows(self.rows_path), jobs, self.spec)
        summary["elapsed_s"] = time.perf_counter() - t_start
        json.dump(summary, open(os.path.join(self.out, f"summary_shard{self.spec.shard_index:03d}.json"), "w"),
                  indent=1, default=str)
        return summary

    def _warmup(self, q: Question) -> None:
        """Untimed throwaway answers (no retrieval, then one retrieval mode). Rows are not written."""
        before = _state(self.backend, self.archive)
        self.backend.answer(q.question, commit=False, max_new_tokens=4)
        retr = [c for c in self.conditions if c.kind == "retrieval"]
        if retr:
            self.backend.answer(q.question, retriever=self.retriever(retr[0]), evidence_budget=retr[0].budget,
                                commit=False, max_new_tokens=4)
        if _state(self.backend, self.archive) != before:
            raise StateDrift("warm-up changed the session state")

    # ------------------------------------------------------------------ one question
    def _run_question(self, q: Question, qi: int, mapping: Dict[str, int], full_mapping, turns, done, feed_s):
        ds_name = self.spec.dataset_name
        good, invalid = valid_gold_ids(self.ds, q)
        gold_msg = sorted(mapping[g] for g in good)
        coverage = self.backend.window_coverage()
        meta_ok = not invalid and (not q.answerable or bool(good))
        strat = M.classify_stratum(q.answerable, gold_msg, coverage, metadata_ok=meta_ok)
        n_tok = {m.msg_id: m.n_tokens for m in self.backend.messages.values()}
        total = sum(n_tok.values())
        positions = []
        for m in gold_msg:
            after = sum(v for k, v in n_tok.items() if k > m)
            positions.append({"msg_id": m, "tokens_after": after, "relative_position": round(1 - after / max(1, total), 4),
                              "coverage": round(coverage.get(m, 0.0), 4)})
        base = {
            "run_id": self.spec.run_id, "dataset": ds_name, "conversation_id": q.conversation_id,
            "question_id": q.question_id, "split": q.split, "category": q.category, "raw_category": q.raw_category,
            "answerable": q.answerable, "question": q.question, "gold_answers": q.gold_answers,
            "gold_source_ids": q.gold_source_ids, "invalid_gold_ids": invalid, "gold_msg_ids": gold_msg,
            "stratum": strat["stratum"], "source_states": strat["source_states"],
            "source_coverage": strat["source_coverage"], "gold_positions": positions,
            "history_messages": len(turns), "history_tokens_total": total, "history_feed_s": feed_s,
            "archive_chunks": len(self.archive.get_chunks()),
            "config_hash": self.spec.config_hash, "data_hash": self.spec.data_hash, "model_id": self.spec.model_id,
            "is_fixture": self.ds.is_fixture,
        }
        # deterministic rotation of condition order; "order" conditions run after their base
        conds = [c for c in self.conditions if c.kind != "order"]
        r = qi % len(conds) if conds else 0
        conds = conds[r:] + conds[:r] + [c for c in self.conditions if c.kind == "order"]
        selected_by_cond: Dict[str, List[EvidenceRecord]] = {}
        for pos, cond in enumerate(conds):
            key = (self.spec.run_id, ds_name, q.conversation_id, q.question_id, cond.condition_id)
            if key in done:
                continue
            row = dict(base, condition_id=cond.condition_id, condition=cond.to_dict(), budget=cond.budget,
                       condition_position=pos, started_at=_dt.datetime.now().isoformat(timespec="seconds"))
            row.update(self._execute(q, cond, gold_msg, coverage, full_mapping, good, selected_by_cond))
            if row["status"] == "ok":
                row.update(self._score(q, row, gold_msg, coverage))
            yield row

    def _execute(self, q, cond, gold_msg, coverage, full_mapping, good, selected_by_cond) -> Dict[str, Any]:
        b = self.backend
        out: Dict[str, Any] = {"status": "ok", "failure_code": None, "error": None, "trace": None,
                               "evidence": [], "selected_chunk_ids": [], "selected_source_ids": [],
                               "candidate_chunk_ids": [], "candidate_source_ids": [], "stats": None,
                               "prediction": None, "retrieval_used": cond.kind == "retrieval"}
        before = _state(b, self.archive)
        try:
            if cond.kind == "none":
                res = b.answer(q.question, commit=False)
            elif cond.kind == "retrieval":
                retr = self.retriever(cond)
                b.evidence_order = cond.order
                try:
                    res = b.answer(q.question, retriever=retr, evidence_budget=cond.budget, commit=False)
                finally:
                    b.evidence_order = "time"
                tr = retr.last_trace
                out["trace"] = tr.to_dict() if tr else None
                if tr:
                    out["candidate_chunk_ids"] = [c["chunk_id"] for c in tr.candidates]
                    out["candidate_source_ids"] = [c["source_id"] for c in tr.candidates]
                    selected_by_cond[cond.condition_id] = [EvidenceRecord(**e.to_dict()) for e in
                                                           sorted(res.evidence, key=lambda e: tr.selected_chunk_ids.index(e.chunk_id))]
            elif cond.kind == "full_history":
                if self.full_backend is None:
                    return dict(out, status="skipped", failure_code="full_history_unavailable")
                if isinstance(full_mapping, BaseException):
                    return dict(out, status="failed", failure_code="oom" if _is_oom(full_mapping) else "prefill_failed",
                                error=f"{type(full_mapping).__name__}: {full_mapping}")
                res = self.full_backend.answer(q.question, commit=False)
            elif cond.kind == "oracle":
                ev, info = self._oracle_evidence(q, cond, gold_msg)
                out["oracle"] = info
                if info.get("skip"):
                    return dict(out, status="skipped", failure_code=info["skip"])
                res = b.answer(q.question, evidence=ev, commit=False)
            elif cond.kind == "order":
                base_sel = selected_by_cond.get(cond.base_condition)
                if base_sel is None:
                    return dict(out, status="skipped", failure_code="order_base_unavailable")
                if not base_sel:
                    return dict(out, status="skipped", failure_code="order_base_empty")
                time_cost = question_aware_cost(b, q.question)(base_sel)
                b.evidence_order = cond.order
                try:
                    given_cost = question_aware_cost(b, q.question)(base_sel)
                    out["order_info"] = {"time_cost": time_cost, "given_cost": given_cost,
                                         "token_diff": given_cost - time_cost,
                                         "chunk_ids_rank_order": [e.chunk_id for e in base_sel]}
                    if given_cost > cond.budget:
                        return dict(out, status="skipped", failure_code="order_unmatched_budget")
                    res = b.answer(q.question, evidence=base_sel, commit=False)
                finally:
                    b.evidence_order = "time"
            else:
                raise ValueError(f"unknown condition kind {cond.kind}")
        except QuestionDoesNotFit as e:
            out.update(status="failed", failure_code="question_does_not_fit", error=str(e))
        except Exception as e:
            code = "oom" if _is_oom(e) else ("does_not_fit" if "do not fit" in str(e) else "exception")
            out.update(status="failed", failure_code=code, error=f"{type(e).__name__}: {e}",
                       traceback=traceback.format_exc(limit=6))
        after = _state(b, self.archive)
        if after != before:
            raise StateDrift(f"state changed after {cond.condition_id} on {q.question_id}")
        if out["status"] != "ok":
            return out
        out["prediction"] = res.answer
        out["evidence"] = [e.to_dict() for e in res.evidence]
        out["selected_chunk_ids"] = [e.chunk_id for e in res.evidence]
        out["selected_source_ids"] = sorted({e.source_id for e in res.evidence})
        out["stats"] = res.stats.to_dict()
        if cond.budget is not None and cond.kind in ("retrieval", "oracle", "order") \
                and res.stats.evidence_tokens > cond.budget:
            out.update(status="failed", failure_code="budget_violation",
                       error=f"evidence_tokens {res.stats.evidence_tokens} > E={cond.budget}")
        return out

    def _oracle_evidence(self, q: Question, cond: Condition, gold_msg: List[int]):
        """Source-level oracle: chunks of the observed gold sources (source, then chunk order), packed
        with the same strict formatted budget. Never built from the answer string."""
        if not q.answerable or not gold_msg:
            return [], {"skip": "no_gold_sources", "level": "source"}
        chunks = [c for m in gold_msg for c in self.archive.get_chunks(m)]
        budget = effective_budget(cond.budget, window_room(self.backend, q.question))
        ev = pack_greedy(chunks, budget, question_aware_cost(self.backend, q.question))
        info = {"level": "source", "gold_chunks": len(chunks), "packed_chunks": len(ev),
                "gold_sources_packed": sorted({e.source_id for e in ev}),
                "packing_complete": len(ev) == len(chunks)}
        if not ev:
            info["skip"] = "oracle_packing_failed"
        return ev, info

    # ------------------------------------------------------------------ scoring
    def _score(self, q: Question, row: Dict[str, Any], gold_msg: List[int], coverage) -> Dict[str, Any]:
        pred = row["prediction"] or ""
        adv = (q.raw or {}).get("adversarial_answer")
        s: Dict[str, Any] = {"abstained": M.is_abstention(pred, adv)}
        if q.answerable:
            s["contains_answer"] = M.contains_answer(pred, q.gold_answers)
            s["f1"] = M.max_f1(pred, q.gold_answers)
            s["exact_match"] = M.exact_match(pred, q.gold_answers)
            if q.raw.get("answer_parts"):
                s["f1_multi_upstream_style"] = M.f1_multi_upstream_style(pred, q.raw["answer_parts"])
            s["primary_metric"] = "f1" if self.spec.dataset_name == "locomo" else "contains_answer"
            s["primary_score"] = float(s[s["primary_metric"]])
            correct = bool(s["contains_answer"]) if s["primary_metric"] == "contains_answer" else s["f1"] >= 0.5
        else:
            s["primary_metric"] = "abstention"
            s["primary_score"] = float(s["abstained"])
            correct = s["abstained"]
        eligible = [m for m in gold_msg if coverage.get(m, 0.0) < 1.0]
        cand, sel = row["candidate_source_ids"], row["selected_source_ids"]
        s["recall_candidates_all"] = M.recall(cand, gold_msg)
        s["recall_candidates_eligible"] = M.recall(cand, eligible)
        s["recall_selected_all"] = M.recall(sel, gold_msg)
        s["recall_selected_eligible"] = M.recall(sel, eligible)
        s["failure_attribution"] = M.attribute_failure(
            correct=correct, stratum=row["stratum"], gold_msg_ids=gold_msg,
            archived_ids=[m for m in gold_msg if self.archive.get_chunks(m)] if gold_msg else [],
            candidate_ids=cand, selected_ids=sel, retrieval_used=row["retrieval_used"])
        s["correct_binary"] = bool(correct)
        return s


# ====================================================================== rows, summary, merge
def read_rows(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # a torn last line from a crash: ignore it (the job is simply not complete)
                if i == sum(1 for _ in open(path)) - 1:
                    continue
                raise
    return rows


def resolve_duplicates(rows: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Keep one row per key. failed-then-ok (a retry) keeps the ok row; two differing ok rows conflict."""
    best: Dict[Tuple, Dict[str, Any]] = {}
    conflicts = []
    for r in rows:
        k = row_key(r)
        if k not in best:
            best[k] = r
            continue
        old = best[k]
        if old["status"] == "ok" and r["status"] == "ok":
            if old.get("prediction") != r.get("prediction"):
                conflicts.append(f"conflicting ok rows for {k}")
        elif r["status"] == "ok":
            best[k] = r
    return list(best.values()), conflicts


def merge_results(input_dir: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    manifests = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(input_dir, "manifest_*.json")))]
    if not manifests:
        raise ManifestMismatch(f"no manifest_*.json in {input_dir}")
    ref = manifests[0]
    for m in manifests[1:]:
        for k in ("run_id", "dataset", "data_hash", "config_hash", "model_id", "conditions", "shard_count", "split", "limit"):
            if m.get(k) != ref.get(k):
                raise ManifestMismatch(f"shard manifests disagree on {k}: {ref.get(k)} vs {m.get(k)}")
    shards = sorted(m["shard_index"] for m in manifests)
    rows = []
    for p in sorted(glob.glob(os.path.join(input_dir, "rows_*.jsonl"))):
        rows.extend(read_rows(p))
    for r in rows:
        for k in ("config_hash", "data_hash", "model_id"):
            if r.get(k) != ref.get(k):
                raise ManifestMismatch(f"row {row_key(r)} has {k}={r.get(k)} != manifest {ref.get(k)}")
    merged, conflicts = resolve_duplicates(rows)
    if conflicts:
        raise ManifestMismatch("; ".join(conflicts[:5]))
    expected = sum(m["expected_rows"] for m in manifests)
    report = {"manifest": {k: ref.get(k) for k in MATCH_FIELDS if k not in ("shard_index",)},
              "shards_present": shards, "shards_missing": sorted(set(range(ref["shard_count"])) - set(shards)),
              "expected_rows": expected, "rows": len(merged), "duplicates_resolved": len(rows) - len(merged),
              "complete": len(merged) == expected and not (set(range(ref["shard_count"])) - set(shards))}
    return merged, report


def summarize(rows: List[Dict[str, Any]], jobs: Sequence[Tuple[Question, Condition]], spec: RunSpec) -> Dict[str, Any]:
    rows, _ = resolve_duplicates(rows)
    exp = Counter(c.condition_id for _, c in jobs)
    st: Dict[str, Counter] = defaultdict(Counter)
    codes: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        st[r["condition_id"]][r["status"]] += 1
        if r.get("failure_code"):
            codes[r["condition_id"]][r["failure_code"]] += 1
    per = {cid: {"expected": n, "completed": st[cid]["ok"], "failed": st[cid]["failed"], "skipped": st[cid]["skipped"],
                 "missing": n - sum(st[cid].values()), "failure_codes": dict(codes[cid])} for cid, n in exp.items()}
    tot = {k: sum(v[k] for v in per.values()) for k in ("expected", "completed", "failed", "skipped", "missing")}
    return {"run_id": spec.run_id, "dataset": spec.dataset_name, "per_condition": per, "totals": tot,
            "exit_status": 0 if tot["failed"] == 0 and tot["missing"] == 0 else 1}
