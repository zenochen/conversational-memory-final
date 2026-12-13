"""Bridge backend retrieval requests to candidate search and evidence selection."""
from __future__ import annotations

from typing import Callable, List, Optional

from .archive import MessageArchive
from .records import EvidenceRecord, RetrievalRequest


class RetrievalPipeline:
    """Search the session archive, then pass candidates to an injected selector."""

    def __init__(
        self,
        archive: MessageArchive,
        select: Callable[
            [List[EvidenceRecord], Optional[int], Callable[[List[EvidenceRecord]], int]],
            List[EvidenceRecord],
        ],
        *,
        mode: str = "hybrid",
        k: int = 20,
        per_ranker_k: int = 20,
        rrf_constant: float = 60,
    ) -> None:
        if not callable(select):
            raise TypeError("select must be callable")
        self.archive = archive
        self.select = select
        self.mode = mode
        self.k = k
        self.per_ranker_k = per_ranker_k
        self.rrf_constant = rrf_constant

    def __call__(self, req: RetrievalRequest) -> List[EvidenceRecord]:
        candidates = self.archive.search(
            req.question,
            k=self.k,
            mode=self.mode,
            before_msg_id=req.before_msg_id,
            exclude_ids=req.in_window_ids,
            per_ranker_k=self.per_ranker_k,
            rrf_constant=self.rrf_constant,
        )
        return self.select(candidates, req.budget_tokens, req.evidence_cost)
