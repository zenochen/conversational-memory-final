"""Benchmark conditions: the 13-cell main matrix, reference conditions and ablations. Torch-free."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Sequence

from streaming_backend.selection import BASELINE, SelectionConfig

BUDGETS = (128, 256, 512)
MODES = ("bm25", "embedding", "hybrid")


@dataclass(frozen=True)
class Condition:
    condition_id: str
    kind: str                     # "none" | "retrieval" | "full_history" | "oracle" | "order"
    group: str                    # "main" | "reference" | "ablation"
    budget: Optional[int] = None  # E (0 for StreamingLLM only)
    mode: Optional[str] = None    # retrieval mode
    selection: Optional[Dict] = None  # SelectionConfig.to_dict()
    order: str = "time"           # backend.evidence_order used for presentation
    base_condition: Optional[str] = None  # for "order": whose selected set is re-presented

    def to_dict(self) -> Dict:
        return asdict(self)

    @property
    def selection_config(self) -> Optional[SelectionConfig]:
        return SelectionConfig.from_dict(self.selection) if self.selection else None


def main_matrix(production: SelectionConfig) -> List[Condition]:
    out = [Condition("streaming_only_E0", "none", "main", budget=0)]
    for mode in MODES:
        for e in BUDGETS:
            out.append(Condition(f"{mode}_baseline_E{e}", "retrieval", "main", e, mode, BASELINE.to_dict()))
    for e in BUDGETS:
        out.append(Condition(f"hybrid_production_E{e}", "retrieval", "main", e, "hybrid", production.to_dict()))
    return out


def references(budgets: Sequence[int] = BUDGETS) -> List[Condition]:
    out = [Condition("full_history", "full_history", "reference", budget=0)]
    out += [Condition(f"oracle_source_E{e}", "oracle", "reference", budget=e) for e in budgets]
    return out


def ablations(production: SelectionConfig, budget: int = 256) -> List[Condition]:
    def sel(name, **kw):
        return replace(production, name=name, **kw).to_dict()

    return [
        Condition(f"ablate_gate_off_E{budget}", "retrieval", "ablation", budget, "hybrid", sel("gate_off", gate_tau=None)),
        Condition(f"ablate_dedup_off_E{budget}", "retrieval", "ablation", budget, "hybrid",
                  sel("dedup_off", exact_dedup=False, semantic_dedup=False, containment_dedup=False)),
        Condition(f"ablate_exact_only_E{budget}", "retrieval", "ablation", budget, "hybrid",
                  sel("exact_only", semantic_dedup=False, containment_dedup=False)),
        Condition(f"ablate_candidate_gate_E{budget}", "retrieval", "ablation", budget, "hybrid",
                  sel("candidate_gate", gate_mode="candidate")),
        # Same evidence set as hybrid_production_E<b> (time order), re-presented in retrieval-rank order.
        Condition(f"order_given_E{budget}", "order", "ablation", budget, "hybrid", production.to_dict(),
                  order="given", base_condition=f"hybrid_production_E{budget}"),
    ]


def all_conditions(production: SelectionConfig, groups: Sequence[str] = ("main", "reference", "ablation")) -> List[Condition]:
    out: List[Condition] = []
    if "main" in groups:
        out += main_matrix(production)
    if "reference" in groups:
        out += references()
    if "ablation" in groups:
        out += ablations(production)
    return out


def filter_conditions(conds: Sequence[Condition], ids: Optional[Sequence[str]] = None,
                      budgets: Optional[Sequence[int]] = None) -> List[Condition]:
    out = list(conds)
    if ids:
        missing = set(ids) - {c.condition_id for c in out}
        if missing:
            raise ValueError(f"unknown condition ids: {sorted(missing)}")
        out = [c for c in out if c.condition_id in ids]
    if budgets is not None:
        out = [c for c in out if c.budget in budgets or c.kind in ("none", "full_history")]
    # an order ablation needs its base condition in the same run
    have = {c.condition_id for c in out}
    for c in out:
        if c.base_condition and c.base_condition not in have:
            raise ValueError(f"{c.condition_id} needs {c.base_condition} in the same run")
    return out
