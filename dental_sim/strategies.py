from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional
import numpy as np
import pandas as pd

from .schema import CaseSchema
from .scoring import expected_recovered_revenue, expected_recovered_revenue_series
from .randomness import u01
from .utils import safe_float, clamp

@dataclass(frozen=True)
class RankedCandidate:
    case_id: Any
    patient_id: Any
    kind: str  # "UNSCHEDULED" | "MOVE_UP"
    score: float
    meta: dict

class Policy:
    name: str
    def rank(self, candidates: pd.DataFrame, slot_duration_min: int, cfg: dict, schema: CaseSchema, *, scenario: str, rng: np.random.Generator) -> List[RankedCandidate]:
        raise NotImplementedError

def _mask_df(df: pd.DataFrame, allowed: list[str]) -> pd.DataFrame:
    keep = [c for c in allowed if c in df.columns]
    return df[keep].copy()

class BaselinePolicy(Policy):
    name = "BASELINE"

    def rank(self, candidates: pd.DataFrame, slot_duration_min: int, cfg: dict, schema: CaseSchema, *, scenario: str, rng: np.random.Generator) -> List[RankedCandidate]:
        w = cfg["baseline_strategy"]

        # Baseline: pick who seems easiest to book fast, then among those bias toward higher value.
        rev = pd.to_numeric(candidates.get(schema.revenue_usd, pd.Series([0.0]*len(candidates))), errors="coerce").fillna(0.0)
        rev_norm = (rev - rev.min()) / (rev.max() - rev.min() + 1e-9)

        contactable = pd.to_numeric(candidates.get(schema.contactable_prob, pd.Series([0.0]*len(candidates))), errors="coerce").fillna(0.0)
        accept = pd.to_numeric(candidates.get(schema.accept_prob_short_notice, pd.Series([0.0]*len(candidates))), errors="coerce").fillna(0.0)

        if schema.avg_response_min in candidates.columns:
            resp = pd.to_numeric(candidates.get(schema.avg_response_min, pd.Series([30.0]*len(candidates))), errors="coerce").fillna(30.0)
            resp_score = 1.0 / (1.0 + resp)
            resp_score = (resp_score - resp_score.min()) / (resp_score.max() - resp_score.min() + 1e-9)
        else:
            resp_score = pd.Series([0.5]*len(candidates), index=candidates.index)

        ease = (
            float(w.get("ease_weight_revenue", 0.20)) * rev_norm +
            float(w.get("ease_weight_contactable", 0.35)) * contactable +
            float(w.get("ease_weight_accept", 0.25)) * accept +
            float(w.get("ease_weight_response_speed", 0.20)) * resp_score
        )

        tmp = candidates.copy()
        tmp["_ease"] = ease

        pool_cap = int(w.get("shortlist_pool_cap", 30))
        pool = tmp.nlargest(min(pool_cap, len(tmp)), columns="_ease")
        pool = pool.sort_values(by=[schema.revenue_usd, "_ease"], ascending=False)

        ranked: List[RankedCandidate] = []
        ev_s = expected_recovered_revenue_series(pool, slot_duration_min, cfg, schema)
        for _, r in pool.iterrows():
            ev = float(ev_s.loc[r.name])
            ranked.append(RankedCandidate(
                case_id=r.get(schema.case_id),
                patient_id=r.get(schema.patient_id),
                kind=str(r.get("_kind", "UNSCHEDULED")),
                score=float(ev),
                meta={"ease": float(r.get("_ease", 0.0))}
            ))
        return ranked

class ProductPolicy(Policy):
    name = "PRODUCT"

    def rank(self, candidates: pd.DataFrame, slot_duration_min: int, cfg: dict, schema: CaseSchema, *, scenario: str, rng: np.random.Generator) -> List[RankedCandidate]:
        tmp = candidates.copy()
        tmp["_ev"] = expected_recovered_revenue_series(tmp, slot_duration_min, cfg, schema)
        tmp = tmp.sort_values(by="_ev", ascending=False)

        ranked: List[RankedCandidate] = []
        for _, r in tmp.iterrows():
            ranked.append(RankedCandidate(
                case_id=r.get(schema.case_id),
                patient_id=r.get(schema.patient_id),
                kind=str(r.get("_kind", "UNSCHEDULED")),
                score=float(r.get("_ev", 0.0)),
                meta={}
            ))
        return ranked

class RandomRankPolicy(Policy):
    name = "RANDOM_RANK"
    def rank(self, candidates: pd.DataFrame, slot_duration_min: int, cfg: dict, schema: CaseSchema, *, scenario: str, rng: np.random.Generator) -> List[RankedCandidate]:
        # Deterministic random ordering via rng shuffle
        idx = candidates.index.to_list()
        rng.shuffle(idx)
        ranked=[]
        for i in idx:
            r = candidates.loc[i]
            ev = expected_recovered_revenue(r, slot_duration_min, cfg, schema)
            ranked.append(RankedCandidate(
                case_id=r.get(schema.case_id),
                patient_id=r.get(schema.patient_id),
                kind=str(r.get("_kind", "UNSCHEDULED")),
                score=float(ev),
                meta={}
            ))
        return ranked
