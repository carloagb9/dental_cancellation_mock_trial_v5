from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple
import pandas as pd

from .schema import CaseSchema
from .utils import safe_float, clamp

def slot_fit_factor(case_duration: float, slot_duration: float, cfg: dict) -> float:
    sf = cfg["scoring_soft_factors"]
    allow_partial = bool(cfg["eligibility_hard_constraints"].get("allow_partial_fill", False))
    if allow_partial:
        if case_duration > slot_duration:
            return 0.0
    else:
        # hard duration match is handled elsewhere; soft factor is mainly waste/tight penalties.
        pass

    unused = max(0.0, slot_duration - case_duration)
    f = 1.0
    start = float(sf.get("unused_time_penalty_start_min", 10))
    slope = float(sf.get("unused_time_penalty_slope", 0.01))
    if unused > start:
        f *= max(0.5, 1.0 - slope * (unused - start))

    tight_start = float(sf.get("tight_fit_penalty_start_min", 5))
    tight_pen = float(sf.get("tight_fit_penalty", 0.10))
    if 0.0 <= (slot_duration - case_duration) <= tight_start:
        f *= (1.0 - tight_pen)

    return clamp(f, 0.0, 1.0)

def base_value_usd(case_row: pd.Series, schema: CaseSchema) -> float:
    return max(0.0, safe_float(case_row.get(schema.revenue_usd, 0.0), 0.0))

def conversion_prob(case_row: pd.Series, schema: CaseSchema) -> float:
    """Conversion probability is modeled independently of fee to avoid circular bias."""
    contactable = clamp(safe_float(case_row.get(schema.contactable_prob, 1.0), 1.0), 0.0, 1.0)
    accept = clamp(safe_float(case_row.get(schema.accept_prob_short_notice, 0.6), 0.6), 0.0, 1.0)
    show = clamp(safe_float(case_row.get(schema.show_prob, 0.8), 0.8), 0.0, 1.0)
    return clamp(contactable * accept * show, 0.0, 1.0)

def expected_recovered_revenue(case_row: pd.Series, slot_duration_min: int, cfg: dict, schema: CaseSchema) -> float:
    val = base_value_usd(case_row, schema)
    p = conversion_prob(case_row, schema)
    dur = safe_float(case_row.get(schema.duration_min, 0.0), 0.0)
    sf = slot_fit_factor(dur, float(slot_duration_min), cfg)
    return val * p * sf


def expected_recovered_revenue_series(df: pd.DataFrame, slot_duration_min: int, cfg: dict, schema: CaseSchema) -> pd.Series:
    """Vectorized expected recovered revenue for a candidate dataframe."""
    val = pd.to_numeric(df.get(schema.revenue_usd, 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    contactable = pd.to_numeric(df.get(schema.contactable_prob, 1.0), errors="coerce").fillna(1.0).clip(0.0,1.0)
    accept = pd.to_numeric(df.get(schema.accept_prob_short_notice, 0.6), errors="coerce").fillna(0.6).clip(0.0,1.0)
    show = pd.to_numeric(df.get(schema.show_prob, 0.8), errors="coerce").fillna(0.8).clip(0.0,1.0)
    p = (contactable * accept * show).clip(0.0,1.0)

    dur = pd.to_numeric(df.get(schema.duration_min, 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    slot = float(slot_duration_min)
    unused = (slot - dur).clip(lower=0.0)

    sf_cfg = cfg["scoring_soft_factors"]
    start = float(sf_cfg.get("unused_time_penalty_start_min", 10))
    slope = float(sf_cfg.get("unused_time_penalty_slope", 0.01))
    tight_start = float(sf_cfg.get("tight_fit_penalty_start_min", 5))
    tight_pen = float(sf_cfg.get("tight_fit_penalty", 0.10))

    sf = pd.Series(1.0, index=df.index, dtype=float)
    m = unused > start
    if m.any():
        sf.loc[m] = np.maximum(0.5, 1.0 - slope * (unused.loc[m] - start))
    m2 = (unused >= 0.0) & (unused <= tight_start)
    if m2.any():
        sf.loc[m2] = sf.loc[m2] * (1.0 - tight_pen)

    sf = sf.clip(0.0,1.0)
    return val * p * sf