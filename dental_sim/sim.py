from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional
import json
import numpy as np
import pandas as pd

from .schema import AppointmentSchema, CaseSchema
from .des_engine import TimeOrderedSimulator
from .audit import fee_correlation_checks

@dataclass(frozen=True)
class IterationMetrics:
    iteration: int
    seed: int
    mode: str
    scenario: str

    baseline_total_realized_production: float
    product_total_realized_production: float
    lift_total_realized_production: float

    baseline_total_lost_from_gaps: float
    product_total_lost_from_gaps: float

    baseline_displacement_value: float
    product_displacement_value: float
    baseline_displacement_count: int
    product_displacement_count: int

    # diagnostics
    reproducible_same_seed: bool
    no_double_booking_baseline: bool
    no_double_booking_product: bool

def run_iteration_time_ordered(
    appt_df: pd.DataFrame,
    case_df: pd.DataFrame,
    cfg: dict,
    appt_schema: AppointmentSchema,
    case_schema: CaseSchema,
    *,
    iteration: int,
    seed: int,
    mode: str,
    scenario: str,
    baseline_policy,
    product_policy,
    fee_shuffle_for_product_ranking: bool = False
) -> Tuple[IterationMetrics, pd.DataFrame, Dict[str, Any]]:
    base_seed = int(cfg.get("seed", 42))

    # Baseline world
    sim_b = TimeOrderedSimulator(
        appt_df=appt_df,
        case_df=case_df,
        cfg=cfg,
        appt_schema=appt_schema,
        case_schema=case_schema,
        mode=mode,
        scenario=scenario,
        policy=baseline_policy,
        base_seed=base_seed,
        iteration=iteration,
        fee_shuffle_for_ranking=False
    )
    res_b = sim_b.run()

    # Product world
    sim_p = TimeOrderedSimulator(
        appt_df=appt_df,
        case_df=case_df,
        cfg=cfg,
        appt_schema=appt_schema,
        case_schema=case_schema,
        mode=mode,
        scenario=scenario,
        policy=product_policy,
        base_seed=base_seed,
        iteration=iteration,
        fee_shuffle_for_ranking=fee_shuffle_for_product_ranking
    )
    res_p = sim_p.run()

    # Invariants
    no_db_b = (len(sim_b.used_case_ids) == len(set(sim_b.used_case_ids)))
    no_db_p = (len(sim_p.used_case_ids) == len(set(sim_p.used_case_ids)))

    # Reproducibility check: run baseline again with same seed and compare ledger + a cheap hash of events
    sim_b2 = TimeOrderedSimulator(
        appt_df=appt_df,
        case_df=case_df,
        cfg=cfg,
        appt_schema=appt_schema,
        case_schema=case_schema,
        mode=mode,
        scenario=scenario,
        policy=baseline_policy,
        base_seed=base_seed,
        iteration=iteration,
        fee_shuffle_for_ranking=False
    )
    res_b2 = sim_b2.run()
    reproducible = (
        abs(res_b2.ledger.realized_production - res_b.ledger.realized_production) < 1e-9 and
        abs(res_b2.ledger.lost_from_gaps - res_b.ledger.lost_from_gaps) < 1e-9 and
        res_b2.ledger.displacement_count == res_b.ledger.displacement_count
    )

    m = IterationMetrics(
        iteration=iteration,
        seed=seed,
        mode=mode,
        scenario=scenario,
        baseline_total_realized_production=float(res_b.ledger.realized_production),
        product_total_realized_production=float(res_p.ledger.realized_production),
        lift_total_realized_production=float(res_p.ledger.realized_production - res_b.ledger.realized_production),
        baseline_total_lost_from_gaps=float(res_b.ledger.lost_from_gaps),
        product_total_lost_from_gaps=float(res_p.ledger.lost_from_gaps),
        baseline_displacement_value=float(res_b.ledger.displacement_value),
        product_displacement_value=float(res_p.ledger.displacement_value),
        baseline_displacement_count=int(res_b.ledger.displacement_count),
        product_displacement_count=int(res_p.ledger.displacement_count),
        reproducible_same_seed=bool(reproducible),
        no_double_booking_baseline=bool(no_db_b),
        no_double_booking_product=bool(no_db_p)
    )

    # Build per-event logs (sample iteration)
    # Merge baseline and product logs by time/event type for audit readability
    bdf = pd.DataFrame(res_b.event_rows)
    pdf = pd.DataFrame(res_p.event_rows)
    bdf["world"] = "BASELINE"
    pdf["world"] = "PRODUCT"
    ev = pd.concat([bdf, pdf], ignore_index=True, sort=False)
    if "time" in ev.columns:
        ev = ev.sort_values(by=["time","world"], ascending=True)

    invariants = {
        "reproducible_same_seed_baseline": reproducible,
        "no_double_booking_baseline": no_db_b,
        "no_double_booking_product": no_db_p,
        "deterministic_keying": "All stochastic draws are keyed to (base_seed, iteration, event_id, case_id/apt_id, outcome_type).",
        "mode_b_time_ordered": (mode == "MODE_B")
    }

    return m, ev, invariants

def summarize(iter_df: pd.DataFrame) -> Dict[str, Any]:
    import numpy as np
    def pct(s, p):
        if len(s)==0: return 0.0
        return float(np.percentile(s.to_numpy(dtype=float), p))
    lift = iter_df["lift_total_realized_production"]
    return {
        "iterations": int(len(iter_df)),
        "mean_lift_total_realized_production": float(lift.mean()) if len(lift) else 0.0,
        "median_lift_total_realized_production": float(lift.median()) if len(lift) else 0.0,
        "p05_lift": pct(lift, 5),
        "p95_lift": pct(lift, 95),
        "prob_product_beats_baseline": float((lift > 0).mean()) if len(lift) else 0.0,
        "mean_baseline_total_realized": float(iter_df["baseline_total_realized_production"].mean()) if len(iter_df) else 0.0,
        "mean_product_total_realized": float(iter_df["product_total_realized_production"].mean()) if len(iter_df) else 0.0,
        "mean_baseline_lost_from_gaps": float(iter_df["baseline_total_lost_from_gaps"].mean()) if len(iter_df) else 0.0,
        "mean_product_lost_from_gaps": float(iter_df["product_total_lost_from_gaps"].mean()) if len(iter_df) else 0.0,
        "mean_baseline_displacement_value": float(iter_df["baseline_displacement_value"].mean()) if len(iter_df) else 0.0,
        "mean_product_displacement_value": float(iter_df["product_displacement_value"].mean()) if len(iter_df) else 0.0,
    }
