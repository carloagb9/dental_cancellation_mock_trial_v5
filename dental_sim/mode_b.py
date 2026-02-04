from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from .schema import AppointmentSchema, CaseSchema
from .eligibility import Gap, hard_constraints_pass
from .time_model import build_time_budget, can_attempt, confirm_valid
from .randomness import bernoulli, seed_int
from .utils import safe_float, safe_bool
from .strategies import Policy, RankedCandidate
from .scoring import expected_recovered_revenue, expected_recovered_revenue_series

@dataclass
class Attempt:
    attempt_n: int
    case_id: Any
    kind: str
    attempt_time: str
    confirm_time: Optional[str]
    reached: bool
    accepted: bool
    showed: Optional[bool]
    realized_revenue: float
    expected_revenue: float
    fail_reason: Optional[str]

@dataclass
class FillResult:
    action: str  # "FILL" or "HOLD"
    filled_case_id: Any
    filled_kind: str
    realized_revenue: float
    displacement_loss: float
    attempts: List[Attempt]
    chain: List[Dict[str, Any]]  # records of gaps created/fill results

def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s)

def _decision_start(gap: Gap, cfg: dict) -> datetime:
    slot_start = _parse_iso(gap.start_dt)
    if gap.created_from == "NO_SHOW":
        return slot_start + timedelta(minutes=int(gap.lead_time_min))  # lead_time is 0; no-show detection modeled elsewhere upstream
    # cancel: known lead_time before start
    return slot_start - timedelta(minutes=int(gap.lead_time_min))

def _simulate_outcomes(base_seed: int, iteration: int, event_id: str, case_id: Any, case_row: pd.Series, schema: CaseSchema) -> Tuple[bool, bool, bool]:
    # Deterministic per (seed, iteration, event_id, case_id)
    contactable = float(max(0.0, min(1.0, safe_float(case_row.get(schema.contactable_prob, 1.0), 1.0))))
    accept = float(max(0.0, min(1.0, safe_float(case_row.get(schema.accept_prob_short_notice, 0.6), 0.6))))
    show = float(max(0.0, min(1.0, safe_float(case_row.get(schema.show_prob, 0.8), 0.8))))
    reachable = bernoulli(contactable, str(base_seed), str(iteration), str(event_id), str(case_id), "reach")
    accepted = reachable and bernoulli(accept, str(base_seed), str(iteration), str(event_id), str(case_id), "accept")
    showed = accepted and bernoulli(show, str(base_seed), str(iteration), str(event_id), str(case_id), "show")
    return reachable, accepted, showed

def _response_delay_min(case_row: pd.Series, schema: CaseSchema) -> int:
    # use avg_response_min if present; else conservative default
    if schema.avg_response_min in case_row.index:
        v = safe_float(case_row.get(schema.avg_response_min, 10.0), 10.0)
        return int(max(0, round(v)))
    return 10

def build_candidates_mode_a(case_df: pd.DataFrame, used_case_ids: set, cfg: dict, schema: CaseSchema) -> pd.DataFrame:
    hc = cfg["eligibility_hard_constraints"]
    df = case_df.copy()
    # Exclude used
    if used_case_ids:
        df = df[~df[schema.case_id].astype(str).isin(set(map(str, used_case_ids)))]
    # Exclude scheduled
    df = df[~df[schema.case_status].astype(str).isin(set(map(str, hc.get("exclude_case_statuses", ["Scheduled"]))))]

    if schema.is_scheduled_in_horizon in df.columns:
        df = df[~df[schema.is_scheduled_in_horizon].fillna(False).astype(bool)]
    return df

def build_candidates_mode_b(
    case_df: pd.DataFrame,
    appt_df: pd.DataFrame,
    gap: Gap,
    used_case_ids: set,
    cfg: dict,
    appt_schema: AppointmentSchema,
    case_schema: CaseSchema
) -> pd.DataFrame:
    # Unscheduled pool from case master
    uns = build_candidates_mode_a(case_df, used_case_ids, cfg, case_schema).copy()
    uns["_kind"] = "UNSCHEDULED"

    # Move-up pool from future scheduled appts in appointment book
    # We assume appointment_book rows represent scheduled appts and contain case_id/patient_id/revenue/duration/provider_role etc.
    # We create candidate-like rows with required columns aligned to case schema as best as possible.
    mode_b = cfg["mode_b"]
    slot_start = _parse_iso(gap.start_dt)
    if mode_b.get("disallow_move_up_from_past", True):
        future_appts = appt_df.copy()
        # Filter date/time >= current slot start (future scheduled)
        # We don't have a datetime column; reconstruct from date+start
        # 'start' may already include a date
        future_appts["_start_dt"] = pd.to_datetime(future_appts[appt_schema.start].astype(str), errors="coerce")
        m = future_appts["_start_dt"].isna()
        if m.any():
            future_appts.loc[m, "_start_dt"] = pd.to_datetime(future_appts.loc[m, appt_schema.date].astype(str) + " " + future_appts.loc[m, appt_schema.start].astype(str), errors="coerce")
        future_appts = future_appts[future_appts["_start_dt"] >= slot_start]
    else:
        future_appts = appt_df.copy()

    # Only appointments that are "scheduled/booked"
    status = future_appts[appt_schema.status].astype(str).str.lower()
    future_appts = future_appts[status.isin(["scheduled","booked"])]

    # Exclude if case already used
    if appt_schema.case_id in future_appts.columns:
        future_appts = future_appts[~future_appts[appt_schema.case_id].astype(str).isin(set(map(str, used_case_ids)))]

    # Map to candidate rows
    mv = pd.DataFrame({
        case_schema.case_id: future_appts.get(appt_schema.case_id, None),
        case_schema.patient_id: future_appts.get(appt_schema.patient_id, None),
        case_schema.duration_min: future_appts.get(appt_schema.duration_min, None),
        case_schema.revenue_usd: future_appts.get(appt_schema.revenue_usd, None),
        getattr(case_schema, 'revenue_true_usd', 'revenue_true_usd'): future_appts.get(getattr(appt_schema, 'revenue_true_usd', appt_schema.revenue_usd), None),
        case_schema.provider_required: future_appts.get(appt_schema.provider_role, None),  # role-based match default
        # conservative behavior for move-ups (you can later map from patient history if available)
        case_schema.contactable_prob: 0.95,
        case_schema.accept_prob_short_notice: 0.70,
        case_schema.show_prob: 0.90,
        case_schema.avg_response_min: 8,
        case_schema.travel_time_min: 0,
        case_schema.min_notice_min: 0,
        case_schema.eligible_short_notice: True,
        case_schema.clinical_ready: True,
        case_schema.case_status: "Scheduled",
        "orig_appt_id": future_appts.get(appt_schema.appt_id, None),
        "orig_date": future_appts.get(appt_schema.date, None),
        "orig_start": future_appts.get(appt_schema.start, None),
        "orig_end": future_appts.get(appt_schema.end, None),
        "orig_provider_id": future_appts.get(appt_schema.provider_id, None),
        "orig_provider_role": future_appts.get(appt_schema.provider_role, None),
        "orig_operatory": future_appts.get(appt_schema.operatory, None),
        "_kind": "MOVE_UP"
    })
    mv = mv.dropna(subset=[case_schema.case_id])

    out = pd.concat([uns, mv], ignore_index=True, sort=False)
    return out

def _apply_info_budget(df: pd.DataFrame, cfg: dict, scenario: str, who: str, case_schema: CaseSchema) -> pd.DataFrame:
    allowed = cfg["info_budget"][scenario][f"{who}_fields"]
    always = [case_schema.case_id, case_schema.patient_id, case_schema.duration_min, case_schema.revenue_usd]
    keep = [c for c in always if c in df.columns] + [c for c in allowed if c in df.columns] + ["_kind","orig_appt_id","orig_date","orig_start","orig_end","orig_provider_id","orig_provider_role","orig_operatory"]
    keep = [c for c in keep if c in df.columns]
    # de-duplicate while preserving order
    seen=set(); keep_unique=[]
    for c in keep:
        if c not in seen:
            keep_unique.append(c); seen.add(c)
    return df[keep_unique].copy()

def _filter_hard_vectorized(df: pd.DataFrame, gap: Gap, cfg: dict, schema: CaseSchema) -> pd.DataFrame:
    hc = cfg["eligibility_hard_constraints"]
    out = df.copy()

    # Provider role match (role-based)
    if hc.get("require_provider_role_match", True) and schema.provider_required in out.columns:
        req = out[schema.provider_required].astype(str).str.lower()
        gr = str(gap.provider_role).strip().lower()
        m = req.isin(["dentist","hygienist","assistant"])
        out = out[~m | (req == gr)]

    # Duration fit
    tol = float(hc.get("duration_tolerance_min", 0))
    allow_partial = bool(hc.get("allow_partial_fill", False))
    if schema.duration_min in out.columns:
        dur = pd.to_numeric(out[schema.duration_min], errors="coerce").fillna(0.0)
        if allow_partial:
            out = out[(dur > 0) & (dur <= gap.duration_min + tol)]
        else:
            out = out[(dur - gap.duration_min).abs() <= tol]

    # Exclude scheduled statuses for UNSCHEDULED only
    if schema.case_status in out.columns:
        status = out[schema.case_status].astype(str)
        exclude = set(map(str, hc.get("exclude_case_statuses", ["Scheduled"])))
        is_move_up = out.get("_kind", "UNSCHEDULED").astype(str).eq("MOVE_UP") if "_kind" in out.columns else False
        out = out[is_move_up | (~status.isin(exclude))]

    if schema.is_scheduled_in_horizon in out.columns:
        ish = out[schema.is_scheduled_in_horizon].fillna(False).astype(bool)
        is_move_up = out.get("_kind", "UNSCHEDULED").astype(str).eq("MOVE_UP") if "_kind" in out.columns else False
        out = out[is_move_up | (~ish)]

    # Clinical ready / short-notice
    if hc.get("require_clinical_ready_if_present", True) and schema.clinical_ready in out.columns:
        out = out[out[schema.clinical_ready].fillna(True).astype(bool)]
    if hc.get("require_short_notice_eligible_if_present", True) and schema.eligible_short_notice in out.columns:
        out = out[out[schema.eligible_short_notice].fillna(True).astype(bool)]

    # Operatory match (optional)
    if hc.get("require_operatory_match_if_present", False) and getattr(schema, "operatory_required", "operatory_required") in out.columns:
        needed = out[getattr(schema, "operatory_required", "operatory_required")]
        m = needed.notna() & (needed.astype(str) != "") & (needed.astype(str) != "nan")
        out = out[~m | (needed.astype(str) == str(gap.operatory))]

    # Travel + min notice
    travel = pd.to_numeric(out.get(schema.travel_time_min, 0.0), errors="coerce").fillna(0.0)
    min_notice = pd.to_numeric(out.get(schema.min_notice_min, 0.0), errors="coerce").fillna(0.0)
    buffer_min = float(hc.get("arrival_buffer_min", 15))
    lt = float(gap.lead_time_min)
    out = out[(lt >= (travel + buffer_min)) & (lt >= min_notice)]

    return out

def _filter_hard(df: pd.DataFrame, gap: Gap, cfg: dict, schema: CaseSchema) -> pd.DataFrame:
    ok = []
    reasons = []
    for i, r in df.iterrows():
        passed, reason = hard_constraints_pass(r, gap, cfg, schema, str(r.get("_kind","UNSCHEDULED")))
        ok.append(passed)
        reasons.append(reason)
    out = df.loc[ok].copy()
    out["_hard_reason"] = [reasons[i] for i,p in enumerate(ok) if p]
    return out

def fill_gap_once(
    *,
    base_seed: int,
    iteration: int,
    event_id: str,
    gap: Gap,
    case_df: pd.DataFrame,
    appt_df: pd.DataFrame,
    used_case_ids: set,
    cfg: dict,
    appt_schema: AppointmentSchema,
    case_schema: CaseSchema,
    policy: Policy,
    scenario: str,
    rng: np.random.Generator,
    mode: str,
) -> Tuple[FillResult, Optional[Gap], int, list]:
    """Attempt to fill a single gap. Returns FillResult and optional downstream gap if a MOVE_UP occurred."""
    slot_start = _parse_iso(gap.start_dt)
    slot_end = _parse_iso(gap.end_dt)

    # Determine decision start time (when staff knows about the gap)
    if gap.created_from == "NO_SHOW":
        decision_start = slot_start + timedelta(minutes=int(gap.lead_time_min))
    else:
        decision_start = slot_start - timedelta(minutes=int(gap.lead_time_min))

    tb = build_time_budget(cfg, decision_start, slot_start, slot_end)

    # Candidate pool
    if mode == "MODE_A":
        cand = build_candidates_mode_a(case_df, used_case_ids, cfg, case_schema)
        cand["_kind"] = "UNSCHEDULED"
    else:
        cand = build_candidates_mode_b(case_df, appt_df, gap, used_case_ids, cfg, appt_schema, case_schema)

    # Apply hard constraints
    cand = _filter_hard_vectorized(cand, gap, cfg, case_schema)
    # For logging only: expected recovered revenue for all eligible candidates
    cand["_ev_all"] = expected_recovered_revenue_series(cand, gap.duration_min, cfg, case_schema)
    n_candidates_eligible = int(len(cand))
    top_candidates = cand.sort_values(by="_ev_all", ascending=False).head(5)[[case_schema.case_id, "_kind", "_ev_all"]].to_dict("records")
    if cand.empty:
        return FillResult(action="HOLD", filled_case_id=None, filled_kind="", realized_revenue=0.0, displacement_loss=0.0, attempts=[], chain=[]), None, 0, []

    # Apply info budget (per policy)
    cand_for_policy = _apply_info_budget(cand, cfg, scenario, "baseline" if policy.name=="BASELINE" else "product", case_schema)
    # Keep _kind + any orig_ fields
    # policy ranks
    policy_rng = np.random.default_rng(seed_int(str(base_seed), str(iteration), str(event_id), str(policy.name), "rank"))
    ranked = policy.rank(cand_for_policy, gap.duration_min, cfg, case_schema, scenario=scenario, rng=policy_rng)

    tm = cfg["time_model"]
    attempt_cost = int(tm.get("attempt_cost_min", 2))
    spacing = int(tm.get("attempt_spacing_min", 3))
    max_attempts = int(max(1, (tm.get("time_budget_min", 18) // max(1, attempt_cost))))

    now = decision_start
    attempts: List[Attempt] = []
    downstream_gap = None

    for a_idx, rc in enumerate(ranked[:max_attempts], start=1):
        if not can_attempt(now, tb):
            break

        # pull full row from original cand for outcomes/fees
        row = cand[cand[case_schema.case_id].astype(str) == str(rc.case_id)].iloc[0]

        # spend attempt time
        attempt_time = now
        now = now + timedelta(minutes=attempt_cost)

        reached, accepted, showed = _simulate_outcomes(base_seed, iteration, event_id, rc.case_id, row, case_schema)

        confirm_time = None
        realized = 0.0
        exp = float(expected_recovered_revenue(row, gap.duration_min, cfg, case_schema))

        fail_reason = None
        if reached and accepted:
            delay = _response_delay_min(row, case_schema)
            confirm_time_dt = attempt_time + timedelta(minutes=delay)
            confirm_time = confirm_time_dt.isoformat()
            # if confirm after cutoff, treat as failed fill
            if not confirm_valid(confirm_time_dt, tb):
                accepted = False
                fail_reason = "confirm_after_cutoff"
            else:
                # confirmed booking: slot is filled; show determines realized revenue
                if showed:
                    realized = float(safe_float(row.get(getattr(case_schema, 'revenue_true_usd', 'revenue_true_usd'), row.get(case_schema.revenue_usd, 0.0)), 0.0))
                else:
                    realized = 0.0

        attempts.append(Attempt(
            attempt_n=a_idx,
            case_id=rc.case_id,
            kind=rc.kind,
            attempt_time=attempt_time.isoformat(),
            confirm_time=confirm_time,
            reached=bool(reached),
            accepted=bool(accepted),
            showed=(bool(showed) if reached and accepted else None),
            realized_revenue=float(realized),
            expected_revenue=float(exp),
            fail_reason=fail_reason
        ))

        if reached and accepted:
            # filled
            used_case_ids.add(str(rc.case_id))
            displacement_loss = 0.0
            if rc.kind == "MOVE_UP":
                # displacement loss = revenue of moved-up appointment (to avoid double counting)
                displacement_loss = float(safe_float(row.get(getattr(case_schema, 'revenue_true_usd', 'revenue_true_usd'), row.get(case_schema.revenue_usd, 0.0)), 0.0))
                # create downstream gap at original appointment time
                if "orig_date" in row.index:
                    od = str(row.get("orig_date"))
                    os = str(row.get("orig_start"))
                    oe = str(row.get("orig_end"))
                    # downstream becomes known immediately after we confirm the move-up (same decision moment)
                    # approximate lead time for downstream as minutes until original start from confirm time
                    orig_start_dt = pd.to_datetime(os, errors='coerce')
                    orig_end_dt = pd.to_datetime(oe, errors='coerce')
                    if pd.isna(orig_start_dt):
                        orig_start_dt = pd.to_datetime(f"{od} {os}", errors='coerce')
                    if pd.isna(orig_end_dt):
                        orig_end_dt = pd.to_datetime(f"{od} {oe}", errors='coerce')
                    orig_start_dt = orig_start_dt.to_pydatetime()
                    orig_end_dt = orig_end_dt.to_pydatetime()
                    lead = int(max(0, round((orig_start_dt - _parse_iso(attempts[-1].confirm_time)).total_seconds()/60.0))) if attempts[-1].confirm_time else 0
                    downstream_gap = Gap(
                        gap_id=f"DS_{event_id}_{a_idx}",
                        date=od,
                        start_dt=orig_start_dt.isoformat(),
                        end_dt=orig_end_dt.isoformat(),
                        provider_id=row.get("orig_provider_id", None),
                        provider_role=str(row.get("orig_provider_role", gap.provider_role)),
                        duration_min=int(gap.duration_min),
                        operatory=row.get("orig_operatory", None),
                        created_from="DISPLACEMENT",
                        lead_time_min=lead
                    )

            return FillResult(
                action="FILL",
                filled_case_id=rc.case_id,
                filled_kind=rc.kind,
                realized_revenue=float(realized),
                displacement_loss=float(displacement_loss),
                attempts=attempts,
                chain=[]
            ), downstream_gap, n_candidates_eligible, top_candidates

        # spacing before next attempt
        now = now + timedelta(minutes=spacing)

    return FillResult(action="HOLD", filled_case_id=None, filled_kind="", realized_revenue=0.0, displacement_loss=0.0, attempts=attempts, chain=[]), None, n_candidates_eligible, top_candidates

def fill_gap_with_displacement(
    *,
    base_seed: int,
    iteration: int,
    root_event_id: str,
    root_gap: Gap,
    case_df: pd.DataFrame,
    appt_df: pd.DataFrame,
    cfg: dict,
    appt_schema: AppointmentSchema,
    case_schema: CaseSchema,
    policy: Policy,
    scenario: str,
    rng: np.random.Generator,
    mode: str,
    used_case_ids_external: set,
) -> FillResult:
    """Mode A: one gap. Mode B: recursive chain on MOVE_UP."""
    max_depth = int(cfg["mode_b"].get("max_chain_depth", 6)) if mode == "MODE_B" else 1
    max_gaps_total = int(cfg["mode_b"].get("max_gaps_total", 50)) if mode == "MODE_B" else 1

    used_case_ids = used_case_ids_external
    chain_records: List[Dict[str, Any]] = []
    node_n_candidates: Dict[str, int] = {}
    node_top_candidates: Dict[str, list] = {}

    total_realized = 0.0
    total_displacement = 0.0
    total_attempts: List[Attempt] = []

    gap = root_gap
    depth = 0
    gaps_seen = 0

    while gap is not None and depth < max_depth and gaps_seen < max_gaps_total:
        gaps_seen += 1
        depth += 1
        event_id = f"{root_event_id}::gap{depth}"

        res, downstream, n_cand, top_cand = fill_gap_once(
            base_seed=base_seed,
            iteration=iteration,
            event_id=event_id,
            gap=gap,
            case_df=case_df,
            appt_df=appt_df,
            used_case_ids=used_case_ids,
            cfg=cfg,
            appt_schema=appt_schema,
            case_schema=case_schema,
            policy=policy,
            scenario=scenario,
            rng=rng,
            mode=mode
        )

        node_n_candidates[gap.gap_id] = n_cand
        node_top_candidates[gap.gap_id] = top_cand

        total_realized += res.realized_revenue
        total_displacement += res.displacement_loss
        total_attempts.extend(res.attempts)

        chain_records.append({
            "gap_id": gap.gap_id,
            "created_from": gap.created_from,
            "provider_role": gap.provider_role,
            "duration_min": gap.duration_min,
            "lead_time_min": gap.lead_time_min,
            "action": res.action,
            "filled_kind": res.filled_kind,
            "filled_case_id": res.filled_case_id,
            "realized_revenue": res.realized_revenue,
            "displacement_loss": res.displacement_loss,
            "n_candidates_eligible": node_n_candidates.get(gap.gap_id, None),
            "top_candidates": node_top_candidates.get(gap.gap_id, None),
            "attempts": [a.__dict__ for a in res.attempts]
        })

        gap = downstream if (mode == "MODE_B") else None

    return FillResult(
        action="FILL" if total_realized > 0 else "HOLD",
        filled_case_id=None,
        filled_kind="",
        realized_revenue=float(total_realized),
        displacement_loss=float(total_displacement),
        attempts=total_attempts,
        chain=chain_records
    )
