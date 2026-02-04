from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple
import pandas as pd

from .schema import AppointmentSchema, CaseSchema
from .utils import safe_float, safe_bool

@dataclass(frozen=True)
class Gap:
    gap_id: str
    date: str
    start_dt: str  # ISO str
    end_dt: str
    provider_id: Any
    provider_role: str
    duration_min: int
    operatory: Any
    created_from: str  # "CANCEL" | "NO_SHOW" | "DISPLACEMENT"
    lead_time_min: int  # minutes before start when gap becomes known (0 for no-show)


def hard_constraints_pass(
    candidate: pd.Series,
    gap: Gap,
    cfg: dict,
    case_schema: CaseSchema,
    candidate_kind: str,
) -> Tuple[bool, str]:
    """Hard constraints: must pass BEFORE scoring."""
    hc = cfg["eligibility_hard_constraints"]

    # Provider role match
    if hc.get("require_provider_role_match", True):
        req = str(candidate.get(case_schema.provider_required, "")).strip()
        if req.lower() in ("dentist","hygienist","assistant") and req != "":
            if req.strip().lower() != str(gap.provider_role).strip().lower():
                return False, "provider_role_mismatch"

    # Provider id match (optional)
    if hc.get("require_provider_id_match_if_present", False):
        req = str(candidate.get(case_schema.provider_required, "")).strip()
        if req.startswith("provider_id:"):
            if req.split(":",1)[1].strip() != str(gap.provider_id):
                return False, "provider_id_mismatch"

    # Operatory requirement (optional)
    if hc.get("require_operatory_match_if_present", False) and case_schema.__dict__.get("operatory_required") in candidate.index:
        needed = candidate.get("operatory_required", None)
        if needed not in (None, "", "nan") and str(needed) != str(gap.operatory):
            return False, "operatory_mismatch"

    # Duration fit
    dur = safe_float(candidate.get(case_schema.duration_min, 0.0), 0.0)
    tol = float(hc.get("duration_tolerance_min", 0))
    if hc.get("allow_partial_fill", False):
        if dur <= 0:
            return False, "bad_duration"
        if dur > gap.duration_min + tol:
            return False, "duration_too_long"
    else:
        if abs(dur - gap.duration_min) > tol:
            return False, "duration_mismatch"

    # Status filters: apply to UNSCHEDULED candidates; allow MOVE_UP (scheduled) in Mode B
    if candidate_kind != "MOVE_UP":
        exclude_statuses = set(map(str, hc.get("exclude_case_statuses", ["Scheduled"])))
        if case_schema.case_status in candidate.index and str(candidate.get(case_schema.case_status, "")) in exclude_statuses:
            return False, "case_status_excluded"

        if case_schema.is_scheduled_in_horizon in candidate.index and safe_bool(candidate.get(case_schema.is_scheduled_in_horizon, False), False):
            return False, "scheduled_in_horizon"

    # Clinical ready / short-notice eligibility
    if hc.get("require_clinical_ready_if_present", True) and case_schema.clinical_ready in candidate.index:
        if not safe_bool(candidate.get(case_schema.clinical_ready, True), True):
            return False, "not_clinical_ready"

    if hc.get("require_short_notice_eligible_if_present", True) and case_schema.eligible_short_notice in candidate.index:
        if not safe_bool(candidate.get(case_schema.eligible_short_notice, True), True):
            return False, "not_short_notice_eligible"

    # Travel + min notice
    travel = safe_float(candidate.get(case_schema.travel_time_min, 0.0), 0.0)
    min_notice = safe_float(candidate.get(case_schema.min_notice_min, 0.0), 0.0)
    buffer_min = float(hc.get("arrival_buffer_min", 15))
    if gap.lead_time_min < (travel + buffer_min):
        return False, "cannot_arrive_travel"
    if gap.lead_time_min < min_notice:
        return False, "cannot_arrive_min_notice"

    return True, "ok"
