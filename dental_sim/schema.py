from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import pandas as pd


@dataclass(frozen=True)
class AppointmentSchema:
    appt_id: str = "appt_id"
    date: str = "date"
    start: str = "start"
    end: str = "end"
    provider_id: str = "provider_id"
    provider_name: str = "provider_name"
    provider_role: str = "provider_role"
    operatory: str = "operatory"
    case_id: str = "case_id"
    patient_id: str = "patient_id"
    appt_category: str = "appt_category"
    duration_min: str = "duration_min"
    revenue_usd: str = "revenue_usd"
    revenue_true_usd: str = "revenue_true_usd"
    status: str = "status"
    is_reserved_emergency: str = "is_reserved_emergency"
    booked_duration_min: str = "booked_duration_min"
    clinical_duration_min: str = "clinical_duration_min"


@dataclass(frozen=True)
class CaseSchema:
    case_id: str = "case_id"
    patient_id: str = "patient_id"
    appt_category: str = "appt_category"
    provider_required: str = "provider_required"
    duration_min: str = "duration_min"
    revenue_usd: str = "revenue_usd"
    revenue_true_usd: str = "revenue_true_usd"
    show_prob: str = "show_prob"
    contactable_prob: str = "contactable_prob"
    accept_prob_short_notice: str = "accept_prob_short_notice"
    avg_response_min: str = "avg_response_min"
    travel_time_min: str = "travel_time_min"
    min_notice_min: str = "min_notice_min"
    wants_sooner: str = "wants_sooner"
    flexibility_score: str = "flexibility_score"
    clinical_ready: str = "clinical_ready"
    eligible_short_notice: str = "eligible_short_notice"
    case_status: str = "case_status"
    is_scheduled_in_horizon: str = "is_scheduled_in_horizon"
    operatory_required: str = "operatory_required"


def require_columns(df: pd.DataFrame, cols: List[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")
