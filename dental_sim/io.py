from __future__ import annotations

from pathlib import Path
import pandas as pd

from .schema import AppointmentSchema, CaseSchema, require_columns

def load_appointment_book(path: str, schema: AppointmentSchema) -> pd.DataFrame:
    df = pd.read_csv(path)
    require_columns(df, [schema.appt_id, schema.date, schema.start, schema.end,
                         schema.provider_id, schema.provider_role, schema.duration_min,
                         schema.revenue_usd, schema.status], "appointment_book")
    # Normalize start/end to datetime strings if possible
    df[schema.start] = pd.to_datetime(df[schema.start], errors="coerce").astype("datetime64[ns]")
    df[schema.end] = pd.to_datetime(df[schema.end], errors="coerce").astype("datetime64[ns]")
    # Ensure revenue_true_usd exists
    rt = getattr(schema, "revenue_true_usd", "revenue_true_usd")
    if rt not in df.columns:
        df[rt] = df[schema.revenue_usd]
    return df

def load_case_master(path: str, schema: CaseSchema) -> pd.DataFrame:
    df = pd.read_csv(path)
    require_columns(df, [schema.case_id, schema.patient_id, schema.duration_min,
                         schema.revenue_usd, schema.show_prob, schema.contactable_prob,
                         schema.accept_prob_short_notice, schema.avg_response_min,
                         schema.travel_time_min, schema.min_notice_min,
                         schema.eligible_short_notice, schema.clinical_ready,
                         schema.case_status], "case_master")
    rt = getattr(schema, "revenue_true_usd", "revenue_true_usd")
    if rt not in df.columns:
        df[rt] = df[schema.revenue_usd]
    return df

def load_event_log_template(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def ensure_out_dir(out_dir: str) -> Path:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p
