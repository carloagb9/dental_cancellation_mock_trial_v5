from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np

from .schema import AppointmentSchema, CaseSchema

@dataclass
class SchemaReport:
    ok: bool
    missing_columns: Dict[str, List[str]]
    dtype_issues: Dict[str, List[str]]
    integrity_issues: Dict[str, List[str]]
    notes: List[str]

def apply_column_mapping(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """mapping is {source_col: standard_col}."""
    if not mapping:
        return df
    cols = df.columns.tolist()
    rename = {src: dst for src, dst in mapping.items() if src in cols and dst}
    return df.rename(columns=rename)

def _prob_check(df: pd.DataFrame, col: str, name: str, issues: List[str]):
    if col not in df.columns:
        return
    s = pd.to_numeric(df[col], errors="coerce")
    bad = s.isna() | (s < 0) | (s > 1)
    if bad.any():
        n = int(bad.sum())
        issues.append(f"{name}.{col} has {n} invalid prob values (must be numeric in [0,1])")

def _numeric_check(df: pd.DataFrame, col: str, name: str, issues: List[str]):
    if col not in df.columns:
        return
    s = pd.to_numeric(df[col], errors="coerce")
    bad = s.isna()
    if bad.any():
        issues.append(f"{name}.{col} has {int(bad.sum())} non-numeric values")

def _datetime_check(df: pd.DataFrame, col: str, name: str, issues: List[str]):
    if col not in df.columns:
        return
    s = pd.to_datetime(df[col], errors="coerce")
    bad = s.isna()
    if bad.any():
        issues.append(f"{name}.{col} has {int(bad.sum())} unparseable datetimes")

def validate_inputs(
    appt_df: pd.DataFrame,
    case_df: pd.DataFrame,
    appt_schema: AppointmentSchema,
    case_schema: CaseSchema
) -> SchemaReport:
    missing = {"appointment_book": [], "case_master": []}
    dtype_issues = {"appointment_book": [], "case_master": []}
    integrity = {"appointment_book": [], "case_master": []}
    notes: List[str] = []

    # required columns
    appt_required = [
        appt_schema.appt_id, appt_schema.date, appt_schema.start, appt_schema.end,
        appt_schema.provider_id, appt_schema.provider_role,
        appt_schema.duration_min, appt_schema.revenue_usd, appt_schema.status,
    ]
    case_required = [
        case_schema.case_id, case_schema.patient_id, case_schema.duration_min,
        case_schema.revenue_usd,
        case_schema.contactable_prob, case_schema.accept_prob_short_notice, case_schema.show_prob,
        case_schema.avg_response_min,
        case_schema.travel_time_min, case_schema.min_notice_min,
        case_schema.eligible_short_notice, case_schema.clinical_ready,
        case_schema.case_status
    ]

    for c in appt_required:
        if c not in appt_df.columns:
            missing["appointment_book"].append(c)
    for c in case_required:
        if c not in case_df.columns:
            missing["case_master"].append(c)

    # dtypes
    # appointment: date parse, start/end parse as datetime
    _datetime_check(appt_df, appt_schema.start, "appointment_book", dtype_issues["appointment_book"])
    _datetime_check(appt_df, appt_schema.end, "appointment_book", dtype_issues["appointment_book"])
    _numeric_check(appt_df, appt_schema.duration_min, "appointment_book", dtype_issues["appointment_book"])
    _numeric_check(appt_df, appt_schema.revenue_usd, "appointment_book", dtype_issues["appointment_book"])

    # case master numeric checks
    for col in [case_schema.duration_min, case_schema.revenue_usd, case_schema.avg_response_min, case_schema.travel_time_min, case_schema.min_notice_min]:
        _numeric_check(case_df, col, "case_master", dtype_issues["case_master"])
    for col in [case_schema.contactable_prob, case_schema.accept_prob_short_notice, case_schema.show_prob]:
        _prob_check(case_df, col, "case_master", dtype_issues["case_master"])

    # uniqueness / integrity
    if appt_schema.appt_id in appt_df.columns:
        dup = appt_df[appt_schema.appt_id].astype(str).duplicated()
        if dup.any():
            integrity["appointment_book"].append(f"appt_id has {int(dup.sum())} duplicates")

    if case_schema.case_id in case_df.columns:
        dup = case_df[case_schema.case_id].astype(str).duplicated()
        if dup.any():
            integrity["case_master"].append(f"case_id has {int(dup.sum())} duplicates")

    # optional referential integrity: if appointment_book has case_id, it should exist in case_master OR be a scheduled-only record (still ok)
    if appt_schema.case_id in appt_df.columns and case_schema.case_id in case_df.columns:
        appt_cases = set(appt_df[appt_schema.case_id].dropna().astype(str).unique().tolist())
        case_cases = set(case_df[case_schema.case_id].dropna().astype(str).unique().tolist())
        missing_refs = [c for c in list(appt_cases)[:5000] if c not in case_cases]
        if len(missing_refs) > 0:
            notes.append(f"Note: {len(missing_refs)} appointment_book.case_id values not found in case_master (allowed if scheduled appts not represented in case_master).")

    ok = (len(missing["appointment_book"])==0 and len(missing["case_master"])==0 and
          len(dtype_issues["appointment_book"])==0 and len(dtype_issues["case_master"])==0 and
          len(integrity["appointment_book"])==0 and len(integrity["case_master"])==0)

    return SchemaReport(ok=ok, missing_columns=missing, dtype_issues=dtype_issues, integrity_issues=integrity, notes=notes)

def print_schema_report(rep: SchemaReport) -> None:
    print("=== Schema OK Report ===")
    if rep.ok:
        print("Schema OK: ✅")
    else:
        print("Schema OK: ❌")
    for name, miss in rep.missing_columns.items():
        if miss:
            print(f"Missing columns in {name}: {miss}")
    for name, issues in rep.dtype_issues.items():
        if issues:
            print(f"Datatype issues in {name}:")
            for x in issues:
                print(" -", x)
    for name, issues in rep.integrity_issues.items():
        if issues:
            print(f"Integrity issues in {name}:")
            for x in issues:
                print(" -", x)
    for n in rep.notes:
        print(n)
    print("========================")
