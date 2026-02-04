from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Any, Dict
import pandas as pd

from .schema import AppointmentSchema
from .utils import safe_bool, clamp
from .randomness import bernoulli, sample_mixture_triangular, sample_triangular, u01

@dataclass(frozen=True)
class GapEvent:
    event_id: str
    kind: str  # "CANCEL" | "NO_SHOW"
    date: str
    appt_id: Any
    lead_time_min: int
    detection_delay_min: int  # for no-show
    start_dt: str
    end_dt: str

def _dow_name(date_str: str) -> str:
    try:
        d = pd.to_datetime(date_str, errors='coerce')
        if pd.notna(d):
            dd = d.date()
        else:
            dd = datetime.strptime(str(date_str)[:10], "%Y-%m-%d").date()
        return ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][dd.weekday()]
    except Exception:
        return "Mon"

def _tod_bucket(start_str: str) -> str:
    try:
        dt = pd.to_datetime(start_str, errors='coerce')
        if pd.notna(dt):
            hh = int(dt.hour)
        else:
            hh = int(str(start_str).split(":")[0])
        return "AM" if hh < 12 else "PM"
    except Exception:
        return "AM"

def _rate(cfg_block: dict, provider_role: str, dow: str, tod: str, family: str) -> float:
    base = cfg_block["base_by_provider_role"].get(provider_role, cfg_block["base_by_provider_role"].get("Other", 0.02))
    p = float(base)
    p *= float(cfg_block.get("dow_multiplier", {}).get(dow, 1.0))
    p *= float(cfg_block.get("tod_multiplier", {}).get(tod, 1.0))
    p *= float(cfg_block.get("family_multiplier", {}).get(family, 1.0))
    return clamp(p, float(cfg_block.get("min", 0.0)), float(cfg_block.get("max", 1.0)))

def generate_gap_events(appt_df: pd.DataFrame, cfg: dict, schema: AppointmentSchema, *, base_seed: int, iteration: int) -> List[GapEvent]:
    """Pre-registered cancellation/no-show generator. Deterministic per (seed, iteration, appt_id)."""
    cm = cfg["cancellation_model"]
    exclude_reserved = cm.get("exclude_reserved_emergency", True)

    events: List[GapEvent] = []

    for idx, row in appt_df.iterrows():
        status = str(row.get(schema.status, "")).strip().lower()
        if status not in ("scheduled", "booked"):
            continue

        if exclude_reserved and safe_bool(row.get(schema.is_reserved_emergency, False), False):
            continue

        date_str = str(row.get(schema.date))
        date_only = str(pd.to_datetime(date_str, errors='coerce').date()) if pd.notna(pd.to_datetime(date_str, errors='coerce')) else str(date_str)[:10]
        dow = _dow_name(date_only)
        tod = _tod_bucket(str(row.get(schema.start)))
        family = str(row.get(schema.appt_category, "Other"))
        provider_role = str(row.get(schema.provider_role, "Other"))

        cancel_p = _rate(cm["cancel_rate"], provider_role, dow, tod, family)
        noshow_p = _rate(cm["no_show_rate"], provider_role, dow, tod, family)

        # Deterministic draws
        key = (str(base_seed), str(iteration), str(row.get(schema.appt_id)))
        is_cancel = bernoulli(cancel_p, *key, "cancel")
        is_noshow = False if is_cancel else bernoulli(noshow_p, *key, "noshow")

        if not (is_cancel or is_noshow):
            continue

                # Robust datetime parsing: 'start'/'end' may already include the date
        start_raw = row.get(schema.start)
        end_raw = row.get(schema.end)
        start_dt = pd.to_datetime(start_raw, errors='coerce')
        end_dt = pd.to_datetime(end_raw, errors='coerce')
        if pd.isna(start_dt):
            sr = str(start_raw)
            start_dt = pd.to_datetime(sr, errors='coerce')
            if pd.isna(start_dt) and ("-" not in sr[:10]):
                start_dt = pd.to_datetime(f"{date_only} {sr}", errors='coerce')
        if pd.isna(end_dt):
            er = str(end_raw)
            end_dt = pd.to_datetime(er, errors='coerce')
            if pd.isna(end_dt) and ("-" not in er[:10]):
                end_dt = pd.to_datetime(f"{date_only} {er}", errors='coerce')
        start_dt = start_dt.to_pydatetime()
        end_dt = end_dt.to_pydatetime()

        if is_cancel:
            lt_cfg = cm["lead_time_cancel_minutes_distribution"]
            if lt_cfg["type"] == "mixture_triangular":
                lead = int(round(sample_mixture_triangular(lt_cfg["components"], *key, "lead_cancel")))
            else:
                lead = int(round(float(lt_cfg.get("value", 180))))
            lead = max(1, lead)
            det = 0
            kind = "CANCEL"
        else:
            lt_cfg = cm["lead_time_no_show_minutes_distribution"]
            lead = int(round(float(lt_cfg.get("value", 0))))
            lead = max(0, lead)
            nd = cfg["time_model"]["no_show_detection_delay_min_distribution"]
            if nd["type"] == "triangular":
                det = int(round(sample_triangular(float(nd["min"]), float(nd["mode"]), float(nd["max"]), *key, "detect")))
            else:
                det = 10
            kind = "NO_SHOW"

        events.append(GapEvent(
            event_id=f"{kind}_{idx:06d}",
            kind=kind,
            date=date_str,
            appt_id=row.get(schema.appt_id),
            lead_time_min=lead,
            detection_delay_min=det,
            start_dt=start_dt.isoformat(),
            end_dt=end_dt.isoformat(),
        ))

    return events
