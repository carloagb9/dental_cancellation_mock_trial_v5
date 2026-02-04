from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Tuple

@dataclass
class TimeBudget:
    decision_start: datetime
    slot_start: datetime
    slot_end: datetime
    budget_end: datetime
    confirm_cutoff: datetime

def build_time_budget(cfg: dict, decision_start: datetime, slot_start: datetime, slot_end: datetime) -> TimeBudget:
    tm = cfg["time_model"]
    budget_min = int(tm.get("time_budget_min", 18))
    cutoff_before = int(tm.get("confirm_cutoff_min_before_start", 5))
    budget_end = decision_start + timedelta(minutes=budget_min)
    confirm_cutoff = slot_start - timedelta(minutes=cutoff_before)
    return TimeBudget(decision_start=decision_start, slot_start=slot_start, slot_end=slot_end, budget_end=budget_end, confirm_cutoff=confirm_cutoff)

def can_attempt(now: datetime, tb: TimeBudget) -> bool:
    return now < tb.budget_end and now < tb.confirm_cutoff

def confirm_valid(confirm_time: datetime, tb: TimeBudget) -> bool:
    # confirmation must be before cutoff (and certainly before slot end)
    return confirm_time <= tb.confirm_cutoff
