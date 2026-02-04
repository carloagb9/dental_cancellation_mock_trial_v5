from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, date, time
from typing import Optional, Dict, Any, Tuple
import math

import numpy as np
import pandas as pd


def parse_date(d: str) -> date:
    # Accepts YYYY-MM-DD
    return datetime.strptime(d, "%Y-%m-%d").date()


def parse_time(t: str) -> time:
    # Accepts HH:MM or HH:MM:SS
    fmt = "%H:%M:%S" if len(t.split(":")) == 3 else "%H:%M"
    return datetime.strptime(t, fmt).time()


def combine_datetime(d: str, t: str) -> datetime:
    return datetime.combine(parse_date(d), parse_time(t))


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        if isinstance(x, str) and x.strip() == "":
            return default
        return float(x)
    except Exception:
        return default


def safe_bool(x: Any, default: bool = False) -> bool:
    if x is None:
        return default
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(int(x))
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("1", "true", "t", "yes", "y"):
            return True
        if s in ("0", "false", "f", "no", "n"):
            return False
    return default


def mixture_triangular(rng: np.random.Generator, components: list[dict]) -> float:
    """Sample from a mixture of triangular distributions."""
    weights = np.array([c["weight"] for c in components], dtype=float)
    weights = weights / weights.sum()
    idx = rng.choice(len(components), p=weights)
    c = components[idx]
    return float(rng.triangular(c["min"], c["mode"], c["max"]))
