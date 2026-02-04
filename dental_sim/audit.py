from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np

def corr_safe(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    m = a.notna() & b.notna()
    if m.sum() < 3:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0,1])

def fee_correlation_checks(case_df: pd.DataFrame, fee_col: str, accept_col: str, show_col: str) -> Dict[str, float]:
    out = {}
    if fee_col in case_df.columns and accept_col in case_df.columns:
        out["corr_fee_accept_prob"] = corr_safe(case_df[fee_col], case_df[accept_col])
    else:
        out["corr_fee_accept_prob"] = 0.0
    if fee_col in case_df.columns and show_col in case_df.columns:
        out["corr_fee_show_prob"] = corr_safe(case_df[fee_col], case_df[show_col])
    else:
        out["corr_fee_show_prob"] = 0.0
    return out
