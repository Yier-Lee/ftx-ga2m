"""Misstatement labels derived from AAER firm-years."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_labels(d: pd.DataFrame) -> pd.DataFrame:
    """Contemporaneous and forward-looking labels.

    misstate   : the firm-year is misstated according to an AAER
    onset_next : the firm is clean in t and a misstatement starts in t+1 (NaN if t is misstated or t+1 is missing)
    onset_over : onset_next restricted to income-increasing cases (understatement onsets set to NaN)
    onset_2y   : the firm is clean in t and misstated in t+1 or t+2
    """
    meta = d[["fyear", "gvkey", "p_aaer", "misstate", "understate"]].copy()
    g = d.groupby("gvkey")
    nxt = g.misstate.shift(-1)
    consec1 = (g.fyear.shift(-1) - d.fyear) == 1
    consec2 = (g.fyear.shift(-2) - d.fyear) == 2
    meta["onset_next"] = np.where(consec1 & (d.misstate == 0), (nxt == 1).astype(float), np.nan)
    meta["onset_over"] = np.where(g.understate.shift(-1) == 1, np.nan, meta.onset_next)
    nxt2 = g.misstate.shift(-2)
    meta["onset_2y"] = np.where(consec1 & consec2 & (d.misstate == 0), ((nxt == 1) | (nxt2 == 1)).astype(float), np.nan)
    return meta
