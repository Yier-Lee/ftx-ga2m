"""Financial-view and tax-view indicators built from 10-K items."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .data import DECHOW14, RAW28

FIN_RESIDUAL_EXCLUDE = ["EBIT"]   # EBIT over assets contains the tax charge
PURE_TAX = ["tax_a", "d_tax_a", "txp_a", "d_txp", "tax_vol", "txp_txt", "sign_incons"]


def safe_div(a, b) -> np.ndarray:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    out = np.full_like(a, np.nan)
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 1e-9)
    out[m] = a[m] / b[m]
    return out


def statutory_rate(fyear) -> np.ndarray:
    """Top U.S. federal corporate rate: 34% up to fiscal 1992, 35% afterwards."""
    return np.where(np.asarray(fyear) <= 1992, 0.34, 0.35)


def lagged(d: pd.DataFrame, cols, firm: str = "gvkey", year: str = "fyear") -> pd.DataFrame:
    """Prior-year values, set to NaN when the previous record is not the immediately preceding fiscal year."""
    g = d.groupby(firm)
    consec = (d[year] - g[year].shift(1)) == 1
    return pd.DataFrame({c: g[c].shift(1).where(consec) for c in cols}, index=d.index)


def winsorize_by_year(X: pd.DataFrame, year: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if X[c].nunique() > 2:
            lo = X.groupby(year)[c].transform(lambda s: s.quantile(lower))
            hi = X.groupby(year)[c].transform(lambda s: s.quantile(upper))
            X[c] = X[c].clip(lo, hi)
    return X


def build_views(d: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Financial view F (28 indicators), tax view T (13 indicators) and the 28 raw items."""
    L = lagged(d, ["at", "act", "che", "lct", "dlc", "txp", "txt", "ib", "sale", "rect", "invt", "cogs"])
    avg_at = (d["at"] + L["at"]) / 2
    avg_at = avg_at.where(avg_at > 0, d["at"])
    tau = statutory_rate(d.fyear)

    F = {c: d[c].values for c in DECHOW14}
    F["roa"] = safe_div(d.ib, avg_at)
    F["size"] = np.log1p(d["at"].clip(lower=0))
    F["mve"] = np.log1p((d.csho * d.prcc_f).clip(lower=0))
    F["lev"] = safe_div(d["lt"], d["at"])
    F["loss"] = (d.ib < 0).astype(float).values
    F["sgr"] = safe_div(d.sale - L.sale, L.sale)
    F["curr"] = safe_div(d.act, d.lct)
    F["gm"] = safe_div(d.sale - d.cogs, d.sale)
    F["rec_s"] = safe_div(d.rect, d.sale)
    F["inv_a"] = safe_div(d.invt, d["at"])
    F["int_a"] = safe_div(d.xint, avg_at)
    F["sstk_a"] = safe_div(d.sstk, avg_at)
    # balance-sheet accruals with taxes payable kept inside operating liabilities: no tax account enters F
    acc = ((d.act - d.che) - (L.act - L.che)) - ((d.lct - d.dlc) - (L.lct - L.dlc)) - d.dp
    F["acc"] = safe_div(acc, avg_at)
    F["cfo"] = F["roa"] - F["acc"]

    pti = d.ib + d.txt
    L_pti = L.ib + L.txt
    etr = safe_div(d.txt, pti)
    etr[(pti <= 0).values] = np.nan
    etr = np.clip(etr, 0, 1)
    L_etr = safe_div(L.txt, L_pti)
    L_etr[(L_pti <= 0).values] = np.nan
    L_etr = np.clip(L_etr, 0, 1)
    T = {"etr": etr, "etr_gap": etr - tau, "d_etr": etr - L_etr,
         "tax_a": safe_div(d.txt, avg_at), "d_tax_a": safe_div(d.txt - L.txt, avg_at),
         "tii_gap": safe_div(pti - d.txt / tau, avg_at)}
    T["d_tii_gap"] = T["tii_gap"] - safe_div(L_pti - L.txt / statutory_rate(d.fyear - 1), avg_at)
    T["txp_a"] = safe_div(d.txp, avg_at)
    T["d_txp"] = safe_div(d.txp - L.txp, avg_at)
    T["txp_txt"] = np.clip(safe_div(d.txp, np.abs(d.txt)), 0, 5)
    T["tax_cash_gap"] = safe_div(d.txt / tau, avg_at) - F["cfo"]
    T["sign_incons"] = (((pti > 0) & (d.txt <= 0)) | ((pti < 0) & (d.txt > 0))).astype(float).values
    tax_a = pd.Series(T["tax_a"], index=d.index)
    T["tax_vol"] = tax_a.groupby(d.gvkey).transform(lambda s: s.rolling(3, min_periods=2).std()).values

    Fd = pd.DataFrame(F, index=d.index).replace([np.inf, -np.inf], np.nan)
    Td = pd.DataFrame(T, index=d.index).replace([np.inf, -np.inf], np.nan)
    Fd = winsorize_by_year(Fd, d.fyear)
    Td = winsorize_by_year(Td, d.fyear)
    return Fd, Td, d[RAW28].copy()
