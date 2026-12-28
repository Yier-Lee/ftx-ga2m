"""TRACE (Chen, Zhang & Han, 2023): cross-fitted tax-consistency residuals with dollar and peer-rank views.

Four residuals (tax expense, taxes payable and their changes, scaled by average assets) are standardised deviations
from cross-fitted conditional medians, scaled by cross-fitted conditional absolute deviations. Both are LightGBM
models with absolute loss fitted within each fiscal year. The residuals are appended to the 28 raw items and to their
within-year percentile ranks; two LightGBM members per view with class-conditional bagging are averaged on the
log-odds scale.
"""
from __future__ import annotations

import pickle
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ..accounting.data import RAW28
from ..accounting.indicators import lagged, safe_div

EXPECTATION = dict(n_estimators=150, num_leaves=15, learning_rate=0.05, min_child_samples=40, verbose=-1, n_jobs=1)
MEMBER = dict(num_leaves=15, n_estimators=200, learning_rate=0.05, colsample_bytree=0.7, reg_lambda=1.0,
              bagging_freq=1, pos_bagging_fraction=1.0, neg_bagging_fraction=0.3, verbose=-1, n_jobs=1)


def tax_consistency_residuals(d: pd.DataFrame, n_folds: int = 5, floor: float = 0.1, seed: int = 0) -> pd.DataFrame:
    L = lagged(d, RAW28)
    A = (d["at"] + L["at"]) / 2
    A = A.where(A > 0, d["at"])
    pti = d.ib + d.txt
    mve = d.csho * d.prcc_f
    base = pd.DataFrame({
        "pti_a": safe_div(pti, A), "loss": (pti < 0).astype(float), "log_at": np.log1p(d["at"].clip(lower=0)),
        "lev": safe_div(d["lt"], d["at"]), "turn": safe_div(d.sale, A), "ppe_a": safe_div(d.ppegt, d["at"]),
        "che_a": safe_div(d.che, d["at"]), "xint_a": safe_div(d.xint, A), "dp_a": safe_div(d.dp, A),
        "re_a": safe_div(d.re, d["at"]), "rect_a": safe_div(d.rect, d["at"]), "invt_a": safe_div(d.invt, d["at"]),
        "sgr": safe_div(d.sale - L.sale, L.sale), "log_mve": np.log1p(mve.clip(lower=0))})
    txt_a, txp_a = safe_div(d.txt, A), safe_div(d.txp, A)
    targets = {
        "tcr_txt": (txt_a, txp_a, safe_div(L.txt, A), False),
        "tcr_txp": (txp_a, txt_a, safe_div(L.txp, A), False),
        "tcr_dtxp": (safe_div(d.txp - L.txp, A), txt_a, safe_div(L.txp, A), True),
        "tcr_dtxt": (safe_div(d.txt - L.txt, A), txp_a, safe_div(L.txt, A), True)}
    dpti = safe_div(pti - (L.ib + L.txt), A)
    out = pd.DataFrame(index=d.index, columns=list(targets), dtype=float)
    years = d.fyear.values
    for name, (y, other, prior, change) in targets.items():
        X = base.copy()
        X["other"] = other
        X["prior"] = prior
        if change:
            X["dpti"] = dpti
        X = X.replace([np.inf, -np.inf], np.nan).values
        y = np.asarray(y, float)
        z = np.full(len(y), np.nan)
        for fy in np.unique(years):
            idx = np.where((years == fy) & np.isfinite(y))[0]
            if len(idx) < 200:
                continue
            folds = list(KFold(n_folds, shuffle=True, random_state=seed).split(idx))
            med = np.full(len(idx), np.nan)
            for a, b in folds:
                m = lgb.LGBMRegressor(objective="l1", random_state=seed, **EXPECTATION).fit(X[idx[a]], y[idx[a]])
                med[b] = m.predict(X[idx[b]])
            absr = np.abs(y[idx] - med)
            mad = np.full(len(idx), np.nan)
            for a, b in folds:
                m = lgb.LGBMRegressor(objective="l1", random_state=seed, **EXPECTATION).fit(X[idx[a]], absr[a])
                mad[b] = m.predict(X[idx[b]])
            yy = y[idx]
            unc = 1.4826 * np.median(np.abs(yy - np.median(yy)))
            scale = np.maximum(1.4826 * np.clip(mad, 0, None), floor * unc + 1e-9)
            z[idx] = np.clip((yy - med) / scale, -10, 10)
        out[name] = z
    return out


class TRACEModel:
    def __init__(self, replicates: Sequence[int] = (0, 1), params=None):
        self.replicates = tuple(replicates)
        self.params = dict(MEMBER, **(params or {}))
        self._views = None

    def views(self, panel):
        if self._views is None:
            path = panel.cache_dir / "trace_tcr.pkl" if panel.cache_dir else None
            if path is not None and path.exists():
                tcr = pickle.load(open(path, "rb"))
            else:
                tcr = tax_consistency_residuals(panel.frame)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pickle.dump(tcr, open(path, "wb"))
            d = panel.frame
            dollar = pd.concat([d[RAW28].reset_index(drop=True), tcr.reset_index(drop=True)], axis=1)
            rank = d[RAW28].groupby(d.fyear).rank(pct=True, method="average").add_prefix("rk_").reset_index(drop=True)
            self._views = (dollar, pd.concat([rank, tcr.reset_index(drop=True)], axis=1))
        return self._views

    def run(self, panel, test_year, label, protocol):
        Xd, Xp = self.views(panel)
        tr, te, ytr, yte = protocol.split(panel.meta, test_year, label)
        reps = []
        for r in self.replicates:
            logits = []
            for view in (Xd, Xp):
                for s in (0, 1):
                    m = lgb.LGBMClassifier(random_state=100 * r + s + 7, **self.params).fit(view[tr], ytr)
                    logits.append(m.predict(view[te], raw_score=True))
            reps.append(1 / (1 + np.exp(-np.mean(logits, axis=0))))
        return reps, yte, {}
