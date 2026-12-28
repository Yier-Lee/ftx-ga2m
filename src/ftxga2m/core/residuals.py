"""Cross-view consistency residuals.

For each target in one view, a gradient-boosted regressor learns the value expected from the other view.
Training rows receive out-of-fold residuals (folds grouped by entity, so an entity never informs its own
expectation); test rows are scored by a model fitted on the whole training window. Residuals are then
standardised robustly, either within peer groups or globally.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

DEFAULT_REGRESSOR = dict(objective="huber", alpha=1.0, n_estimators=150, learning_rate=0.08, num_leaves=15,
                         min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         verbose=-1, n_jobs=1)


@dataclass
class ResidualTarget:
    """A quantity of one view and the columns of the other view used to predict it."""

    name: str
    target: str
    inputs: Sequence[str] = field(default_factory=list)


def quantile_bins(values: np.ndarray, by: np.ndarray, n_bins: int = 3) -> np.ndarray:
    """Equal-frequency bins of ``values`` computed separately within each level of ``by``."""
    df = pd.DataFrame({"v": values, "g": by})
    return df.groupby("g").v.transform(lambda v: pd.qcut(v.rank(method="first"), n_bins, labels=False)).values


def robust_standardize(r: np.ndarray, groups: Optional[pd.DataFrame], ok: np.ndarray, clip: float = 10.0,
                       eps: float = 1e-6) -> np.ndarray:
    """(r - median) / (1.4826 * MAD) within groups, clipped to [-clip, clip]; rows with ok=False become NaN."""
    df = pd.DataFrame({"r": np.where(ok, r, np.nan)})
    if groups is None:
        med = df.r.median()
        mad = (df.r - med).abs().median() * 1.4826
        return ((df.r - med) / (mad + eps)).clip(-clip, clip).values
    keys = list(groups.columns)
    for k in keys:
        df[k] = groups[k].values
    med = df.groupby(keys).r.transform("median")
    mad = df.groupby(keys).r.transform(lambda v: (v - v.median()).abs().median()) * 1.4826
    return ((df.r - med) / (mad + eps)).clip(-clip, clip).values


class CrossViewResidualizer:
    """Cross-fitted residuals of each target given the opposite view.

    Parameters
    ----------
    targets : list of ResidualTarget
    n_folds : number of entity-grouped folds used for the training rows.
    standardize : "peer" (robust z-score within the groups passed to ``fit_transform``), "global"
        (division by the residual standard deviation on the training rows) or None.
    aggregate : name of an extra column holding the sum of absolute standardised residuals, or None.
    """

    def __init__(self, targets: Sequence[ResidualTarget], n_folds: int = 4, standardize: Optional[str] = "peer",
                 clip: float = 10.0, aggregate: Optional[str] = "r_abs_sum", regressor_params: Optional[dict] = None,
                 random_state: int = 0):
        self.targets = list(targets)
        self.n_folds = n_folds
        self.standardize = standardize
        self.clip = clip
        self.aggregate = aggregate
        self.regressor_params = dict(DEFAULT_REGRESSOR, **(regressor_params or {}))
        self.random_state = random_state

    def _regressor(self):
        return lgb.LGBMRegressor(random_state=self.random_state, **self.regressor_params)

    def fit_transform(self, data: pd.DataFrame, train: np.ndarray, test: np.ndarray, groups: np.ndarray,
                      peer_groups: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Residuals for the rows in ``train | test`` (NaN elsewhere).

        ``groups`` holds the entity identifier of every row of ``data``; ``peer_groups`` holds the grouping keys
        for peer standardisation (same index as ``data``).
        """
        train = np.asarray(train, bool)
        test = np.asarray(test, bool)
        idx_tr, idx_te = np.where(train)[0], np.where(test)[0]
        sel = train | test
        g_tr = np.asarray(groups)[idx_tr]
        out = {}
        for t in self.targets:
            X = data[list(t.inputs)].values
            y = data[t.target].values.astype(float)
            r = np.full(len(y), np.nan)
            for a, b in GroupKFold(n_splits=self.n_folds).split(idx_tr, groups=g_tr):
                fit_i = idx_tr[a]
                fit_i = fit_i[np.isfinite(y[fit_i])]
                m = self._regressor().fit(X[fit_i], y[fit_i])
                r[idx_tr[b]] = y[idx_tr[b]] - m.predict(X[idx_tr[b]])
            ok_tr = idx_tr[np.isfinite(y[idx_tr])]
            m = self._regressor().fit(X[ok_tr], y[ok_tr])
            r[idx_te] = y[idx_te] - m.predict(X[idx_te])
            ok = np.isfinite(y) & np.isfinite(r)
            z = np.full(len(y), np.nan)
            if self.standardize == "peer":
                pg = None if peer_groups is None else peer_groups.loc[sel]
                z[sel] = robust_standardize(r[sel], pg, ok[sel], self.clip)
            elif self.standardize == "global":
                sd = np.nanstd(r[train & ok])
                z[sel] = np.where(ok[sel], r[sel] / (sd + 1e-9), np.nan)
            else:
                z[sel] = np.where(ok[sel], r[sel], np.nan)
            out[t.name] = z
        R = pd.DataFrame(out, index=data.index)
        if self.aggregate:
            R[self.aggregate] = np.nansum(np.abs(R[[t.name for t in self.targets]].values), axis=1)
        return R
