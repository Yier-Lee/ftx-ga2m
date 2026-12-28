"""Exact decomposition of a fitted CrossDomainGA2M and the warning value of its feature pairs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from ..evaluation.metrics import auc


@dataclass
class Decomposition:
    """Per-observation contributions to the mean log-odds.

    main : DataFrame (n x p) of main-effect contributions.
    pairs : dict mapping each screened pair to its pure interaction contribution (n,).
    bias : intercept (expected log-odds).
    domains : feature -> domain mapping.
    """

    main: pd.DataFrame
    pairs: Dict[Tuple[str, str], np.ndarray]
    bias: np.ndarray
    domains: Dict[str, str]

    def by_domain(self) -> pd.DataFrame:
        """Sum of main effects per domain plus one column for all cross-domain interactions."""
        out = {}
        for d in dict.fromkeys(self.domains.values()):
            cols = [c for c in self.main.columns if self.domains[c] == d]
            out[d] = self.main[cols].sum(axis=1).values
        out["interaction"] = (np.sum(list(self.pairs.values()), axis=0) if self.pairs
                              else np.zeros(len(self.main)))
        return pd.DataFrame(out, index=self.main.index)

    def total(self) -> np.ndarray:
        return self.bias + self.by_domain().sum(axis=1).values

    def combination(self, pair: Tuple[str, str]) -> np.ndarray:
        """Combination indicator c_jk = f_j + f_k + f_jk of a screened pair."""
        a, b = pair
        return self.main[a].values + self.main[b].values + self.pairs[pair]

    def importance(self) -> pd.Series:
        """Mean absolute main-effect contribution of each feature."""
        return self.main.abs().mean().sort_values(ascending=False)


def decompose(model, X: pd.DataFrame) -> Decomposition:
    cols = model.columns_
    ix = {c: k for k, c in enumerate(cols)}
    inter = np.mean([m.get_booster().predict(xgb.DMatrix(X[cols]), pred_interactions=True)
                 for m in model.models_], axis=0)
    bias = inter[:, -1, -1]
    core = inter[:, :-1, :-1]
    main = pd.DataFrame(np.einsum("nii->ni", core), columns=cols, index=X.index)
    pairs = {(a, b): 2 * core[:, ix[a], ix[b]] for a, b in model.pairs_}
    return Decomposition(main=main, pairs=pairs, bias=bias, domains=model.domains_)


def pair_warning_value(dec: Decomposition, y: np.ndarray, top: float = 0.10) -> pd.DataFrame:
    """Out-of-sample warning value of every screened pair.

    auc_combination : AUC of c_jk = f_j + f_k + f_jk
    auc_mains       : AUC of f_j + f_k
    synergy         : auc_combination - auc_mains (gain from the pure interaction term)
    lift            : positive rate among the top ``top`` share of c_jk divided by the base rate
    """
    y = np.asarray(y).astype(int)
    rows = []
    for (a, b), inter in dec.pairs.items():
        c = dec.combination((a, b))
        mains = dec.main[a].values + dec.main[b].values
        rows.append(dict(feature_a=a, feature_b=b, auc_combination=auc(y, c), auc_mains=auc(y, mains),
                         auc_interaction=auc(y, inter), auc_a=auc(y, dec.main[a].values), auc_b=auc(y, dec.main[b].values),
                         lift=y[c >= np.quantile(c, 1 - top)].mean() / max(y.mean(), 1e-12),
                         magnitude=np.abs(inter).mean()))
    df = pd.DataFrame(rows)
    if len(df):
        df["synergy"] = df.auc_combination - df.auc_mains
    return df
