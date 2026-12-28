"""Interaction-constrained additive boosting restricted to screened cross-domain pairs."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

from .screening import InteractionScreener

DEFAULT_GA2M = dict(max_depth=2, learning_rate=0.04, n_estimators=500, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=5, tree_method="hist", max_bin=128, n_jobs=1, reg_lambda=5.0)

Pair = Tuple[str, str]


def interaction_sets(columns: Sequence[str], pairs: Sequence[Pair]) -> List[List[str]]:
    """Admissible variable sets: every single feature plus every selected pair."""
    return [[c] for c in columns] + [[a, b] for a, b in pairs]


class CrossDomainGA2M:
    """Generalised additive model with pairwise interactions between feature domains.

    Each boosted tree of depth two may split on one feature or on one screened pair, so the fitted log-odds is

        logit p(x) = b0 + sum_j f_j(x_j) + sum_{(j,k) in P} f_jk(x_j, x_k),

    and the TreeSHAP interaction values of the ensemble recover these components exactly.

    Parameters
    ----------
    n_pairs : number of pairs selected by the screener (0 gives a pure additive model).
    pair_mode : "cross", "within", "any" or "random" (see ``InteractionScreener``).
    seeds : random seeds of the averaged ensemble members.
    scale_pos_weight : weight of the positive class.
    params : overrides of the XGBoost parameters of the members.
    screener : optional pre-configured ``InteractionScreener``.
    """

    def __init__(self, n_pairs: int = 10, pair_mode: str = "cross", seeds: Sequence[int] = (0, 1),
                 scale_pos_weight: float = 10.0, params: Optional[dict] = None,
                 screener: Optional[InteractionScreener] = None):
        self.n_pairs = n_pairs
        self.pair_mode = pair_mode
        self.seeds = tuple(seeds)
        self.scale_pos_weight = scale_pos_weight
        self.params = dict(DEFAULT_GA2M, **(params or {}))
        self.screener = screener

    def fit(self, X: pd.DataFrame, y: np.ndarray, domains: Dict[str, str],
            pairs: Optional[Sequence[Pair]] = None) -> "CrossDomainGA2M":
        """Fit the model. ``domains`` maps every column of ``X`` to a domain label. Passing ``pairs`` skips screening."""
        missing = [c for c in X.columns if c not in domains]
        if missing:
            raise KeyError(f"no domain given for columns {missing[:5]}")
        y = np.asarray(y).astype(int)
        self.columns_ = list(X.columns)
        self.domains_ = {c: domains[c] for c in self.columns_}
        if pairs is not None:
            self.pairs_ = [tuple(p) for p in pairs]
        elif self.n_pairs > 0:
            scr = self.screener or InteractionScreener(n_pairs=self.n_pairs, mode=self.pair_mode,
                                                       scale_pos_weight=self.scale_pos_weight)
            self.screener_ = scr.fit(X, y, self.domains_)
            self.pairs_ = list(scr.pairs_)
        else:
            self.pairs_ = []
        cons = interaction_sets(self.columns_, self.pairs_)
        self.models_ = [xgb.XGBClassifier(random_state=s, scale_pos_weight=self.scale_pos_weight,
                                          interaction_constraints=cons, **self.params).fit(X, y)
                        for s in self.seeds]
        return self

    def predict_proba_members(self, X: pd.DataFrame) -> List[np.ndarray]:
        """Positive-class probability of each ensemble member."""
        return [m.predict_proba(X[self.columns_])[:, 1] for m in self.models_]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.mean(self.predict_proba_members(X), axis=0)
        return np.column_stack([1 - p, p])

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        """Mean log-odds of the members (an additive model with the same components)."""
        return np.mean([m.predict(X[self.columns_], output_margin=True) for m in self.models_], axis=0)

    def explain(self, X: pd.DataFrame):
        """Exact decomposition of the mean log-odds into main effects and pair interactions."""
        from .explain import decompose
        return decompose(self, X)
