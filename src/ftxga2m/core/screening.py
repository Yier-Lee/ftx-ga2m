"""Cross-domain interaction screening with class-balanced TreeSHAP interaction strength."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

DEFAULT_PROBE = dict(max_depth=3, learning_rate=0.05, n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                     min_child_weight=5, tree_method="hist", n_jobs=1)

MODES = ("cross", "within", "any", "random")


def candidate_pairs(columns: List[str], domains: Dict[str, str], mode: str = "cross") -> List[Tuple[int, int]]:
    """Index pairs admitted by ``mode``: across domains, within a domain, any pair, or random cross pairs."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    p = len(columns)
    out = []
    for i in range(p):
        for j in range(i + 1, p):
            cross = domains[columns[i]] != domains[columns[j]]
            if mode in ("cross", "random") and cross:
                out.append((i, j))
            elif mode == "within" and not cross:
                out.append((i, j))
            elif mode == "any":
                out.append((i, j))
    return out


class InteractionScreener:
    """Ranks candidate feature pairs by the mean absolute TreeSHAP interaction value of an unconstrained probe.

    The interaction strength is averaged over a screening set that contains every positive and a random sample of
    negatives, with both classes weighted equally, so that rare positives are not swamped by the majority class.
    Only pairs whose members belong to different domains are considered when ``mode="cross"``.
    """

    def __init__(self, n_pairs: int = 10, mode: str = "cross", n_negatives: int = 4000,
                 scale_pos_weight: float = 10.0, probe_params: Optional[dict] = None, random_state: int = 0):
        self.n_pairs = n_pairs
        self.mode = mode
        self.n_negatives = n_negatives
        self.scale_pos_weight = scale_pos_weight
        self.probe_params = dict(DEFAULT_PROBE, **(probe_params or {}))
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: np.ndarray, domains: Dict[str, str]) -> "InteractionScreener":
        y = np.asarray(y).astype(int)
        rng = np.random.default_rng(self.random_state)
        cols = list(X.columns)
        p = len(cols)
        cand = candidate_pairs(cols, domains, self.mode)
        self.scores_ = None
        if self.mode == "random":
            sel = rng.choice(len(cand), size=self.n_pairs, replace=False)
            self.pairs_ = [(cols[cand[s][0]], cols[cand[s][1]]) for s in sel]
            return self
        probe = xgb.XGBClassifier(random_state=self.random_state, scale_pos_weight=self.scale_pos_weight,
                                  **self.probe_params).fit(X.values, y)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        neg = rng.choice(neg, size=min(self.n_negatives, len(neg)), replace=False)
        sub = np.concatenate([pos, neg])
        w = np.concatenate([np.full(len(pos), 0.5 / len(pos)), np.full(len(neg), 0.5 / len(neg))])
        inter = probe.get_booster().predict(xgb.DMatrix(X.values[sub]), pred_interactions=True)[:, :p, :p]
        S = np.einsum("n,nij->ij", w, np.abs(inter))
        scored = sorted([(S[i, j] + S[j, i], cols[i], cols[j]) for (i, j) in cand], reverse=True)
        self.scores_ = pd.DataFrame(scored, columns=["strength", "feature_a", "feature_b"])
        self.pairs_ = [(a, b) for _, a, b in scored[: self.n_pairs]]
        return self
