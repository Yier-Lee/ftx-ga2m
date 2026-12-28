"""ESGE-style ensemble (Fan et al., 2026): logistic regression, LightGBM and CatBoost weighted by their
company-isolated five-fold validation PR-AUC on the training window."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .classic import features


class ESGEModel:
    def __init__(self, features=("raw_fin", "fin", "raw_tax", "tax", "resid"), n_folds: int = 5, seed: int = 0):
        self.features, self.n_folds, self.seed = features, n_folds, seed

    def learners(self):
        from catboost import CatBoostClassifier
        s = self.seed
        return {
            "lr": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                        LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")),
            "lgbm": lambda: lgb.LGBMClassifier(num_leaves=31, n_estimators=400, learning_rate=0.03, colsample_bytree=0.8,
                                               subsample=0.8, subsample_freq=1, min_child_samples=20, is_unbalance=True,
                                               random_state=s, verbose=-1, n_jobs=1),
            "cat": lambda: CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, auto_class_weights="Balanced",
                                              random_seed=s, verbose=0, thread_count=1)}

    def run(self, panel, test_year, label, protocol):
        X = features(panel, test_year, self.features)
        tr, te, ytr, yte = protocol.split(panel.meta, test_year, label)
        Xtr, Xte = X[tr], X[te]
        groups = panel.meta.gvkey.values[tr]
        makers = self.learners()
        w = {}
        for name, make in makers.items():
            oof = np.zeros(len(ytr))
            for a, b in GroupKFold(n_splits=self.n_folds).split(Xtr, groups=groups):
                oof[b] = make().fit(Xtr.iloc[a], ytr[a]).predict_proba(Xtr.iloc[b])[:, 1]
            w[name] = average_precision_score(ytr, oof)
        total = sum(w.values())
        score = np.zeros(len(Xte))
        for name, make in makers.items():
            score += w[name] / total * make().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        return [score], yte, {"weights": {k: v / total for k, v in w.items()}}
