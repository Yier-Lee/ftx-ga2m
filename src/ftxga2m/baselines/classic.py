"""Reference detectors: logistic regression, RUSBoost, gradient boosting, random forest and Isolation Forest."""
from __future__ import annotations

from typing import Optional, Sequence

import xgboost as xgb
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..accounting.data import DECHOW14, RAW28

DEFAULT_XGB = dict(max_depth=4, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8,
                   min_child_weight=5, tree_method="hist", n_jobs=1)


def features(panel, test_year: int, spec):
    """``spec`` is "raw28", "dechow" or a list of design blocks."""
    if spec == "raw28":
        return panel.raw[RAW28]
    if spec == "dechow":
        return panel.F[DECHOW14]
    return panel.design(test_year, tuple(spec))[0]


class XGBoostModel:
    def __init__(self, features="raw28", seeds: Sequence[int] = (0, 1), scale_pos_weight: float = 10.0,
                 params: Optional[dict] = None):
        self.features, self.seeds, self.spw = features, tuple(seeds), scale_pos_weight
        self.params = dict(DEFAULT_XGB, **(params or {}))

    def run(self, panel, test_year, label, protocol):
        X = features(panel, test_year, self.features)
        tr, te, ytr, yte = protocol.split(panel.meta, test_year, label)
        ms = [xgb.XGBClassifier(random_state=s, scale_pos_weight=self.spw, **self.params).fit(X[tr], ytr)
              for s in self.seeds]
        return [m.predict_proba(X[te])[:, 1] for m in ms], yte, {}


class LogisticModel:
    def __init__(self, features="dechow", C: float = 0.1):
        self.features, self.C = features, C

    def run(self, panel, test_year, label, protocol):
        X = features(panel, test_year, self.features)
        tr, te, ytr, yte = protocol.split(panel.meta, test_year, label)
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced"))
        return [m.fit(X[tr], ytr).predict_proba(X[te])[:, 1]], yte, {}


class RUSBoostModel:
    """RUSBoost on the 28 raw items (Bao et al., 2020)."""

    def __init__(self, n_estimators: int = 300, learning_rate: float = 0.1, min_samples_leaf: int = 5, random_state: int = 0):
        self.kw = dict(n_estimators=n_estimators, learning_rate=learning_rate, random_state=random_state)
        self.min_samples_leaf = min_samples_leaf

    def run(self, panel, test_year, label, protocol):
        from imblearn.ensemble import RUSBoostClassifier
        X = panel.raw[RAW28]
        tr, te, ytr, yte = protocol.split(panel.meta, test_year, label)
        m = RUSBoostClassifier(estimator=DecisionTreeClassifier(min_samples_leaf=self.min_samples_leaf),
                               sampling_strategy=1.0, **self.kw)
        return [m.fit(X[tr].values, ytr).predict_proba(X[te].values)[:, 1]], yte, {}


class RandomForestModel:
    def __init__(self, features=("raw_fin", "fin", "raw_tax", "tax", "resid"), n_estimators: int = 200,
                 min_samples_leaf: int = 10, max_samples: float = 0.3, random_state: int = 0):
        self.features = features
        self.kw = dict(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features="sqrt",
                       max_samples=max_samples, class_weight="balanced_subsample", random_state=random_state, n_jobs=1)

    def run(self, panel, test_year, label, protocol):
        X = features(panel, test_year, self.features)
        tr, te, ytr, yte = protocol.split(panel.meta, test_year, label)
        imp = SimpleImputer(strategy="median").fit(X[tr])
        m = RandomForestClassifier(**self.kw).fit(imp.transform(X[tr]), ytr)
        return [m.predict_proba(imp.transform(X[te]))[:, 1]], yte, {}


class IsolationForestModel:
    """Label-free anomaly score."""

    def __init__(self, features=("raw_fin", "fin", "raw_tax", "tax", "resid"), n_estimators: int = 300, random_state: int = 0):
        self.features, self.n_estimators, self.random_state = features, n_estimators, random_state

    def run(self, panel, test_year, label, protocol):
        X = features(panel, test_year, self.features)
        tr, te, _, yte = protocol.split(panel.meta, test_year, label)
        imp = SimpleImputer(strategy="median").fit(X[tr])
        m = IsolationForest(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=1)
        m.fit(imp.transform(X[tr]))
        return [-m.score_samples(imp.transform(X[te]))], yte, {}
