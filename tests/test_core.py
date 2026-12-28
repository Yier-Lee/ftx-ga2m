import numpy as np
import pandas as pd
import xgboost as xgb

from ftxga2m import CrossDomainGA2M, CrossViewResidualizer, InteractionScreener, ResidualTarget, pair_warning_value
from ftxga2m.core import candidate_pairs


def test_candidate_pairs_modes():
    cols = ["a0", "a1", "b0"]
    dom = {"a0": "A", "a1": "A", "b0": "B"}
    assert candidate_pairs(cols, dom, "cross") == [(0, 2), (1, 2)]
    assert candidate_pairs(cols, dom, "within") == [(0, 1)]
    assert len(candidate_pairs(cols, dom, "any")) == 3


def test_screener_recovers_planted_cross_domain_pair(two_domain_data):
    X, y, dom = two_domain_data
    scr = InteractionScreener(n_pairs=3, mode="cross").fit(X, y, dom)
    assert set(scr.pairs_[0]) == {"a1", "b1"}
    assert all(dom[a] != dom[b] for a, b in scr.pairs_)


def test_random_and_within_modes(two_domain_data):
    X, y, dom = two_domain_data
    assert len(InteractionScreener(n_pairs=4, mode="random").fit(X, y, dom).pairs_) == 4
    within = InteractionScreener(n_pairs=4, mode="within").fit(X, y, dom).pairs_
    assert all(dom[a] == dom[b] for a, b in within)


def test_model_decomposition_is_exact(two_domain_data):
    X, y, dom = two_domain_data
    m = CrossDomainGA2M(n_pairs=2, seeds=(0, 1), params={"n_estimators": 150}).fit(X, y, dom)
    dec = m.explain(X.iloc[:500])
    assert np.allclose(dec.total(), m.decision_function(X.iloc[:500]), atol=1e-3)
    proba = m.predict_proba(X.iloc[:10])
    assert proba.shape == (10, 2) and np.allclose(proba.sum(1), 1)
    # interaction mass outside the screened pairs is zero
    inter = m.models_[0].get_booster().predict(xgb.DMatrix(X.iloc[:300]), pred_interactions=True)[:, :-1, :-1]
    ix = {c: k for k, c in enumerate(X.columns)}
    allowed = np.eye(X.shape[1], dtype=bool)
    for a, b in m.pairs_:
        allowed[ix[a], ix[b]] = allowed[ix[b], ix[a]] = True
    assert np.abs(inter[:, ~allowed]).max() < 1e-5
    table = pair_warning_value(dec, y[:500])
    assert {"auc_combination", "synergy", "lift"} <= set(table.columns)


def test_fixed_pairs_and_additive_model(two_domain_data):
    X, y, dom = two_domain_data
    m = CrossDomainGA2M(n_pairs=0, seeds=(0,), params={"n_estimators": 50}).fit(X, y, dom)
    assert m.pairs_ == []
    m = CrossDomainGA2M(seeds=(0,), params={"n_estimators": 50}).fit(X, y, dom, pairs=[("a1", "b1")])
    assert m.pairs_ == [("a1", "b1")]


def test_residualizer_crossfit_and_standardisation():
    rng = np.random.default_rng(3)
    n = 3000
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["t"] = 2 * df.x1 - df.x2 + rng.normal(scale=0.3, size=n)
    groups = np.repeat(np.arange(n // 5), 5)
    year = np.repeat([2000, 2001, 2002], n // 3)
    train, test = year < 2002, year == 2002
    peer = pd.DataFrame({"year": year})
    res = CrossViewResidualizer([ResidualTarget("r_t", "t", ["x1", "x2"])], n_folds=3,
                                regressor_params={"n_estimators": 60})
    R = res.fit_transform(df, train, test, groups, peer_groups=peer)
    assert list(R.columns) == ["r_t", "r_abs_sum"]
    assert R.r_t.abs().max() <= 10
    for y in (2000, 2001, 2002):
        assert abs(np.nanmedian(R.r_t[year == y])) < 1e-6
    # most of the part of the target that the other view predicts is removed
    assert np.corrcoef(R.r_t, df.x1)[0, 1] ** 2 < 0.25 * np.corrcoef(df.t, df.x1)[0, 1] ** 2
