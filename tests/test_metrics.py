import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ftxga2m.evaluation import auc, average_precision, summarize, top_k


def test_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    s = rng.normal(size=500) + y
    assert np.isclose(auc(y, s), roc_auc_score(y, s))


def test_average_precision_matches_sklearn_without_ties():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.05).astype(int)
    s = rng.normal(size=400) + 2 * y
    assert np.isclose(average_precision(y, s), average_precision_score(y, s))


def test_top_k_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0] * 10)
    s = y + np.linspace(0, 0.1, len(y))
    hits, k, ndcg = top_k(y, s, 0.1)
    assert k == 10 and hits == 10 and np.isclose(ndcg, 1.0)


def test_summarize_keys_and_ranges():
    rng = np.random.default_rng(2)
    res = {}
    for t in range(3):
        y = (rng.random(800) < 0.03).astype(int)
        res[2000 + t] = (rng.normal(size=800) + y, y)
    s = summarize(res)
    for k in ("auc_mean", "auc_pooled", "ap_pooled", "sens@0.01", "ndcg@0.05", "positives"):
        assert k in s
    assert 0.5 < s["auc_mean"] < 1.0
