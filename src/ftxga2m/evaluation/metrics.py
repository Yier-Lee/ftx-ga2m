"""Ranking metrics for rare-event screening (definitions follow Bao et al., 2020)."""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Tuple

import numpy as np
from scipy.stats import rankdata


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney form, ties averaged)."""
    y = np.asarray(y).astype(int)
    r = rankdata(s)
    P = y.sum()
    N = len(y) - P
    if P == 0 or N == 0:
        return float("nan")
    return float((r[y == 1].sum() - P * (P + 1) / 2) / (P * N))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Mean precision at the rank of every positive (stable ordering for ties)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-np.asarray(s), kind="mergesort")
    h = y[order]
    if h.sum() == 0:
        return float("nan")
    c = np.cumsum(h)
    return float((c[h == 1] / (np.where(h == 1)[0] + 1)).mean())


def top_k(y: np.ndarray, s: np.ndarray, share: float) -> Tuple[int, int, float]:
    """Hits among the top ``share`` of observations, the number flagged and NDCG@share."""
    y = np.asarray(y).astype(int)
    k = int(round(len(y) * share))
    order = np.argsort(-np.asarray(s), kind="mergesort")
    h = y[order[:k]]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    z = disc[: min(k, y.sum())].sum()
    return int(h.sum()), k, float((h * disc).sum() / z) if z > 0 else 0.0


def year_metrics(y: np.ndarray, s: np.ndarray, share: float = 0.01) -> Dict[str, float]:
    """AUC, AP, NDCG, sensitivity and precision at ``share`` for a single test year."""
    hits, k, ndcg = top_k(y, s, share)
    P = int(np.asarray(y).sum())
    return dict(auc=auc(y, s), ap=average_precision(y, s), ndcg=ndcg, sens=hits / max(P, 1), prec=hits / max(k, 1))


def summarize(results: Mapping[int, Tuple[np.ndarray, np.ndarray]], shares: Iterable[float] = (0.01, 0.05)) -> Dict[str, float]:
    """Aggregate a rolling evaluation ``{year: (scores, labels)}``.

    auc_mean / auc_sd : mean and standard deviation of the annual AUC
    auc_pooled / ap_pooled : AUC and AP of within-year percentile ranks pooled over years
    sens@k / prec@k : hits in the annual top-k share over all positives / over all flagged firms
    ndcg@k : mean annual NDCG@k
    """
    years = sorted(results)
    aucs = [auc(results[t][1], results[t][0]) for t in years]
    out = {"auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs))}
    pr = np.concatenate([rankdata(results[t][0]) / len(results[t][0]) for t in years])
    py = np.concatenate([np.asarray(results[t][1]).astype(int) for t in years])
    out["auc_pooled"] = auc(py, pr)
    out["ap_pooled"] = average_precision(py, pr)
    P = int(py.sum())
    for k in shares:
        hits = flagged = 0
        nd = []
        for t in years:
            h, kk, n = top_k(results[t][1], results[t][0], k)
            hits += h
            flagged += kk
            nd.append(n)
        out[f"sens@{k}"] = hits / max(P, 1)
        out[f"prec@{k}"] = hits / max(flagged, 1)
        out[f"ndcg@{k}"] = float(np.mean(nd))
        out[f"hits@{k}"] = hits
    out["positives"] = P
    return out


def capture_curve(results: Mapping[int, Tuple[np.ndarray, np.ndarray]], shares: Iterable[float]) -> np.ndarray:
    """Share of all positives captured when the top ``share`` of firms is flagged in every year."""
    years = sorted(results)
    P = sum(int(np.asarray(results[t][1]).sum()) for t in years)
    return np.array([sum(top_k(results[t][1], results[t][0], q)[0] for t in years) / max(P, 1) for q in shares])
