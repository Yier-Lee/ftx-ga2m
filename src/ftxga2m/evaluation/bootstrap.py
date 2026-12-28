"""Paired bootstrap for differences between two rolling evaluations."""
from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np

from .metrics import auc, top_k


def paired_bootstrap(res_a: Mapping[int, Tuple[np.ndarray, np.ndarray]], res_b: Mapping[int, Tuple[np.ndarray, np.ndarray]],
                     n_boot: int = 500, share: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Resample positives and negatives within each test year; returns the mean difference (A - B) of the
    year-averaged AUC and of the top-``share`` sensitivity, 95% percentile intervals and one-sided p-values."""
    rng = np.random.default_rng(seed)
    years = sorted(res_a)
    d_auc, d_sens = [], []
    for _ in range(n_boot):
        a_auc, b_auc = [], []
        ha = hb = P = 0
        for t in years:
            y = np.asarray(res_a[t][1]).astype(int)
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            yb, sa, sb = y[ix], np.asarray(res_a[t][0])[ix], np.asarray(res_b[t][0])[ix]
            a_auc.append(auc(yb, sa))
            b_auc.append(auc(yb, sb))
            ha += top_k(yb, sa, share)[0]
            hb += top_k(yb, sb, share)[0]
            P += yb.sum()
        d_auc.append(np.mean(a_auc) - np.mean(b_auc))
        d_sens.append((ha - hb) / P)
    d_auc, d_sens = np.array(d_auc), np.array(d_sens)
    return dict(dauc=float(d_auc.mean()), dauc_lo=float(np.percentile(d_auc, 2.5)), dauc_hi=float(np.percentile(d_auc, 97.5)),
                p_auc=float((d_auc <= 0).mean()), dsens=float(d_sens.mean()), dsens_lo=float(np.percentile(d_sens, 2.5)),
                dsens_hi=float(np.percentile(d_sens, 97.5)), p_sens=float((d_sens <= 0).mean()))
