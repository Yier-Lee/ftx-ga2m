"""Post-hoc analysis of stored FTX-GA2M decompositions: pair warning value, component AUCs, stability."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..evaluation.metrics import auc


def pair_table(res: dict, top: float = 0.10, min_years: int = 1) -> pd.DataFrame:
    """Warning value of every screened pair, averaged over the test years in which it was selected."""
    rows = []
    for year, (_, y, extra) in res.items():
        for (a, b), v in extra["decomposition"]["pairs"].items():
            c = v["main_a"] + v["main_b"] + v["interaction"]
            mains = v["main_a"] + v["main_b"]
            rows.append(dict(year=year, feature_a=a, feature_b=b, auc_combination=auc(y, c), auc_mains=auc(y, mains),
                             auc_interaction=auc(y, v["interaction"]),
                             lift=y[c >= np.quantile(c, 1 - top)].mean() / max(y.mean(), 1e-12)))
    df = pd.DataFrame(rows)
    df["synergy"] = df.auc_combination - df.auc_mains
    g = df.groupby(["feature_a", "feature_b"]).agg(years=("year", "size"), auc_combination=("auc_combination", "mean"),
                                                   auc_mains=("auc_mains", "mean"), synergy=("synergy", "mean"),
                                                   lift=("lift", "mean")).reset_index()
    return g[g.years >= min_years].sort_values(["years", "auc_combination"], ascending=False).reset_index(drop=True)


def component_table(res: dict) -> pd.DataFrame:
    """Out-of-sample AUC of each domain component, the interaction component and the full log-odds, by year."""
    rows = []
    for year, (_, y, extra) in res.items():
        comp = extra["decomposition"]["by_domain"]
        row = {"year": year, **{f"auc_{c}": auc(y, comp[c].values) for c in comp.columns}}
        row["auc_total"] = auc(y, comp.sum(axis=1).values)
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def importance_stability(res: dict) -> pd.Series:
    """Spearman correlation of main-effect importance between consecutive annual models."""
    imp = pd.DataFrame({y: v[2]["decomposition"]["importance"] for y, v in res.items()})
    years = sorted(imp.columns)
    return pd.Series({b: spearmanr(imp[a], imp[b]).correlation for a, b in zip(years[:-1], years[1:])})
