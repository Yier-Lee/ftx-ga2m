"""AGX (Chen, Han, Zhang & Yang, 2023): concept-constrained, monotone, balanced boosting ensemble.

78 features (28 raw items, 14 Dechow ratios, 21 level ratios, 6 Beneish-type indices, 9 double-entry articulation
features) are grouped into ten accounting concepts; every tree uses features of a single concept, 14 features carry
monotone constraints, and ten balanced LightGBM bags are averaged on the log-odds scale.
"""
from __future__ import annotations

import pickle
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..accounting.data import DECHOW14, RAW28
from ..accounting.indicators import lagged, safe_div, winsorize_by_year

CONCEPTS = {
    "ACC": ["dch_wc", "ch_rsst", "noa"],
    "REV": ["dch_rec", "ch_cs", "dsri", "sgi", "abrec", "rect_at", "rect_sale", "sale", "rect"],
    "COS": ["dch_inv", "ch_cm", "gmi", "abinv", "invt_at", "invt_cogs", "gm", "cogs", "invt"],
    "AQ": ["soft_assets", "aqi", "dpi", "ppegt_at", "ivao_at", "dp", "ppegt", "ivao"],
    "PERF": ["ch_roa", "ch_fcf", "roa", "EBIT", "reoa", "ib", "ni", "re", "txt", "txt_at"],
    "FIN": ["issue", "fin_raised", "sstk", "dltis", "leverage", "lvgi", "debt_at", "xint_debt", "xint", "dltt", "dlc",
            "lt", "pstk"],
    "LIQ": ["curr", "che_at", "d_che_at", "ap_cogs", "abap", "act", "lct", "che", "ivst", "ap", "txp"],
    "MKT": ["bm", "ep", "sp", "log_mve", "prcc_f", "csho"],
    "ART": ["csr", "eqr", "dbr", "txr", "bsr"],
    "SIZE": ["log_at", "log_sale", "at", "ceq"]}
MONOTONE = {c: 1 for c in ["dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs", "issue", "dsri", "gmi",
                           "aqi", "sgi", "abrec", "abinv"]}
MONOTONE["ch_roa"] = -1
MEMBER = dict(num_leaves=7, n_estimators=400, learning_rate=0.03, monotone_constraints_method="intermediate",
              verbose=-1, n_jobs=1)


def agx_features(d: pd.DataFrame) -> pd.DataFrame:
    L = lagged(d, RAW28)
    A = (d["at"] + L["at"]) / 2
    A = A.where(A > 0, d["at"])
    at = d["at"]
    mve = d.csho * d.prcc_f
    debt, L_debt = d.dltt + d.dlc, L.dltt + L.dlc
    f = {c: d[c].values for c in RAW28}
    f.update({c: d[c].values for c in DECHOW14})
    gm, L_gm = safe_div(d.sale - d.cogs, d.sale), safe_div(L.sale - L.cogs, L.sale)
    f.update({"rect_at": safe_div(d.rect, at), "rect_sale": safe_div(d.rect, d.sale), "invt_at": safe_div(d.invt, at),
              "invt_cogs": safe_div(d.invt, d.cogs), "gm": gm, "ppegt_at": safe_div(d.ppegt, at),
              "ivao_at": safe_div(d.ivao, at), "roa": safe_div(d.ib, A), "txt_at": safe_div(d.txt, A),
              "fin_raised": safe_div(d.sstk + d.dltis, A), "leverage": safe_div(d["lt"], at),
              "debt_at": safe_div(debt, at), "xint_debt": safe_div(d.xint, debt), "curr": safe_div(d.act, d.lct),
              "che_at": safe_div(d.che, at), "ap_cogs": safe_div(d.ap, d.cogs), "ep": safe_div(d.ib, mve),
              "sp": safe_div(d.sale, mve), "log_mve": np.log1p(mve.clip(lower=0)),
              "log_at": np.log1p(at.clip(lower=0)), "log_sale": np.log1p(d.sale.clip(lower=0))})
    lvg, L_lvg = safe_div(d.lct + d.dltt, at), safe_div(L.lct + L.dltt, L["at"])
    aq, L_aq = 1 - safe_div(d.act + d.ppegt, at), 1 - safe_div(L.act + L.ppegt, L["at"])
    f.update({"dsri": safe_div(safe_div(d.rect, d.sale), safe_div(L.rect, L.sale)), "gmi": safe_div(L_gm, gm),
              "aqi": safe_div(aq, L_aq), "sgi": safe_div(d.sale, L.sale), "lvgi": safe_div(lvg, L_lvg),
              "d_che_at": safe_div(d.che, at) - safe_div(L.che, L["at"])})
    f.update({"noa": safe_div((at - d.che - d.ivst) - (d["lt"] - debt), L["at"]),
              "abrec": safe_div(d.rect - safe_div(L.rect, L.sale) * d.sale, A),
              "abinv": safe_div(d.invt - safe_div(L.invt, L.cogs) * d.cogs, A),
              "abap": safe_div(d.ap - safe_div(L.ap, L.cogs) * d.cogs, A),
              "csr": safe_div(d.re - L.re - d.ni, A), "eqr": safe_div(d.ceq - L.ceq - d.ni - d.sstk, A),
              "dbr": safe_div(debt - L_debt - d.dltis, A), "txr": safe_div(d.txp - L.txp - d.txt, A),
              "bsr": safe_div(at - d["lt"] - d.ceq - d.pstk, at)})
    X = pd.DataFrame(f).replace([np.inf, -np.inf], np.nan)
    derived = [c for c in X.columns if c not in RAW28]
    X[derived] = winsorize_by_year(X[derived], d.fyear.reset_index(drop=True))
    return X


class AGXModel:
    def __init__(self, bags: int = 10, ratio: int = 5, replicates: Sequence[int] = (0, 1), params=None):
        self.bags, self.ratio, self.replicates = bags, ratio, tuple(replicates)
        self.params = dict(MEMBER, **(params or {}))
        self._X = None

    def features(self, panel):
        if self._X is None:
            path = panel.cache_dir / "agx_features.pkl" if panel.cache_dir else None
            if path is not None and path.exists():
                self._X = pickle.load(open(path, "rb"))
            else:
                self._X = agx_features(panel.frame)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pickle.dump(self._X, open(path, "wb"))
        return self._X

    def run(self, panel, test_year, label, protocol):
        X = self.features(panel)
        cols = list(X.columns)
        ix = {c: k for k, c in enumerate(cols)}
        cons = [[ix[c] for c in v] for v in CONCEPTS.values()]
        mono = [MONOTONE.get(c, 0) for c in cols]
        tr, te, ytr, yte = protocol.split(panel.meta, test_year, label)
        Xtr, Xte = X[tr].values, X[te].values
        pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
        reps = []
        for r in self.replicates:
            rng = np.random.default_rng(1000 + r)
            logits = []
            for b in range(self.bags):
                sub = np.concatenate([pos, rng.choice(neg, size=min(len(neg), self.ratio * len(pos)), replace=False)])
                m = lgb.LGBMClassifier(random_state=1000 * r + b, interaction_constraints=cons, monotone_constraints=mono,
                                       **self.params).fit(Xtr[sub], ytr[sub])
                logits.append(m.predict(Xte, raw_score=True))
            reps.append(1 / (1 + np.exp(-np.mean(logits, axis=0))))
        return reps, yte, {}
