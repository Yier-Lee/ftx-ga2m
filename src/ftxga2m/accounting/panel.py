"""Firm-year panel with financial and tax views, labels and cached cross-view residuals."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core.residuals import CrossViewResidualizer, ResidualTarget, quantile_bins
from ..evaluation.protocol import TemporalProtocol
from .data import RAW_FIN, RAW_TAX, load
from .indicators import FIN_RESIDUAL_EXCLUDE, PURE_TAX, build_views
from .labels import build_labels

BLOCKS = ("raw_fin", "fin", "raw_tax", "tax", "resid")
FIN_DOMAIN, TAX_DOMAIN = "financial", "tax"


def residual_targets(F: pd.DataFrame) -> Sequence[ResidualTarget]:
    """Financial -> tax targets (tax charge, ETR, taxes payable, tax growth) and tax -> financial target (ROA)."""
    fin_inputs = [c for c in F.columns if c not in FIN_RESIDUAL_EXCLUDE]
    tax_inputs = PURE_TAX + ["size", "lev"]
    return [ResidualTarget("r_tax", "tax_a", fin_inputs), ResidualTarget("r_etr", "etr", fin_inputs),
            ResidualTarget("r_txp", "txp_a", fin_inputs), ResidualTarget("r_dtax", "d_tax_a", fin_inputs),
            ResidualTarget("r_roa", "roa", tax_inputs)]


class AccountingPanel:
    """Holds the panel, builds the design matrix of every test year and caches residuals on disk.

    Residual models are fitted on the residual window (``residual_protocol``), which by default coincides with the
    standard two-year-gap training window; they use no labels.
    """

    def __init__(self, data_dir="data/raw", cache_dir: Optional[str] = "cache",
                 residual_protocol: Optional[TemporalProtocol] = None, frame: Optional[pd.DataFrame] = None):
        d = load(data_dir) if frame is None else frame.sort_values(["gvkey", "fyear"]).reset_index(drop=True)
        self.frame = d
        self.meta = build_labels(d)
        self.F, self.T, self.raw = build_views(d)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.residual_protocol = residual_protocol or TemporalProtocol(gap=2)
        self._resid: Dict[Tuple[str, int], pd.DataFrame] = {}

    # ------------------------------------------------------------------ residuals
    def residuals(self, test_year: int, standardize: str = "peer") -> pd.DataFrame:
        key = (standardize, test_year)
        if key in self._resid:
            return self._resid[key]
        path = None
        if self.cache_dir is not None:
            p = self.residual_protocol
            path = self.cache_dir / f"resid_{standardize}_gap{p.gap}_start{p.start}_{test_year}.pkl"
            if path.exists():
                self._resid[key] = pickle.load(open(path, "rb")).reindex(self.F.index)
                return self._resid[key]
        train, test, _, _ = self.residual_protocol.split(self.meta, test_year, "misstate")
        sel = train | test
        peer = pd.DataFrame({"year": self.meta.fyear.values, "size_bin": np.nan}, index=self.F.index)
        peer.loc[sel, "size_bin"] = quantile_bins(self.F["size"].values[sel], self.meta.fyear.values[sel], 3)
        res = CrossViewResidualizer(residual_targets(self.F), n_folds=4, standardize=standardize)
        R = res.fit_transform(pd.concat([self.F, self.T], axis=1), train, test, self.meta.gvkey.values,
                              peer_groups=peer)
        R = R.loc[sel]
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            pickle.dump(R, open(path, "wb"))
        self._resid[key] = R.reindex(self.F.index)
        return self._resid[key]

    # ------------------------------------------------------------------ design matrix
    def design(self, test_year: int, blocks: Sequence[str] = BLOCKS, residuals: str = "peer"
               ) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """Feature matrix in block order and the domain of every column (financial or tax)."""
        parts, dom = [], {}
        for b in blocks:
            if b == "raw_fin":
                X, d = self.raw[RAW_FIN].add_prefix("raw_"), FIN_DOMAIN
            elif b == "fin":
                X, d = self.F, FIN_DOMAIN
            elif b == "raw_tax":
                X, d = self.raw[RAW_TAX].add_prefix("raw_"), TAX_DOMAIN
            elif b == "tax":
                X, d = self.T, TAX_DOMAIN
            elif b == "resid":
                X, d = self.residuals(test_year, residuals), TAX_DOMAIN
            else:
                raise ValueError(f"unknown block {b!r}; choose from {BLOCKS}")
            parts.append(X)
            dom.update({c: d for c in X.columns})
        return pd.concat(parts, axis=1), dom
