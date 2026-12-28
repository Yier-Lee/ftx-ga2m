"""FTX-GA2M on the accounting panel and the registry of model types available to configuration files."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..accounting.panel import BLOCKS
from ..baselines import (
    AGXModel,
    ESGEModel,
    IsolationForestModel,
    LogisticModel,
    RandomForestModel,
    RUSBoostModel,
    TRACEModel,
    XGBoostModel,
)
from ..core.model import CrossDomainGA2M
from ..core.screening import InteractionScreener


class FTXGA2MModel:
    """Financial-tax cross-domain GA2M on the design blocks of an ``AccountingPanel``."""

    def __init__(self, blocks: Sequence[str] = BLOCKS, n_pairs: int = 10, pair_mode: str = "cross",
                 seeds: Sequence[int] = (0, 1), scale_pos_weight: float = 10.0, params: Optional[dict] = None,
                 residuals: str = "peer", explain: bool = False):
        self.blocks = tuple(blocks)
        self.n_pairs, self.pair_mode, self.seeds = n_pairs, pair_mode, tuple(seeds)
        self.spw, self.params, self.residuals, self.explain = scale_pos_weight, params, residuals, explain

    def build(self) -> CrossDomainGA2M:
        screener = InteractionScreener(n_pairs=self.n_pairs, mode=self.pair_mode, scale_pos_weight=self.spw)
        return CrossDomainGA2M(n_pairs=self.n_pairs, pair_mode=self.pair_mode, seeds=self.seeds,
                               scale_pos_weight=self.spw, params=self.params, screener=screener)

    def run(self, panel, test_year, label, protocol):
        X, domains = panel.design(test_year, self.blocks, self.residuals)
        tr, te, ytr, yte = protocol.split(panel.meta, test_year, label)
        model = self.build().fit(X[tr], ytr, domains)
        extra = {"pairs": model.pairs_}
        if self.explain:
            Xte = X[te]
            dec = model.explain(Xte)
            extra["decomposition"] = {
                "by_domain": dec.by_domain().astype(np.float32),
                "importance": dec.main.abs().mean(),
                "pairs": {p: {"x_a": Xte[p[0]].values.astype(np.float32), "x_b": Xte[p[1]].values.astype(np.float32),
                              "main_a": dec.main[p[0]].values.astype(np.float32),
                              "main_b": dec.main[p[1]].values.astype(np.float32),
                              "interaction": v.astype(np.float32)} for p, v in dec.pairs.items()}}
        return model.predict_proba_members(X[te]), yte, extra


REGISTRY = {
    "ftx_ga2m": FTXGA2MModel,
    "xgboost": XGBoostModel,
    "logistic": LogisticModel,
    "rusboost": RUSBoostModel,
    "random_forest": RandomForestModel,
    "isolation_forest": IsolationForestModel,
    "trace": TRACEModel,
    "agx": AGXModel,
    "esge": ESGEModel,
}


def build_model(spec: dict):
    spec = dict(spec)
    kind = spec.pop("type")
    spec.pop("protocol", None)
    if kind not in REGISTRY:
        raise KeyError(f"unknown model type {kind!r}; available: {sorted(REGISTRY)}")
    for k in ("seeds", "replicates", "blocks"):
        if k in spec and isinstance(spec[k], list):
            spec[k] = tuple(spec[k])
    if "features" in spec and isinstance(spec["features"], list):
        spec["features"] = tuple(spec["features"])
    return REGISTRY[kind](**spec)
