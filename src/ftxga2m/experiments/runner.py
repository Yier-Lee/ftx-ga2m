"""Configuration-driven rolling evaluation."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Optional

import yaml

from ..accounting.panel import AccountingPanel
from ..evaluation.metrics import summarize
from ..evaluation.protocol import TemporalProtocol
from . import results as R
from .models import build_model


def load_config(path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = Path(path).resolve().parent
    for inc in cfg.pop("include", []) or []:
        parent = load_config(base / inc)
        for k, v in parent.items():
            if isinstance(v, dict):
                cfg[k] = {**v, **cfg.get(k, {})}
            else:
                cfg.setdefault(k, v)
    return cfg


def years_of(spec) -> list:
    if isinstance(spec, dict):
        return list(range(spec["from"], spec["to"] + 1))
    return [int(y) for y in spec]


def run(cfg: dict, tasks: Optional[Iterable[str]] = None, models: Optional[Iterable[str]] = None,
        overwrite: bool = False, panel: Optional[AccountingPanel] = None, log=print) -> None:
    panel = panel or AccountingPanel(cfg.get("data_dir", "data/raw"), cfg.get("cache_dir", "cache"),
                                     TemporalProtocol(**cfg.get("residual_protocol", {})))
    out_dir = Path(cfg.get("output_dir", "results/scores"))
    for task, tspec in cfg["tasks"].items():
        if tasks and task not in tasks:
            continue
        for name, mspec in cfg["models"].items():
            if models and name not in models:
                continue
            if mspec.get("tasks") and task not in mspec["tasks"]:
                continue
            path = out_dir / f"{task}__{name}.pkl"
            if path.exists() and not overwrite:
                log(f"[skip] {path}")
                continue
            proto = TemporalProtocol(**{**tspec.get("protocol", {}), **mspec.get("protocol", {})})
            spec = {k: v for k, v in mspec.items() if k != "tasks"}
            model = build_model(spec)
            t0 = time.time()
            res = {}
            for year in years_of(tspec["years"]):
                res[year] = model.run(panel, year, tspec["label"], proto)
            R.save(res, path)
            s = summarize({y: (sum(v[0]) / len(v[0]), v[1]) for y, v in res.items()})
            log(f"{task:<12} {name:<20} AUC {s['auc_mean']:.4f}  AP {s['ap_pooled']:.4f}  "
                f"NDCG@1% {s['ndcg@0.01']:.4f}  Sens@5% {s['sens@0.05']:.4f}  ({time.time() - t0:.0f}s)")
