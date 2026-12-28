"""Storage and aggregation of rolling-evaluation scores."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from ..evaluation.metrics import summarize


def save(results: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(results, f)


def load(path, members: Optional[Sequence[int]] = None) -> Dict[int, tuple]:
    """``{year: (mean score over members, labels, extra)}``."""
    with open(path, "rb") as f:
        raw = pickle.load(f)
    out = {}
    for year, (scores, y, extra) in raw.items():
        if members is not None:
            scores = [scores[i] for i in members]
        out[int(year)] = (np.mean(scores, axis=0), np.asarray(y).astype(int), extra)
    return out


def index(results_dir) -> pd.DataFrame:
    """Table of available result files named ``<task>__<model>.pkl``."""
    rows = []
    for p in sorted(Path(results_dir).glob("*__*.pkl")):
        task, model = p.stem.split("__", 1)
        rows.append(dict(task=task, model=model, path=str(p)))
    return pd.DataFrame(rows, columns=["task", "model", "path"])


def summary_table(results_dir, shares=(0.01, 0.05)) -> pd.DataFrame:
    rows = []
    for _, r in index(results_dir).iterrows():
        s = summarize({y: v[:2] for y, v in load(r.path).items()}, shares)
        s.update(task=r.task, model=r.model)
        rows.append(s)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index(["task", "model"]).sort_index()
