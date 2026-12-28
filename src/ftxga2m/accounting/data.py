"""Loader for the public AAER benchmark of Bao et al. (2020): U.S. 10-K fundamentals with SEC enforcement labels."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Union

import pandas as pd

SOURCE = "https://raw.githubusercontent.com/JarFraud/FraudDetection/master/"
FILES = ("data_FraudDetection_JAR2020.csv", "AAER_firm_year.csv")

RAW28 = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt", "dp", "ib", "invt", "ivao", "ivst",
         "lct", "lt", "ni", "ppegt", "pstk", "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f"]
RAW_TAX = ["txp", "txt"]
RAW_FIN = [c for c in RAW28 if c not in RAW_TAX]
DECHOW14 = ["dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs", "ch_cm", "ch_roa", "issue", "bm",
            "dpi", "reoa", "EBIT", "ch_fcf"]

PathLike = Union[str, os.PathLike]


def download(dest: PathLike = "data/raw", overwrite: bool = False) -> Path:
    """Download the two benchmark files into ``dest``."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        target = dest / f
        if target.exists() and not overwrite:
            continue
        with urllib.request.urlopen(SOURCE + f) as r, open(target, "wb") as out:
            out.write(r.read())
    return dest


def load(data_dir: PathLike = "data/raw") -> pd.DataFrame:
    """Firm-year panel sorted by firm and fiscal year, with an understatement flag per AAER case."""
    data_dir = Path(data_dir)
    d = pd.read_csv(data_dir / FILES[0])
    d = d.sort_values(["gvkey", "fyear"]).reset_index(drop=True)
    a = pd.read_csv(data_dir / FILES[1])
    und = a.groupby("P_AAER").UNDERSTATEMENT.max()
    d["understate"] = d.p_aaer.map(und).fillna(0).astype(int)
    return d
