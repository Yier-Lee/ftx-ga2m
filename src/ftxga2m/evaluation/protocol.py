"""Rolling out-of-time evaluation protocol with a label-availability gap."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class TemporalProtocol:
    """Expanding (or rolling) training window ending ``gap`` years before the test year.

    For a test year t the model is trained on years ``start .. t - gap`` (or the last ``window`` of these years).
    With ``serial_recoding`` and a contemporaneous label, training positives that belong to a case also present in
    the test year are set to 0, as in Bao et al. (2020).
    """

    gap: int = 2
    start: int = 1991
    window: Optional[int] = None
    year_col: str = "fyear"
    case_col: str = "p_aaer"
    contemporaneous_label: str = "misstate"

    def train_start(self, test_year: int) -> int:
        if self.window is None:
            return self.start
        return max(self.start, test_year - self.gap - self.window + 1)

    def split(self, meta: pd.DataFrame, test_year: int, label: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Boolean train/test masks over ``meta`` and the corresponding integer labels."""
        fy = meta[self.year_col]
        train = ((fy >= self.train_start(test_year)) & (fy <= test_year - self.gap)).values
        test = (fy == test_year).values
        lab = meta[label].values.astype(float)
        if label == self.contemporaneous_label:
            y_tr = lab[train].copy()
            cases = set(meta.loc[test & (lab == 1), self.case_col].dropna().unique())
            y_tr[meta.loc[train, self.case_col].isin(cases).values] = 0
            return train, test, y_tr.astype(int), lab[test].astype(int)
        ok = np.isfinite(lab)
        train, test = train & ok, test & ok
        return train, test, lab[train].astype(int), lab[test].astype(int)
