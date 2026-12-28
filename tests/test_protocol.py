import numpy as np
import pandas as pd

from ftxga2m.evaluation import TemporalProtocol


def meta():
    return pd.DataFrame({"fyear": [2000, 2001, 2002, 2003, 2004, 2004, 2001],
                         "misstate": [0, 1, 1, 0, 1, 0, 0],
                         "p_aaer": [np.nan, 7, 9, np.nan, 7, np.nan, np.nan],
                         "onset_next": [1, np.nan, 0, 0, np.nan, 0, 1]})


def test_gap_and_window():
    tr, te, _, _ = TemporalProtocol(gap=2, start=2000).split(meta(), 2004, "misstate")
    assert tr.tolist() == [True, True, True, False, False, False, True]
    assert te.tolist() == [False, False, False, False, True, True, False]
    tr, _, _, _ = TemporalProtocol(gap=2, start=2000, window=2).split(meta(), 2004, "misstate")
    assert tr.tolist() == [False, True, True, False, False, False, True]


def test_serial_recoding_removes_cases_seen_in_test_year():
    _, _, ytr, yte = TemporalProtocol(gap=2, start=2000).split(meta(), 2004, "misstate")
    assert ytr.tolist() == [0, 0, 1, 0]      # case 7 recoded, case 9 kept
    assert yte.tolist() == [1, 0]


def test_forward_label_drops_missing():
    tr, te, ytr, yte = TemporalProtocol(gap=1, start=2000).split(meta(), 2003, "onset_next")
    assert tr.tolist() == [True, False, True, False, False, False, True]
    assert ytr.tolist() == [1, 0, 1] and yte.tolist() == [0]
