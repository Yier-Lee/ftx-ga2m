import numpy as np
import pandas as pd

from ftxga2m.accounting import AccountingPanel, build_labels, build_views
from ftxga2m.baselines.agx import CONCEPTS, agx_features


def test_views_shapes_and_etr(panel_frame):
    F, T, raw = build_views(panel_frame)
    assert F.shape[1] == 28 and T.shape[1] == 13 and raw.shape[1] == 28
    pti = panel_frame.ib + panel_frame.txt
    assert T.etr[pti <= 0].isna().all()
    assert ((T.etr.dropna() >= 0) & (T.etr.dropna() <= 1)).all()


def test_onset_labels():
    d = pd.DataFrame({"gvkey": [1, 1, 1, 1, 2, 2], "fyear": [2000, 2001, 2002, 2004, 2000, 2001],
                      "p_aaer": [np.nan, 5, 5, np.nan, np.nan, np.nan], "misstate": [0, 1, 1, 0, 0, 0],
                      "understate": [0, 0, 0, 0, 0, 0]})
    m = build_labels(d)
    assert m.onset_next[0] == 1 and np.isnan(m.onset_next[1]) and np.isnan(m.onset_next[2])
    assert np.isnan(m.onset_next[3])          # no next year
    assert m.onset_next[4] == 0 and np.isnan(m.onset_next[5])
    assert m.onset_2y[0] == 1


def test_panel_design_and_residuals(panel_frame, tmp_path):
    from ftxga2m.evaluation import TemporalProtocol
    p = AccountingPanel(frame=panel_frame, cache_dir=str(tmp_path), residual_protocol=TemporalProtocol(gap=2, start=1996))
    X, dom = p.design(2003)
    assert X.shape[1] == 26 + 28 + 2 + 13 + 6
    assert set(dom.values()) == {"financial", "tax"}
    assert dom["r_roa"] == "tax" and dom["raw_txt"] == "tax" and dom["acc"] == "financial"
    R = p.residuals(2003)
    sel = (p.meta.fyear <= 2001) | (p.meta.fyear == 2003)
    assert R.loc[~sel.values].isna().all().all()
    assert R.loc[sel.values, "r_tax"].notna().mean() > 0.5
    assert list(tmp_path.glob("resid_peer_*2003.pkl"))      # cached on disk


def test_agx_features_cover_concepts(panel_frame):
    X = agx_features(panel_frame)
    assert X.shape[1] == 78
    assert sorted(sum(CONCEPTS.values(), [])) == sorted(X.columns)
