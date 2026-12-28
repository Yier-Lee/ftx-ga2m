from ftxga2m.accounting import AccountingPanel
from ftxga2m.evaluation import TemporalProtocol
from ftxga2m.experiments import run
from ftxga2m.experiments.results import load, summary_table


def test_end_to_end(panel_frame, tmp_path):
    panel = AccountingPanel(frame=panel_frame, cache_dir=str(tmp_path / "cache"),
                            residual_protocol=TemporalProtocol(gap=2, start=1996))
    cfg = {
        "output_dir": str(tmp_path / "scores"),
        "tasks": {"detect": {"label": "misstate", "years": [2002, 2003], "protocol": {"gap": 2, "start": 1996}}},
        "models": {
            "ftx_ga2m": {"type": "ftx_ga2m", "n_pairs": 3, "seeds": [0], "explain": True,
                         "params": {"n_estimators": 60}},
            "xgb_28": {"type": "xgboost", "features": "raw28", "seeds": [0], "params": {"n_estimators": 60}},
            "lr_dechow": {"type": "logistic", "features": "dechow"},
        },
    }
    run(cfg, panel=panel, log=lambda *_: None)
    t = summary_table(tmp_path / "scores")
    assert set(t.index.get_level_values("model")) == {"ftx_ga2m", "xgb_28", "lr_dechow"}
    res = load(tmp_path / "scores" / "detect__ftx_ga2m.pkl")
    extra = res[2003][2]
    assert len(extra["pairs"]) == 3 and "by_domain" in extra["decomposition"]
