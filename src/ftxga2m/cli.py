"""Command-line interface: ftxga2m {download,run,summarize,bootstrap,explain,figures}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def _download(a):
    from .accounting.data import download
    print(f"files written to {download(a.dest, overwrite=a.overwrite)}")


def _run(a):
    from .experiments.runner import load_config, run
    cfg = load_config(a.config)
    if a.output_dir:
        cfg["output_dir"] = a.output_dir
    run(cfg, tasks=a.tasks, models=a.models, overwrite=a.overwrite)


def _summarize(a):
    from .experiments.results import summary_table
    t = summary_table(a.results)
    if a.task:
        t = t.loc[[a.task]]
    cols = ["auc_mean", "auc_sd", "auc_pooled", "ap_pooled", "ndcg@0.01", "ndcg@0.05", "sens@0.01", "sens@0.05"]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(t[cols].round(4).to_string())
    if a.out:
        t.to_csv(a.out)


def _bootstrap(a):
    from .evaluation.bootstrap import paired_bootstrap
    from .experiments.results import index, load
    idx = index(a.results)
    idx = idx[idx.task == a.task]
    ref = load(idx[idx.model == a.reference].path.iloc[0])
    ref = {y: v[:2] for y, v in ref.items()}
    out = {}
    for _, r in idx[idx.model != a.reference].iterrows():
        other = {y: v[:2] for y, v in load(r.path).items()}
        out[r.model] = paired_bootstrap(ref, other, n_boot=a.n_boot, share=a.share)
        print(f"{a.reference} - {r.model:<20} dAUC {out[r.model]['dauc']:+.4f} "
              f"[{out[r.model]['dauc_lo']:+.4f}, {out[r.model]['dauc_hi']:+.4f}]  p={out[r.model]['p_auc']:.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


def _explain(a):
    from .experiments.analysis import component_table, importance_stability, pair_table
    from .experiments.results import load
    res = load(Path(a.results) / f"{a.task}__{a.model}.pkl")
    with pd.option_context("display.width", 200):
        print(pair_table(res, min_years=a.min_years).round(3).to_string())
        print()
        print(component_table(res).round(3).to_string())
        print()
        print("importance rank stability:", importance_stability(res).round(3).to_dict())


def _figures(a):
    from .experiments.analysis import component_table, pair_table
    from .experiments.results import load
    from .plotting import figures
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {m: load(Path(a.results) / f"{a.task}__{m}.pkl") for m in a.models}
    figures.yearly_auc_and_capture(runs, str(out / f"{a.task}_auc_capture.png"))
    first = runs[a.models[0]]
    if "decomposition" in next(iter(first.values()))[2]:
        top = pair_table(first, min_years=1).head(4)
        figures.pair_maps(first, list(zip(top.feature_a, top.feature_b)), str(out / f"{a.task}_pair_maps.png"))
        figures.component_auc(component_table(first), str(out / f"{a.task}_components.png"))
    print(f"figures written to {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ftxga2m", description="Financial-tax cross-domain GA2M experiments")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download", help="download the AAER benchmark data")
    s.add_argument("--dest", default="data/raw")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=_download)

    s = sub.add_parser("run", help="run the experiments of a configuration file")
    s.add_argument("config")
    s.add_argument("--tasks", nargs="*")
    s.add_argument("--models", nargs="*")
    s.add_argument("--output-dir")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=_run)

    s = sub.add_parser("summarize", help="tabulate stored results")
    s.add_argument("results")
    s.add_argument("--task")
    s.add_argument("--out")
    s.set_defaults(func=_summarize)

    s = sub.add_parser("bootstrap", help="paired bootstrap against a reference model")
    s.add_argument("results")
    s.add_argument("--task", required=True)
    s.add_argument("--reference", default="ftx_ga2m")
    s.add_argument("--n-boot", type=int, default=500)
    s.add_argument("--share", type=float, default=0.05)
    s.add_argument("--out")
    s.set_defaults(func=_bootstrap)

    s = sub.add_parser("explain", help="pair warning value and risk components of a stored FTX-GA2M run")
    s.add_argument("results")
    s.add_argument("--task", default="onset")
    s.add_argument("--model", default="ftx_ga2m")
    s.add_argument("--min-years", type=int, default=3)
    s.set_defaults(func=_explain)

    s = sub.add_parser("figures", help="plot stored results")
    s.add_argument("results")
    s.add_argument("--task", default="onset")
    s.add_argument("--models", nargs="+", default=["ftx_ga2m"])
    s.add_argument("--out", default="figures")
    s.set_defaults(func=_figures)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
