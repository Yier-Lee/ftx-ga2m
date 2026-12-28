"""Figures for rolling evaluations and FTX-GA2M explanations."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from ..evaluation.metrics import auc, capture_curve  # noqa: E402

PALETTE = ["#c0392b", "#2c7fb8", "#8c6bb1", "#16a085", "#f39c12", "#7fbc41", "#7f7f7f", "#e377c2"]


def yearly_auc_and_capture(runs: Dict[str, dict], path: str, max_share: float = 0.20):
    """Annual AUC (left) and pooled capture curve (right) for several models. ``runs`` maps a label to results."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    shares = np.linspace(0.005, max_share, 40)
    for k, (name, res) in enumerate(runs.items()):
        years = sorted(res)
        lw = 2.2 if k == 0 else 1.2
        ax[0].plot(years, [auc(res[y][1], res[y][0]) for y in years], marker="osDPv^xh"[k % 8], ms=4, lw=lw,
                   color=PALETTE[k % len(PALETTE)], label=name)
        ax[1].plot(shares * 100, capture_curve({y: res[y][:2] for y in years}, shares), lw=lw,
                   color=PALETTE[k % len(PALETTE)], label=name)
    ax[0].axhline(0.5, color="grey", lw=0.6, ls=":")
    ax[0].set_xlabel("Test year")
    ax[0].set_ylabel("AUC")
    ax[0].set_title("(a) Annual AUC")
    ax[0].legend(fontsize=7.5, ncol=2, frameon=False)
    ax[1].plot(shares * 100, shares, color="grey", lw=0.6, ls=":", label="Random")
    ax[1].set_xlabel("Share of firms flagged per year (%)")
    ax[1].set_ylabel("Share of positives captured")
    ax[1].set_title("(b) Capture curve")
    ax[1].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def pair_maps(res: dict, pairs: Sequence[tuple], path: str, labels: Optional[dict] = None, n_bins: int = 8):
    """Mean combination indicator over within-year percentile bins of a pair; crosses mark positives."""
    labels = labels or {}
    n = len(pairs)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.2 * rows), squeeze=False)
    for ax, (a, b) in zip(axs.ravel(), pairs):
        X, Y, C, P = [], [], [], []
        for _, (_, y, extra) in res.items():
            v = extra["decomposition"]["pairs"].get((a, b))
            if v is None:
                continue
            ok = np.isfinite(v["x_a"]) & np.isfinite(v["x_b"])
            X.append(rankdata(v["x_a"][ok]) / ok.sum())
            Y.append(rankdata(v["x_b"][ok]) / ok.sum())
            C.append((v["main_a"] + v["main_b"] + v["interaction"])[ok])
            P.append(y[ok])
        if not X:
            ax.set_visible(False)
            continue
        X, Y, C, P = map(np.concatenate, (X, Y, C, P))
        bx = np.minimum((X * n_bins).astype(int), n_bins - 1)
        by = np.minimum((Y * n_bins).astype(int), n_bins - 1)
        G = np.full((n_bins, n_bins), np.nan)
        for i in range(n_bins):
            for j in range(n_bins):
                m = (bx == i) & (by == j)
                if m.sum() > 20:
                    G[j, i] = C[m].mean()
        lim = np.nanmax(np.abs(G))
        im = ax.imshow(G, origin="lower", cmap="RdBu_r", extent=[0, 1, 0, 1], aspect="auto", vmin=-lim, vmax=lim)
        ax.scatter(X[P == 1], Y[P == 1], marker="x", s=14, color="black", lw=0.8)
        ax.set_xlabel(f"{labels.get(a, a)} (percentile)")
        ax.set_ylabel(f"{labels.get(b, b)} (percentile)")
        ax.set_title(f"{labels.get(a, a)} x {labels.get(b, b)}", fontsize=8.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def component_auc(table, path: str):
    """Bar chart of the annual AUC of each risk component (output of ``analysis.component_table``)."""
    comps = [c for c in table.columns if c != "auc_total"]
    x = np.arange(len(table))
    w = 0.8 / len(comps)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, c in enumerate(comps):
        ax.bar(x + (k - (len(comps) - 1) / 2) * w, table[c], w, color=PALETTE[(k + 1) % len(PALETTE)],
               label=c.replace("auc_", ""))
    ax.plot(x, table["auc_total"], "k-o", ms=3.5, lw=1.2, label="total")
    ax.axhline(0.5, color="grey", ls=":", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(table.index, fontsize=8)
    ax.set_ylabel("AUC")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
