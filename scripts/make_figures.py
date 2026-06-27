"""Generate report figures from the saved result JSONs into paper/figures/."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


# ---------------------------------------------------- Fig 1: main comparison
def fig_comparison():
    res = _load("results/main_finance_patchtst_compare/finance_patchtst_results.json") \
        or _load("results/default_finance_patchtst_compare/finance_patchtst_results.json")
    if not res:
        return
    order = [m for m in ["original", "retrain", "ours", "federaser", "ts_unlearn",
                         "influence_xt", "grad_ascent"] if m in res]
    labels = [m.replace("_", "\n") for m in order]
    mia = [res[m]["mia_auc"] for m in order]
    test = [res[m]["test_mse"] for m in order]

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = ["#888" if m == "original" else "#2b8cbe" if m == "retrain"
              else "#e34a33" if m == "ours" else "#bbb" for m in order]
    ax[0].bar(labels, mia, color=colors)
    ax[0].axhline(0.5, ls="--", c="k", lw=1, label="ideal (0.5)")
    ax[0].set_ylabel("window-MIA AUC"); ax[0].set_title("(a) Forget quality — lower is better")
    ax[0].legend(fontsize=8)
    ax[1].bar(labels, np.clip(test, 0, 1.2), color=colors)
    ax[1].set_ylabel("test MSE (clipped at 1.2)")
    ax[1].set_title("(b) Retained-stream utility")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_comparison.png"); plt.close(fig)
    print("wrote fig_comparison.png")


# --------------------------------------------------- Fig 2: recurrent contrast
def fig_recurrent():
    ab = _load("results/ablations/ablations.json")
    if not ab or "Recurrent contrast" not in ab:
        return
    rc = ab["Recurrent contrast"]
    models = [m for m in ["patchtst", "itransformer", "lstm"] if m in rc]
    mia_gap = [rc[m]["mia_gap_closed"] for m in models]
    forget_gap = [rc[m]["forget_gap_closed"] for m in models]
    x = np.arange(len(models)); w = 0.38
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(x - w / 2, mia_gap, w, label="MIA gap closed", color="#2b8cbe")
    ax.bar(x + w / 2, forget_gap, w, label="forget-MSE gap closed", color="#e34a33")
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("fraction of original→retrain gap closed")
    ax.set_title("Recurrent contrast: attribution degrades under recurrence")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_recurrent.png"); plt.close(fig)
    print("wrote fig_recurrent.png")


# -------------------------------------------------------- Fig 3: ablations
