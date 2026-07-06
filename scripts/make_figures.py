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
    ax[0].set_ylabel("window-MIA AUC"); ax[0].set_title("(a) Forget quality (lower is better)")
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
def fig_ablation():
    ab = _load("results/ablations/ablations.json")
    if not ab:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    if "Patch overlap" in ab:
        po = ab["Patch overlap"]
        strides = sorted(int(k.split("=")[1]) for k in po)
        y = [po[f"stride={s}"]["forget_gap_closed"] for s in strides]
        ax[0].plot(strides, y, "o-", color="#e34a33")
        ax[0].set_xlabel("patch stride (larger = less overlap)")
        ax[0].set_ylabel("forget-MSE gap closed")
        ax[0].set_title("(a) Patch overlap")
    if "Dependency length" in ab:
        dl = ab["Dependency length"]
        seqs = sorted(int(k.split("=")[1]) for k in dl)
        y = [dl[f"seq_len={s}"]["forget_gap_closed"] for s in seqs]
        ax[1].plot(seqs, y, "s-", color="#2b8cbe")
        ax[1].set_xlabel("look-back length seq_len")
        ax[1].set_ylabel("forget-MSE gap closed")
        ax[1].set_title("(b) Dependency length")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_ablation.png"); plt.close(fig)
    print("wrote fig_ablation.png")


# ------------------------------------------- Fig 5: scale across datasets
def fig_datasets():
    """Seed-averaged MIA AUC per dataset: does forgetting hold at scale?"""
    datasets = ["finance", "traffic", "electricity", "solar"]
    aggs = {ds: _load(f"results/main_{ds}_patchtst_seeds/seed_aggregate.json")
            for ds in datasets}
    aggs = {ds: a for ds, a in aggs.items() if a}
    if len(aggs) < 2:
        return
    methods = [("original", "#888"), ("ours", "#e34a33"), ("retrain", "#2b8cbe")]
    x = np.arange(len(aggs)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (m, color) in enumerate(methods):
        mu = [aggs[ds]["mean"][m]["mia_auc"] for ds in aggs]
        sd = [aggs[ds]["std"][m]["mia_auc"] for ds in aggs]
        ax.bar(x + (i - 1) * w, mu, w, yerr=sd, capsize=3, label=m, color=color)
    ax.axhline(0.5, ls="--", c="k", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(list(aggs))
    ax.set_ylabel("window-MIA AUC (mean ± std, 3 seeds)")
    ax.set_title("Forgetting across dataset scales (PatchTST, 5 clients, by-segment)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_datasets.png"); plt.close(fig)
    print("wrote fig_datasets.png")


# --------------------------------------------------------- Fig 4: Chronos
def fig_chronos():
    ch = _load("results/chronos2_deletion/chronos_results.json")
    if not ch:
        return
    r = ch["results"]
    stages = [s for s in ["zeroshot", "finetuned", "unlearned"] if s in r]
    mia = [r[s]["mia_auc"] for s in stages]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].bar(stages, mia, color=["#888", "#e34a33", "#2b8cbe"])
    ax[0].axhline(0.5, ls="--", c="k", lw=1, label="no membership signal")
    ax[0].set_ylabel("membership AUC"); ax[0].set_title("(a) Chronos-2 membership")
    ax[0].legend(fontsize=8)
    x = np.arange(len(stages)); w = 0.25
    for i, key in enumerate(["forget_mse", "retain_mse", "test_mse"]):
        ax[1].bar(x + (i - 1) * w, [r[s][key] for s in stages], w, label=key.split("_")[0])
    ax[1].set_xticks(x); ax[1].set_xticklabels(stages)
    ax[1].set_ylabel("MSE"); ax[1].set_title("(b) Chronos-2 forecast error")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_chronos.png"); plt.close(fig)
    print("wrote fig_chronos.png")


if __name__ == "__main__":
    fig_comparison(); fig_recurrent(); fig_ablation(); fig_chronos(); fig_datasets()
    print("figures ->", OUT)
