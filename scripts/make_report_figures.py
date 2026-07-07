"""Figures for the CS F376 mid-semester report -> paper/midsem_cs376/figures/.

Everything is drawn from real cached data / result JSONs. Palette matches the
manuscript figures: gray = original reference, blue = retrain gold standard,
red = ours; identity is always direct-labeled, never color-alone.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "paper/midsem_cs376/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False})

C_ORIG, C_RETRAIN, C_OURS, C_MUTED = "#888888", "#2b8cbe", "#e34a33", "#bbbbbb"


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


# ------------------------------------------------- datasets overview (2x2)
def fig_datasets_overview():
    from fedtsu.data.loaders import load_ett, load_finance, load_lstnet

    panels = []
    fin, _ = load_finance(["^GSPC", "^IXIC", "EURUSD=X"], "2015-01-01", "2023-12-31")
    panels.append(("Finance: S&P 500 close (daily, 2015-2023)", fin, "^GSPC", "#2b8cbe"))
    tr, _ = load_lstnet("traffic")
    panels.append(("Traffic: sensor occupancy (hourly, 2 weeks shown)", tr.iloc[:24 * 14], "OT", "#e34a33"))
    el, _ = load_lstnet("electricity")
    panels.append(("Electricity: meter load in kWh (hourly, 4 weeks shown)", el.iloc[:24 * 28], "OT", "#7b3294"))
    so, _ = load_lstnet("solar")
    panels.append(("Solar: PV plant output in MW (10-minute, 1 week shown)", so.iloc[:144 * 7], "OT", "#008837"))

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6))
    for ax, (title, df, col, color) in zip(axes.ravel(), panels):
        ax.plot(pd.to_datetime(df["date"]), df[col], lw=0.9, color=color)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=20)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("Benchmark series used in this project", y=1.0)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_datasets_overview.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_datasets_overview.png")


# ------------------------------------------------- by-segment partition map
def fig_partition():
    from fedtsu.data.loaders import load_lstnet

    el, _ = load_lstnet("electricity")
    n = int(len(el) * 0.7)                     # train slice
    series = el["OT"].to_numpy()[:n]
    dates = pd.to_datetime(el["date"]).to_numpy()[:n]
    bounds = np.linspace(0, n, 6, dtype=int)

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(dates, series, lw=0.5, color="#555555")
    shades = ["#e34a33", "#c6dbef", "#9ecae1", "#6baed6", "#3182bd"]
    for c in range(5):
        s, e = bounds[c], bounds[c + 1]
        ax.axvspan(dates[s], dates[e - 1], color=shades[c],
                   alpha=0.35 if c == 0 else 0.25,
                   hatch="//" if c == 0 else None)
        label = "client 0\n(revoked)" if c == 0 else f"client {c}"
        ax.text(dates[(s + e) // 2], ax.get_ylim()[1] * 0.94, label,
                ha="center", va="top", fontsize=8,
                fontweight="bold" if c == 0 else "normal",
                color="#a33325" if c == 0 else "#1a4a6b")
    ax.set_ylabel("load (kWh)")
    ax.set_title("By-segment federation: each client owns a contiguous slice of the timeline")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_partition.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_partition.png")


# --------------------------------------------------- architecture pipeline
def fig_arch():
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=8.5, bold=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                                   lw=1.4, zorder=2, joinstyle="round"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", zorder=3)

    def arrow(x1, y1, x2, y2, text=None, style="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.3, color="#444",
                                    linestyle=style))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.012, text, fontsize=7.5,
                    ha="center", color="#444")

    blue, lb = "#dbe9f6", "#2b8cbe"
    red, lr = "#fbe3dd", "#e34a33"
    gray, lg = "#efefef", "#888888"

    # stage 1: federated training
    box(0.01, 0.62, 0.20, 0.30, "Federated training\n(FedAvg)\n5 clients, by-segment\nPatchTST / iTransformer", blue, lb, bold=True)
    box(0.01, 0.20, 0.20, 0.26, "Update-history store\nper-round, per-client\nparameter deltas", gray, lg)
    arrow(0.11, 0.62, 0.11, 0.47)

    # revocation event
    box(0.26, 0.70, 0.14, 0.16, "Client 0 revokes\nits stream", red, lr, bold=True)
    arrow(0.21, 0.77, 0.26, 0.78)

    # stage 2: unlearning pipeline (four steps)
    steps = [
        ("1. Attribute\nattention + Fisher\nover history", 0.44),
        ("2. Misalign\nrestricted repr.\nto retain mean", 0.58),
        ("3. Dampen\nSSD on selected\nparameters", 0.72),
        ("4. Recover\nFedAvg on retain\nclients only", 0.86),
    ]
    for text, x in steps:
        box(x, 0.56, 0.12, 0.24, text, red, lr)
    for _, x in steps[:-1]:
        arrow(x + 0.12, 0.68, x + 0.14, 0.68)
    arrow(0.40, 0.76, 0.44, 0.72)
    arrow(0.16, 0.46, 0.47, 0.58, style="--")     # history feeds attribution

    # stage 3: verification
    box(0.44, 0.08, 0.24, 0.26, "Verification\nwindow-level MIA (AUC)\nresidual influence\nutility: MSE / MAE / DA", blue, lb, bold=True)
    box(0.74, 0.08, 0.24, 0.26, "Reference points\nretrain gold standard\noriginal (no unlearning)\n4 published baselines", gray, lg)
    arrow(0.92, 0.56, 0.62, 0.34)
    arrow(0.74, 0.21, 0.68, 0.21)

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("fedtsu pipeline: train, revoke, unlearn, verify", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_arch.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_arch.png")


# ------------------------------------- cross-dataset scale result (3 seeds)
def fig_scale_mia():
    datasets = ["finance", "traffic", "electricity", "solar"]
    aggs = {ds: _load(f"results/main_{ds}_patchtst_seeds/seed_aggregate.json")
            for ds in datasets}
    aggs = {ds: a for ds, a in aggs.items() if a}
    if len(aggs) < 2:
        print("skip fig_scale_mia (need >=2 aggregates)")
        return
    methods = [("original", C_ORIG), ("ours", C_OURS), ("retrain", C_RETRAIN)]
    x = np.arange(len(aggs)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (m, color) in enumerate(methods):
        mu = [aggs[ds]["mean"][m]["mia_auc"] for ds in aggs]
        sd = [aggs[ds]["std"][m]["mia_auc"] for ds in aggs]
        bars = ax.bar(x + (i - 1) * w, mu, w, yerr=sd, capsize=3, label=m,
                      color=color, edgecolor="white", linewidth=1)
        for b, v in zip(bars, mu):
            ax.text(b.get_x() + b.get_width() / 2, 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7, color="white",
                    fontweight="bold")
    ax.axhline(0.5, ls="--", c="k", lw=1)
    ax.text(len(aggs) - 0.55, 0.505, "no membership signal", fontsize=7.5, va="bottom")
    sizes = {"finance": "2.3k steps", "traffic": "17.5k steps",
             "electricity": "26.3k steps", "solar": "52.6k steps"}
    ax.set_xticks(x)
    ax.set_xticklabels([f"{ds}\n({sizes.get(ds, '')})" for ds in aggs])
    ax.set_ylabel("window-MIA AUC\n(mean over 3 seeds, error = std)")
    ax.set_title("Forgetting across dataset scales (PatchTST, 5 clients, by-segment)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_scale_mia.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_scale_mia.png")


# ------------------------------------- efficiency: wall-clock + comm rounds
def fig_efficiency():
    rows = []
    for ds in ["traffic", "electricity"]:
        r = _load(f"results/main_s42_{ds}_patchtst_compare/{ds}_patchtst_results.json")
        if r:
            rows.append((ds, r))
    if not rows:
        print("skip fig_efficiency")
        return
    fig, axes = plt.subplots(1, len(rows), figsize=(5.2 * len(rows), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (ds, r) in zip(axes, rows):
        methods = [m for m in ["retrain", "federaser", "ours"] if m in r]
        times = [r[m]["time_s"] / 60 for m in methods]
        colors = [C_RETRAIN if m == "retrain" else C_MUTED if m == "federaser"
                  else C_OURS for m in methods]
        bars = ax.bar(methods, times, color=colors, width=0.55,
                      edgecolor="white", linewidth=1)
        for b, t, m in zip(bars, times, methods):
            ax.text(b.get_x() + b.get_width() / 2, t + 0.08, f"{t:.1f} min\n({r[m]['comm_rounds']} rounds)",
                    ha="center", va="bottom", fontsize=7.5)
        ax.set_ylim(0, max(times) * 1.35)
        ax.set_ylabel("unlearning wall-clock (minutes)")
        ax.set_title(f"{ds} (seed 42)", fontsize=9.5)
    fig.suptitle("Cost to honor one revocation: full retraining vs replay vs ours", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_efficiency.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_efficiency.png")


if __name__ == "__main__":
    fig_datasets_overview()
    fig_partition()
    fig_arch()
    fig_scale_mia()
    fig_efficiency()
    print("report figures ->", OUT)
