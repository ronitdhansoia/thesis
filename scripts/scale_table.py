"""Render the cross-dataset scale table (markdown) from seed_aggregate.json files.

Usage: python scripts/scale_table.py [finance traffic electricity solar]
"""
from __future__ import annotations

import json
import os
import sys

DATASETS = sys.argv[1:] or ["finance", "traffic", "electricity", "solar"]
METHODS = ["original", "retrain", "ours", "federaser"]


def _fmt(mean, std, prec=3):
    return f"{mean:.{prec}f}±{std:.{prec}f}"


def main():
    rows = []
    for ds in DATASETS:
        path = f"results/main_{ds}_patchtst_seeds/seed_aggregate.json"
        if not os.path.exists(path):
            print(f"[skip] {path} missing", file=sys.stderr)
            continue
        agg = json.load(open(path))
        mu, sd = agg["mean"], agg["std"]
        row = [ds]
        for m in METHODS:
            row.append(_fmt(mu[m]["mia_auc"], sd[m]["mia_auc"]))
        row.append(_fmt(mu["ours"]["test_mse"], sd["ours"]["test_mse"]))
        row.append(_fmt(mu["original"]["test_mse"], sd["original"]["test_mse"]))
        row.append(f"{mu['ours']['speedup']:.1f}×")
        rows.append(row)

    header = (["dataset"] + [f"{m} MIA" for m in METHODS]
              + ["ours test MSE", "original test MSE", "speedup vs retrain"])
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
