"""Aggregate per-method evaluation into a comparison table.

Columns: forget quality (MIA AUC -> 0.5 is best; residual influence -> 0 is best),
utility on retained streams (test MSE/MAE/DA), and efficiency (comm rounds,
speed-up vs retrain). The retrain row is the gold-standard reference.
"""
from __future__ import annotations

import json
import os


COLUMNS = ["mia_auc", "residual", "test_mse", "test_mae", "test_da",
           "forget_mse", "retain_mse", "comm_rounds", "speedup", "time_s"]


def format_table(results: dict) -> str:
    """results: {method: {metric: value}}. Returns a fixed-width text table."""
    order = [m for m in ["retrain", "ours", "grad_ascent", "influence_xt",
                         "ts_unlearn", "federaser"] if m in results]
    order += [m for m in results if m not in order]

    head = f"{'method':<14}" + "".join(f"{c:>12}" for c in COLUMNS)
    lines = [head, "-" * len(head)]
    for m in order:
        r = results[m]
        row = f"{m:<14}"
        for c in COLUMNS:
            v = r.get(c)
            if v is None:
                row += f"{'-':>12}"
            elif isinstance(v, float):
                row += f"{v:>12.4f}"
            else:
                row += f"{v:>12}"
        lines.append(row)
    return "\n".join(lines)


def save_report(results: dict, out_dir: str, tag: str = "compare") -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    table = format_table(results)
    txt_path = os.path.join(out_dir, f"{tag}_table.txt")
    json_path = os.path.join(out_dir, f"{tag}_results.json")
    with open(txt_path, "w") as f:
        f.write(table + "\n")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    return txt_path, json_path
