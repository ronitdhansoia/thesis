"""Phase-6 experiments: ablations, the recurrent contrast, and a small matrix.

Each cell calls ``run_compare.compare`` (so methods are scored identically) and we
summarize the key story: how much of the original->retrain forgetting gap a method
closes (MIA and forget-MSE), and at what utility cost.

Runs a deliberately reduced grid by default so it finishes on a laptop; scale via
flags. Saves text tables under results/ablations/.

    python -m fedtsu.experiments.ablations --rounds 12 --clients 5
"""
from __future__ import annotations

import argparse
import json
import os

from ..utils.config import Config
from ..utils.logging import get_logger
from .run_compare import compare

METHODS = ["retrain", "ours"]


def _gap_closed(orig, method, retrain):
    denom = orig - retrain
    return (orig - method) / denom if abs(denom) > 1e-9 else float("nan")


def summarize(results: dict) -> dict:
    o, u = results["original"], results["ours"]
    r = results.get("retrain", o)
    return {
        "mia_orig": o["mia_auc"], "mia_ours": u["mia_auc"], "mia_retrain": r["mia_auc"],
        "mia_gap_closed": _gap_closed(o["mia_auc"], u["mia_auc"], r["mia_auc"]),
        "forget_orig": o["forget_mse"], "forget_ours": u["forget_mse"],
        "forget_retrain": r["forget_mse"],
        "forget_gap_closed": _gap_closed(o["forget_mse"], u["forget_mse"], r["forget_mse"]),
        "test_ours": u["test_mse"], "retain_ours": u["retain_mse"],
        "comm_ours": u.get("comm_rounds"), "comm_retrain": r.get("comm_rounds"),
    }


def _table(title: str, rows: dict) -> str:
    cols = ["mia_orig", "mia_retrain", "mia_ours", "mia_gap_closed",
            "forget_gap_closed", "test_ours", "retain_ours", "comm_ours"]
    head = f"{title:<22}" + "".join(f"{c:>16}" for c in cols)
    lines = [head, "-" * len(head)]
    for name, s in rows.items():
        line = f"{name:<22}" + "".join(
            f"{s[c]:>16.4f}" if isinstance(s[c], float) else f"{str(s[c]):>16}" for c in cols)
        lines.append(line)
    return "\n".join(lines)


def _base(cfg_overrides, rounds, clients):
    return Config().override([
        "federated.enabled=true", "data.dataset=finance", "federated.partition=by_segment",
        f"federated.rounds={rounds}", f"federated.num_clients={clients}",
        "train.local_epochs=1", "unlearn.forget_client=0", "unlearn.recover_rounds=5",
    ] + cfg_overrides)


def recurrent_contrast(rounds, clients, log):
    """Patch/inverted transformers vs the LSTM: attribution should close less of
    the gap under recurrence."""
    rows = {}
    for model in ["patchtst", "itransformer", "lstm"]:
        log.info(f"[recurrent-contrast] {model}")
        res = compare(_base([f"model.name={model}"], rounds, clients), METHODS, log)
        rows[model] = summarize(res)
    return rows


def patch_overlap(rounds, clients, log):
    rows = {}
    for stride in [4, 8, 16]:                       # smaller stride = more patch overlap
        log.info(f"[patch-overlap] stride={stride}")
        res = compare(_base(["model.name=patchtst", f"model.stride={stride}"], rounds, clients),
                      METHODS, log)
        rows[f"stride={stride}"] = summarize(res)
    return rows


def dependency_length(rounds, clients, log):
    rows = {}
    for seq in [48, 96, 192]:
        log.info(f"[dependency-length] seq_len={seq}")
        res = compare(_base(["model.name=patchtst", f"data.seq_len={seq}"], rounds, clients),
                      METHODS, log)
        rows[f"seq_len={seq}"] = summarize(res)
    return rows


