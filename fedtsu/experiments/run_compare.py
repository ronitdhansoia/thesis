"""Method-vs-baseline comparison — the Phase-4 driver.

Trains one federated model, revokes a client, runs every method through the same
evaluation harness (window-level MIA, residual influence, utility, efficiency),
and emits a comparison table with the retrain gold standard as reference.

Example:
    python -m fedtsu.experiments.run_compare --set model.name=patchtst \
        data.dataset=finance federated.num_clients=5 federated.rounds=15 \
        federated.partition=by_segment unlearn.forget_client=0
"""
from __future__ import annotations

import argparse
import os

from ..data.factory import build_loaders
from ..data.partition import client_sizes, partition_clients
from ..eval.efficiency import Timer, comm_rounds, speedup
from ..eval.influence_residual import residual_influence
from ..eval.mia import window_mia
from ..eval.report import save_report
from ..eval.utility import subset_utility, utility_metrics
from ..federated.server import federated_train
from ..models.registry import build_model
from ..unlearn.forgetset import build_forget_set
from ..unlearn.methods import Ctx, run_method
from ..utils.config import Config
from ..utils.device import device_info, get_device
from ..utils.logging import get_logger
from ..utils.seed import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--methods", nargs="*", default=["retrain", "ours", "grad_ascent",
                                                    "influence_xt", "ts_unlearn", "federaser"])
    return p.parse_args()


def _evaluate(model, train_ds, test_ds, fs, cfg, device, target_idx):
    test = utility_metrics(model, _test_loader(test_ds, cfg), cfg, device, target_idx)
    forget = subset_utility(model, train_ds, fs.forget_idx, cfg, device, target_idx)
    retain = subset_utility(model, train_ds, fs.retain_idx, cfg, device, target_idx)
    auc = window_mia(model, train_ds, fs.forget_idx, test_ds, cfg, device,
                     max_nonmembers=len(fs.forget_idx))
    return {"test_mse": test["mse"], "test_mae": test["mae"], "test_da": test["da"],
            "forget_mse": forget["mse"], "retain_mse": retain["mse"], "mia_auc": auc}


