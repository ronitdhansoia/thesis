"""Run the unlearning method and report pre/post forget-vs-retain utility.

Trains a federated model (or reuses one), revokes a client, runs the pipeline,
and prints the key signal: forget-set error should rise toward retain-set error
while test utility is preserved. Full verification (window-level MIA, residual
influence, retrain comparison) is Phase 4.

Example:
    python -m fedtsu.experiments.run_unlearn --set model.name=patchtst \
        data.dataset=finance federated.num_clients=5 federated.rounds=15 \
        unlearn.forget_client=0
"""
from __future__ import annotations

import argparse
import copy
import json
import os

from torch.utils.data import DataLoader, Subset

from ..data.factory import build_loaders
from ..data.partition import client_sizes, partition_clients
from ..engine import evaluate
from ..federated.server import federated_train
from ..models.registry import build_model
from ..unlearn.forgetset import build_forget_set
from ..unlearn.pipeline import unlearn
from ..utils.checkpoint import save_checkpoint
from ..utils.config import Config
from ..utils.device import device_info, get_device
from ..utils.logging import get_logger
from ..utils.seed import set_seed


def _subset_mse(model, train_ds, idx, cfg, device):
    loader = DataLoader(Subset(train_ds, idx), batch_size=cfg.train.batch_size, shuffle=False)
    return evaluate(model, loader, cfg, device)["mse"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--set", nargs="*", default=[])
    return p.parse_args()


