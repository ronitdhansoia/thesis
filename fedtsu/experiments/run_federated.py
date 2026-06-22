"""Federated training — Phase-1 gate.

Trains a forecaster with FedAvg across simulated clients, persists the per-round
update history, and constructs the forget set so the revocation semantics are
exercised end-to-end.

Examples:
    python -m fedtsu.experiments.run_federated --set model.name=patchtst \
        data.dataset=finance federated.num_clients=5 federated.rounds=20
"""
from __future__ import annotations

import argparse
import json
import os

from ..data.factory import build_loaders
from ..data.partition import client_sizes, partition_clients
from ..engine import evaluate
from ..federated.server import federated_train
from ..models.registry import build_model
from ..unlearn.forgetset import build_forget_set
from ..utils.checkpoint import save_checkpoint
from ..utils.config import Config
from ..utils.device import device_info, get_device
from ..utils.logging import get_logger
from ..utils.seed import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--set", nargs="*", default=[])
    return p.parse_args()


