"""Centralized training/eval — the Phase-0 sanity gate.

Trains one forecaster on one domain and reports test MSE/MAE. Also the gold
provenance for later unlearning comparisons.

Examples:
    python -m fedtsu.experiments.run_centralized --set model.name=patchtst data.dataset=ETTh1
    python -m fedtsu.experiments.run_centralized --config fedtsu/configs/finance_itransformer.yaml
"""
from __future__ import annotations

import argparse
import json
import os

from ..data.factory import build_loaders
from ..engine import evaluate, train
from ..models.registry import build_model
from ..utils.config import Config
from ..utils.device import device_info, get_device
from ..utils.logging import get_logger
from ..utils.seed import set_seed
from ..utils.checkpoint import save_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None, help="YAML config path")
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides a.b=c")
    p.add_argument("--epochs", type=int, default=None)
    return p.parse_args()


