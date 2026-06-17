"""Reproducibility helpers.

Federated + unlearning experiments compare a model against its own retrained
twin, so deterministic seeding matters: a difference must come from the method,
not from RNG drift. ``set_seed`` seeds Python, NumPy and Torch (all backends).
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Best-effort determinism; MPS does not honour all of these but they are
        # harmless there.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
