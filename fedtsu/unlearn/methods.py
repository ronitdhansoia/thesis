"""Uniform dispatch over the unlearning method and all baselines.

Every method maps (trained model + federated context + forget set) -> an
unlearned model, so the evaluation harness can score them identically.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

from .baselines.federaser import federaser
from .baselines.grad_ascent import gradient_ascent
from .baselines.influence_xt import influence_unlearn
from .baselines.retrain import retrain
from .baselines.ts_unlearn import ts_unlearn
from .pipeline import unlearn

METHODS = ["ours", "retrain", "grad_ascent", "influence_xt", "ts_unlearn", "federaser"]


@dataclass
class Ctx:
    model: object              # trained global model (read-only reference)
    build_fn: Callable         # () -> fresh model (for retrain / federaser)
    train_ds: object
    partition: dict
    loaders: dict
    forget_set: object
    history: object
    cfg: object
    run_dir: str
    device: object
    log: object = None


