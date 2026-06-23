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


def run_method(name: str, ctx: Ctx):
    """Return an unlearned model for ``name``. Does not mutate ctx.model."""
    c = ctx
    if name == "ours":
        m = copy.deepcopy(c.model)
        unlearn(m, c.train_ds, c.partition, c.loaders, c.forget_set, c.cfg, c.run_dir,
                history=c.history, device=c.device, log=c.log)
        return m
    if name == "retrain":
        return retrain(c.build_fn, c.train_ds, c.partition, c.loaders,
                       c.forget_set.forget_clients, c.cfg, c.run_dir, c.device, c.log)
    if name == "grad_ascent":
        return gradient_ascent(copy.deepcopy(c.model), c.train_ds, c.partition, c.loaders,
                               c.forget_set, c.cfg, c.run_dir, c.device, c.log)
    if name == "influence_xt":
        return influence_unlearn(copy.deepcopy(c.model), c.train_ds, c.partition, c.loaders,
                                 c.forget_set, c.cfg, c.run_dir, c.device, c.log)
    if name == "ts_unlearn":
        return ts_unlearn(copy.deepcopy(c.model), c.train_ds, c.partition, c.loaders,
                          c.forget_set, c.cfg, c.run_dir, c.device, c.log)
    if name == "federaser":
        return federaser(c.build_fn, c.train_ds, c.partition, c.loaders,
                         c.forget_set.forget_clients, c.history, c.cfg, c.run_dir,
                         c.device, c.log)
    raise ValueError(f"unknown method '{name}', expected one of {METHODS}")
