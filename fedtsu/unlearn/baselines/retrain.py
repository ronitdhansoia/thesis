"""Full retraining — the gold standard.

Trains a fresh model with FedAvg over the retain clients only (the revoked
client never participates). Every other method is measured against this.
"""
from __future__ import annotations

import os

from ...federated.server import federated_train


def retrain(build_fn, train_ds, partition, loaders, forget_clients, cfg, run_dir,
            device=None, log=None):
    model = build_fn()
    cfg2 = cfg.override(["federated.store_history=false"])
    rdir = os.path.join(run_dir, "retrain")
    os.makedirs(rdir, exist_ok=True)
    model, _ = federated_train(model, train_ds, partition, loaders, cfg2, rdir,
                               exclude_clients=forget_clients, device=device, log=log)
    return model
