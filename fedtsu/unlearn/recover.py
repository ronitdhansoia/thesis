"""Utility recovery (method step 4).

After misalignment + dampening the model has forgotten the revoked stream but
lost some utility. We recover it with a brief retain-only fine-tune. In the
federated setting this is itself a short FedAvg over the retain clients — the
revoked client never participates and contributes no data, satisfying the
deployment constraint. A centralized variant is provided for the foundation-model
(Chronos) path.
"""
from __future__ import annotations

import os

from torch.utils.data import DataLoader, Subset

from ..federated.client import local_train
from ..federated.server import federated_train


def recover_federated(model, train_ds, partition, loaders, forget_clients, cfg,
                      run_dir, device=None, log=None):
    """Short FedAvg over retain clients only (revoked client excluded)."""
    rec_cfg = cfg.override([
        f"federated.rounds={cfg.unlearn.recover_rounds}",
        "federated.store_history=false",
    ])
    rec_dir = os.path.join(run_dir, "recover")
    os.makedirs(rec_dir, exist_ok=True)
    model, _ = federated_train(model, train_ds, partition, loaders, rec_cfg, rec_dir,
                               exclude_clients=forget_clients, device=device, log=log)
    return model


def recover_centralized(model, train_ds, retain_idx, cfg, device=None, log=None):
    """Fine-tune on the union of retain windows (used for the centralized /
    foundation-model path)."""
    loader = DataLoader(Subset(train_ds, retain_idx), batch_size=cfg.train.batch_size,
                        shuffle=True, drop_last=False)
    local_train(model, loader, cfg, device, cfg.unlearn.recover_epochs)
    if log:
        log.info(f"recover (centralized): {cfg.unlearn.recover_epochs} epochs "
                 f"on {len(retain_idx)} retain windows")
    return model
