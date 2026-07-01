"""Naive gradient ascent — the crude unlearning baseline.

Maximize the forecasting loss on the forget set for a few steps (reverse the
gradient), optionally followed by retain recovery. Known to over-damage utility;
included to show the value of localization.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ...engine import forward_batch
from ..recover import recover_federated


def gradient_ascent(model, train_ds, partition, loaders, forget_set, cfg, run_dir,
                    device=None, log=None, steps=None, lr=None):
    steps = steps or cfg.unlearn.misalign_steps
    lr = lr or cfg.unlearn.misalign_lr
    forget_loader = DataLoader(Subset(train_ds, forget_set.forget_idx),
                               batch_size=cfg.train.batch_size, shuffle=True)
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    done = 0
    while done < steps:
        made_progress = False
        for batch in forget_loader:
            if done >= steps:
                break
            made_progress = True
            opt.zero_grad(set_to_none=True)
            y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                          cfg.data.pred_len, device)
            loss = -crit(y_hat, y_true)        # ascent: increase forget error
            loss.backward()
            opt.step()
            done += 1
        if not made_progress:                  # empty forget loader
            break
    if log:
        log.info(f"grad-ascent: {done} steps")
    # recover utility on retain clients
    recover_federated(model, train_ds, partition, loaders, forget_set.forget_clients,
                      cfg, run_dir, device=device, log=log)
    return model
