"""Client-side local update for federated rounds.

A client copies the current global weights, runs a few local epochs on its own
windows, and returns its resulting state. Kept separate from ``engine.train`` (no
early stopping / val) because federated rounds optimize for a fixed local budget.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..engine import forward_batch


def local_train(model, loader, cfg, device, local_epochs: int) -> dict:
    """Train ``model`` in place for ``local_epochs`` and return its state_dict."""
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                           weight_decay=cfg.train.weight_decay)
    crit = nn.MSELoss()
    for _ in range(local_epochs):
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                          cfg.data.pred_len, device)
            loss = crit(y_hat, y_true)
            loss.backward()
            if cfg.train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
