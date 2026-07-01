"""Forecast utility metrics: MSE, MAE, and directional accuracy.

Directional accuracy is computed on the target channel as the agreement between
the sign of consecutive predicted changes and actual changes over the horizon —
the metric that matters for the financial domain.
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset

from ..engine import forward_batch
from ..utils.device import get_device


@torch.no_grad()
def utility_metrics(model, loader, cfg, device=None, target_idx: int = -1) -> dict:
    device = device or get_device(cfg.train.device)
    model.to(device).eval()
    mse_sum = mae_sum = n = 0.0
    da_correct = da_total = 0.0
    for batch in loader:
        y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                      cfg.data.pred_len, device)
        mse_sum += torch.sum((y_hat - y_true) ** 2).item()
        mae_sum += torch.sum(torch.abs(y_hat - y_true)).item()
        n += y_true.numel()
        # directional accuracy on the target channel
        if y_true.shape[1] >= 2:
            ph = y_hat[:, :, target_idx]
            th = y_true[:, :, target_idx]
            dh = torch.sign(ph[:, 1:] - ph[:, :-1])
            dt = torch.sign(th[:, 1:] - th[:, :-1])
            da_correct += torch.sum(dh == dt).item()
            da_total += dh.numel()
    if n == 0:
        return {"mse": float("nan"), "mae": float("nan"), "da": float("nan")}
    return {
        "mse": mse_sum / n,
        "mae": mae_sum / n,
        "da": (da_correct / da_total) if da_total else float("nan"),
    }


def subset_utility(model, train_ds, idx, cfg, device=None, target_idx=-1) -> dict:
    loader = DataLoader(Subset(train_ds, idx), batch_size=cfg.train.batch_size, shuffle=False)
    return utility_metrics(model, loader, cfg, device, target_idx)
