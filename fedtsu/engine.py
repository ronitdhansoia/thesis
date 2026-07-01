"""Reusable training / evaluation loop.

Shared by the centralized baseline, federated client steps, and unlearning
recovery, so every code path optimizes the model identically. Models follow the
uniform forecaster signature; the decoder input is built tslib-style (label_len
warm-start + zero-filled horizon) and simply ignored by patch/inverted models.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils.device import get_device


def _make_dec_input(seq_y: torch.Tensor, label_len: int, pred_len: int) -> torch.Tensor:
    zeros = torch.zeros_like(seq_y[:, -pred_len:, :])
    return torch.cat([seq_y[:, :label_len, :], zeros], dim=1)


def forward_batch(model, batch, label_len, pred_len, device):
    """Run one batch, returning (y_hat, y_true) over the forecast horizon."""
    seq_x, seq_y, seq_x_mark, seq_y_mark = (b.float().to(device) for b in batch)
    x_dec = _make_dec_input(seq_y, label_len, pred_len)
    y_hat = model(seq_x, seq_x_mark, x_dec, seq_y_mark)
    y_true = seq_y[:, -pred_len:, :]
    return y_hat, y_true


@torch.no_grad()
def evaluate(model, loader: DataLoader, cfg, device=None) -> dict:
    device = device or get_device(cfg.train.device)
    model.eval()
    mse_sum = mae_sum = n = 0.0
    for batch in loader:
        y_hat, y_true = forward_batch(model, batch, cfg.data.label_len, cfg.data.pred_len, device)
        mse_sum += torch.sum((y_hat - y_true) ** 2).item()
        mae_sum += torch.sum(torch.abs(y_hat - y_true)).item()
        n += y_true.numel()
    if n == 0:
        return {"mse": float("nan"), "mae": float("nan")}
    return {"mse": mse_sum / n, "mae": mae_sum / n}


@dataclass
class TrainResult:
    best_state: dict
    history: list


def train(model, loaders, cfg, device=None, *, epochs=None, log=None) -> TrainResult:
    """Train with Adam + MSE, early-stopping on val MSE; restore best weights."""
    device = device or get_device(cfg.train.device)
    model.to(device)
    epochs = epochs if epochs is not None else cfg.train.epochs
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                           weight_decay=cfg.train.weight_decay)
    crit = nn.MSELoss()

    def _snapshot():
        # keep the snapshot on CPU so long runs don't hold two models on-device
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    best_val = float("inf")
    best_state = _snapshot()
    bad = 0
    history = []
    for ep in range(epochs):
        model.train()
        for batch in loaders["train"]:
            opt.zero_grad(set_to_none=True)
            y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                          cfg.data.pred_len, device)
            loss = crit(y_hat, y_true)
            loss.backward()
            if cfg.train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()

        val = evaluate(model, loaders["val"], cfg, device)
        history.append({"epoch": ep, "val_mse": val["mse"], "val_mae": val["mae"]})
        if log:
            log.info(f"epoch {ep:02d} | val_mse {val['mse']:.4f} | val_mae {val['mae']:.4f}")
        if val["mse"] < best_val - 1e-6:
            best_val, best_state, bad = val["mse"], _snapshot(), 0
        else:
            bad += 1
            if bad >= cfg.train.patience:
                if log:
                    log.info(f"early stop at epoch {ep}")
                break

    model.load_state_dict(best_state)
    return TrainResult(best_state=best_state, history=history)
