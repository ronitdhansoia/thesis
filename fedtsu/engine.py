"""Reusable training / evaluation loop.

Shared by the centralized baseline, federated client steps, and unlearning
recovery, so every code path optimizes the model identically. Models follow the
uniform forecaster signature; the decoder input is built tslib-style (label_len
warm-start + zero-filled horizon) and simply ignored by patch/inverted models.
"""
from __future__ import annotations

import copy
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
