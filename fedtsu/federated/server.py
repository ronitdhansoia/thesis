"""FedAvg server: round loop + weighted aggregation, recording update history.

Hand-rolled (not Flower) on purpose — with 5-10 clients a sequential simulation
is cheap, and we need direct access to every client's per-round update to feed
attribution and FedEraser. Clients can be *excluded* from a run (used by the
retrain gold standard, which simply drops the revoked client).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..engine import evaluate
from ..utils.device import get_device
from .client import local_train
from .history import History


def weighted_average_states(states: list[dict], weights: list[float]) -> dict:
    """FedAvg aggregation. Float tensors are weight-averaged; non-float buffers
    (e.g. BatchNorm ``num_batches_tracked`` in PatchTST) take the max so the
    global tracker is monotonic."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    out = {}
    for k in states[0]:
        if torch.is_floating_point(states[0][k]):
            acc = torch.zeros_like(states[0][k], dtype=torch.float64)
            for wi, s in zip(w, states):
                acc += wi * s[k].to(torch.float64)
            out[k] = acc.to(states[0][k].dtype)
        else:
            out[k] = torch.stack([s[k] for s in states]).max(dim=0).values
    return out


def _client_loader(train_ds, indices, batch_size):
    return DataLoader(Subset(train_ds, indices), batch_size=batch_size,
                      shuffle=True, drop_last=False)


