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


def federated_train(model, train_ds, partition, loaders, cfg, run_dir, *,
                    exclude_clients=None, device=None, log=None):
    """Run FedAvg. Returns (global_model, History).

    Args:
        model: freshly built global model (architecture only; weights re-inited).
        train_ds: the train ForecastWindows (clients are Subsets of it).
        partition: {client_id: [window indices]}.
        loaders: dict with 'val'/'test' for global tracking.
        exclude_clients: client ids to drop entirely (e.g. revoked client for the
            retrain gold standard).
    """
    device = device or get_device(cfg.train.device)
    exclude = set(exclude_clients or [])
    clients = [c for c in sorted(partition) if c not in exclude]
    rng = np.random.default_rng(cfg.seed)

    model.to(device)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    hist = History(run_dir, enabled=cfg.federated.store_history)

    # one scratch model reused by every client (each loads the global state
    # before training, so sharing it is equivalent to a fresh copy per client)
    local_model = copy.deepcopy(model)

    n_select = max(1, int(round(cfg.federated.client_frac * len(clients))))
    for r in range(cfg.federated.rounds):
        hist.start_round(r, global_state)
        selected = sorted(int(c) for c in rng.choice(clients, size=n_select, replace=False)) \
            if n_select < len(clients) else clients

        local_states, weights = [], []
        for c in selected:
            local_model.load_state_dict(global_state)
            loader = _client_loader(train_ds, partition[c], cfg.train.batch_size)
            state = local_train(local_model, loader, cfg, device, cfg.train.local_epochs)
            n = len(partition[c])
            local_states.append(state)
            weights.append(n)
            hist.record_client(r, c, state, n)

        global_state = weighted_average_states(local_states, weights)
        model.load_state_dict(global_state)

        if log and (r % max(1, cfg.federated.rounds // 10) == 0 or r == cfg.federated.rounds - 1):
            val = evaluate(model, loaders["val"], cfg, device)
            log.info(f"round {r:02d} | clients {selected} | val_mse {val['mse']:.4f}")

    hist.finalize(cfg.federated.rounds)
    return model, hist
