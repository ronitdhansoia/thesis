"""FedEraser (Liu et al., IWQoS 2021), implemented from the paper (no public code).

FedEraser reconstructs the global model without the revoked client by reusing the
stored per-round client updates, *calibrated*: the retained clients' stored deltas
give the update magnitude, while a few cheap local steps from the current
reconstructed model give a fresh direction. This is exactly why we persisted the
per-round update history during federated training.

    global_0 = stored global at round 0
    for each round r:
        for each retained client c active in r:
            dir_c   = local_train(reconstructed_global, c data, cali_epochs) - reconstructed_global
            cal_c   = ||stored_delta[r,c]|| * dir_c / ||dir_c||
        global <- global + weighted_avg(cal_c)
"""
from __future__ import annotations

import copy

import torch
from torch.utils.data import DataLoader, Subset

from ...federated.client import local_train
from ...federated.server import weighted_average_states


def _flat_norm(state, ref_keys):
    sq = [(state[k].float() ** 2).sum() for k in ref_keys
          if torch.is_floating_point(state[k])]
    if not sq:
        return 0.0
    return torch.sqrt(torch.stack(sq).sum()).item()


def federaser(build_fn, train_ds, partition, loaders, forget_clients, history, cfg,
              run_dir, device=None, log=None, cali_epochs=1):
    forget_clients = set(forget_clients)
    model = build_fn().to(device)
    # start from the recorded initial global
    global_state = history.load_global(0)
    model.load_state_dict(global_state)
    float_keys = [k for k, v in global_state.items() if torch.is_floating_point(v)]

    n_rounds = getattr(history, "n_rounds", cfg.federated.rounds)
    for r in range(n_rounds):
        retained = [c for c in history.round_clients.get(r, []) if c not in forget_clients]
        if not retained:
            continue
        cal_deltas, weights = [], []
        for c in retained:
            stored = history.load_delta(r, c)
            local = copy.deepcopy(model)
            loader = DataLoader(Subset(train_ds, partition[c]),
                                batch_size=cfg.train.batch_size, shuffle=True)
            new_state = local_train(local, loader, cfg, device, cali_epochs)
            # fresh direction, stored magnitude (FedEraser calibration)
            direction = {k: (new_state[k] - global_state[k]) for k in new_state}
            dnorm = _flat_norm(direction, float_keys) + 1e-12
            snorm = _flat_norm(stored, float_keys)
            scale = snorm / dnorm
            cal = {k: (direction[k] * scale if torch.is_floating_point(direction[k])
                       else stored[k]) for k in direction}
            cal_deltas.append(cal)
            weights.append(len(partition[c]))

        agg = weighted_average_states(cal_deltas, weights)
        global_state = {k: (global_state[k] + agg[k] if torch.is_floating_point(global_state[k])
                            else agg[k]) for k in global_state}
        model.load_state_dict(global_state)
        if log and (r % max(1, n_rounds // 5) == 0 or r == n_rounds - 1):
            log.info(f"federaser round {r}: calibrated {len(retained)} clients")
    return model
