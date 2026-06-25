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
    return torch.sqrt(sum((state[k].float() ** 2).sum() for k in ref_keys
                          if torch.is_floating_point(state[k]))).item()


