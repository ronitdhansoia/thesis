"""Per-round, per-client update history — the linchpin of the whole method.

Attribution (Phase 2) localizes a revoked client's footprint by reading back its
stored updates; FedEraser (Phase 3) reconstructs a calibrated model from them.
Neither is possible unless we record histories *during* training, so this is
built into the federated loop from the start rather than bolted on.

Layout (disk-backed so long runs stay within memory):
    <run_dir>/history/
        meta.json                 # index: rounds, participating clients, sizes
        global_r{r}.pt            # global state at the START of round r
        delta_r{r}_c{c}.pt        # client c's (local - global) delta that round

Deltas (not full states) are stored: they are exactly what FedEraser and the
attention/Fisher attribution consume, and are cheaper.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import torch


def _detach_cpu(state: dict) -> dict:
    return {k: v.detach().to("cpu").clone() for k, v in state.items()}


def state_delta(local_state: dict, global_state: dict) -> dict:
    """Per-tensor (local - global). Non-float tensors (e.g. num_batches_tracked)
    are passed through as the local value since differencing them is meaningless."""
    delta = {}
    for k, lv in local_state.items():
        gv = global_state[k]
        if torch.is_floating_point(lv):
            delta[k] = (lv.detach().cpu() - gv.detach().cpu())
        else:
            delta[k] = lv.detach().cpu().clone()
    return delta


