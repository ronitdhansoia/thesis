"""Partition training windows across federated clients.

We use horizontal FL: every client shares the same feature schema (so the model
architecture is identical and FedAvg can average weights) but holds a different
set of *windows*. Two schemes:

- ``iid``        : windows shuffled and split into equal shards (homogeneous).
- ``by_segment`` : each client owns a contiguous slice of the timeline — the
                   realistic "each institution / meter cohort contributed a
                   distinct period or stream" setting, and non-IID.

A client is the unit of revocation, so its window index list defines its
footprint. Window index ``i`` starts at series position ``i``, so index order is
temporal order.
"""
from __future__ import annotations

import numpy as np


def partition_clients(n_windows: int, fed_cfg, seed: int = 42) -> dict[int, list[int]]:
    k = fed_cfg.num_clients
    if k < 1:
        raise ValueError("num_clients must be >= 1")
    idx = np.arange(n_windows)
    scheme = fed_cfg.partition.lower()

    if scheme == "iid":
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    elif scheme == "by_segment":
        pass  # keep temporal order -> contiguous segments
    else:
        raise ValueError(
            f"unknown partition '{fed_cfg.partition}'. Use 'iid' or 'by_segment' "
            f"(per-series splits would change the model input dim and break FedAvg)."
        )

    shards = np.array_split(idx, k)
    return {c: sorted(int(i) for i in shard) for c, shard in enumerate(shards)}


def client_sizes(partition: dict[int, list[int]]) -> dict[int, int]:
    return {c: len(ix) for c, ix in partition.items()}
