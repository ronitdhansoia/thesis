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


