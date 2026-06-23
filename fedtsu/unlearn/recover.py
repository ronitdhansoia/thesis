"""Utility recovery (method step 4).

After misalignment + dampening the model has forgotten the revoked stream but
lost some utility. We recover it with a brief retain-only fine-tune. In the
federated setting this is itself a short FedAvg over the retain clients — the
revoked client never participates and contributes no data, satisfying the
deployment constraint. A centralized variant is provided for the foundation-model
(Chronos) path.
"""
from __future__ import annotations

import os

from torch.utils.data import DataLoader, Subset

from ..federated.client import local_train
from ..federated.server import federated_train


