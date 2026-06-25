"""Forecast utility metrics: MSE, MAE, and directional accuracy.

Directional accuracy is computed on the target channel as the agreement between
the sign of consecutive predicted changes and actual changes over the horizon —
the metric that matters for the financial domain.
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset

from ..engine import forward_batch
from ..utils.device import get_device


@torch.no_grad()
