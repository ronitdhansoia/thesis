"""Naive gradient ascent — the crude unlearning baseline.

Maximize the forecasting loss on the forget set for a few steps (reverse the
gradient), optionally followed by retain recovery. Known to over-damage utility;
included to show the value of localization.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ...engine import forward_batch
from ..recover import recover_federated


