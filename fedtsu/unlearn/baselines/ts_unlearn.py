"""TS-Unlearn (Wang et al., 2026) dual-objective, adapted to federated forecasting.

No public code exists, so this is implemented from the paper's description: a
dual objective that (a) drives erased predictions toward a Gaussian noise
distribution while (b) preserving predictions on the retained data. We fine-tune
the global model with

    L = retain_MSE(retain)  +  beta * MSE(forget_pred, gaussian_target)

where the Gaussian target is sampled per step with the retain targets' mean/std,
so the model's forget-set forecasts collapse toward uninformative noise.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ...engine import forward_batch


