"""Window-level membership inference attack (Objective 3: verify forgetting).

Membership inference for sequences cannot treat windows as independent points, so
the attack operates at window granularity. We use a loss-based attacker (the LiRA
/ threshold family standard in unlearning evaluation): training members tend to
have lower per-window forecast loss than non-members, so the attacker scores each
window by ``-loss`` and we report ROC-AUC against the true membership label.

Members  = the revoked client's (forget) windows — they WERE trained on.
Non-members = windows the model never trained on (the test split).

Interpretation:
- A model that still memorizes the revoked stream  -> AUC > 0.5.
- Successful unlearning                            -> AUC ~ 0.5 (indistinguishable),
  matching what the full-retrain gold standard achieves.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

from ..engine import forward_batch
from ..utils.device import get_device


@torch.no_grad()
