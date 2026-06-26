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
def _per_window_loss(model, loader, cfg, device) -> np.ndarray:
    model.to(device).eval()
    losses = []
    for batch in loader:
        y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                      cfg.data.pred_len, device)
        # mean over horizon+channels per window
        per = ((y_hat - y_true) ** 2).mean(dim=(1, 2))
        losses.append(per.cpu().numpy())
    return np.concatenate(losses) if losses else np.array([])


def mia_auc(model, member_loader, nonmember_loader, cfg, device=None) -> float:
    device = device or get_device(cfg.train.device)
    lm = _per_window_loss(model, member_loader, cfg, device)
    ln = _per_window_loss(model, nonmember_loader, cfg, device)
    if len(lm) == 0 or len(ln) == 0:
        return float("nan")
    scores = np.concatenate([-lm, -ln])           # lower loss => more "member"
    labels = np.concatenate([np.ones_like(lm), np.zeros_like(ln)])
    return float(roc_auc_score(labels, scores))


def window_mia(model, train_ds, forget_idx, test_ds, cfg, device=None,
               max_nonmembers: int | None = None) -> float:
    """Convenience: AUC for forget windows (members) vs test windows (non-members)."""
    bs = cfg.train.batch_size
    member_loader = DataLoader(Subset(train_ds, forget_idx), batch_size=bs, shuffle=False)
    n_idx = list(range(len(test_ds)))
    if max_nonmembers is not None and len(n_idx) > max_nonmembers:
        # deterministic stride sample to match member count scale
        step = max(1, len(n_idx) // max_nonmembers)
        n_idx = n_idx[::step]
    nonmember_loader = DataLoader(Subset(test_ds, n_idx), batch_size=bs, shuffle=False)
    return mia_auc(model, member_loader, nonmember_loader, cfg, device)
