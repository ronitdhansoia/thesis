"""Xu & Teng influence-function unlearning, applied off-label to the federated
transformer (proposal baseline; expected to expose failure modes).

Influence unlearning removes a sample's contribution with a Newton step
``theta <- theta + H^{-1} sum_{z in D_f} grad L(z)``. The full Hessian is
intractable here, so we use the diagonal empirical Fisher as ``H`` (the standard
practical approximation, as in their load-forecasting setting). On transformers
this preconditioning is ill-conditioned, which is precisely the weakness the
thesis argues for.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ...engine import forward_batch
from ..attribution import fisher_diagonal


def influence_unlearn(model, train_ds, partition, loaders, forget_set, cfg, run_dir,
                      device=None, log=None, damping=0.1, step_scale=0.1,
                      max_rel_step=0.1):
    model.to(device)
    forget_loader = DataLoader(Subset(train_ds, forget_set.forget_idx),
                               batch_size=cfg.train.batch_size, shuffle=False)

    # diagonal Fisher as Hessian proxy (over the full data is ideal; use forget+retain mix)
    fisher = fisher_diagonal(model, loaders["train"], cfg, device,
                             max_batches=cfg.unlearn.fisher_batches)

    # accumulate summed forget gradient
    grad_sum = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    crit = nn.MSELoss(reduction="sum")
    model.eval()
    for batch in forget_loader:
        model.zero_grad(set_to_none=True)
        y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                      cfg.data.pred_len, device)
        crit(y_hat, y_true).backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                grad_sum[n] += p.grad.detach()
    model.zero_grad(set_to_none=True)

    # Newton-style update preconditioned by diagonal Fisher. Damping is relative
    # to each tensor's mean Fisher (the ill-conditioning the thesis highlights:
    # near-zero Fisher entries on transformers blow the raw step up), and each
    # per-parameter step is norm-clipped to a fraction of the weight norm so the
    # method degrades rather than diverging numerically.
    with torch.no_grad():
        for n, p in model.named_parameters():
            denom = fisher[n] + damping * fisher[n].mean() + 1e-8
            precond = grad_sum[n] / denom
            update = step_scale * precond
            cap = max_rel_step * (p.norm() + 1e-8)
            unorm = update.norm()
            if unorm > cap:
                update = update * (cap / unorm)
            p.add_(update)                      # move to undo forget contribution
    if log:
        log.info("influence (Xu&Teng): applied damped diagonal-Fisher Newton step")
    return model
