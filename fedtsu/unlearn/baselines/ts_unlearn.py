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


def ts_unlearn(model, train_ds, partition, loaders, forget_set, cfg, run_dir,
               device=None, log=None, steps=None, beta=None, lr=None):
    steps = steps or cfg.unlearn.misalign_steps
    beta = beta if beta is not None else cfg.unlearn.misalign_weight
    lr = lr or cfg.unlearn.misalign_lr

    bs = cfg.train.batch_size
    f_loader = DataLoader(Subset(train_ds, forget_set.forget_idx), batch_size=bs, shuffle=True)
    r_loader = DataLoader(Subset(train_ds, forget_set.retain_idx), batch_size=bs, shuffle=True)
    r_iter = iter(r_loader)

    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    done = 0
    while done < steps:
        made_progress = False
        for fbatch in f_loader:
            if done >= steps:
                break
            made_progress = True
            try:
                rbatch = next(r_iter)
            except StopIteration:
                r_iter = iter(r_loader); rbatch = next(r_iter)

            opt.zero_grad(set_to_none=True)
            # retain preservation
            ry_hat, ry_true = forward_batch(model, rbatch, cfg.data.label_len,
                                            cfg.data.pred_len, device)
            retain_loss = crit(ry_hat, ry_true)
            # forget -> gaussian noise (matched to retain target stats)
            fy_hat, _ = forward_batch(model, fbatch, cfg.data.label_len,
                                      cfg.data.pred_len, device)
            mu, sigma = ry_true.mean().detach(), ry_true.std().detach()
            noise = mu + sigma * torch.randn_like(fy_hat)
            forget_loss = crit(fy_hat, noise)
            (retain_loss + beta * forget_loss).backward()
            opt.step()
            done += 1
        if not made_progress:                  # empty forget loader
            break
    if log:
        log.info(f"ts-unlearn: {done} dual-objective steps")
    return model
