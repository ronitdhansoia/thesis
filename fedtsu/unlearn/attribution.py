"""Localize a revoked stream's footprint (method step 1).

Three signals, combined into a single per-parameter forget-importance that the
SSD dampener consumes:

1. Diagonal (empirical) Fisher on the forget set — the SSD base signal:
   mean of grad(loss)^2 per parameter. Also computed on the retain set as the
   reference importance.
2. Federated update-history footprint — sum of the revoked client's squared
   per-round deltas. This is information a *centralized* method cannot see: it
   says which parameters the revoked client actually moved during training.
3. Attention responsibility — for patch/inverted transformers, how much more
   each attention layer concentrates on forget inputs than retain inputs; used
   to boost that layer's projection parameters. Empty for the LSTM, which is
   exactly why attribution is expected to degrade under recurrence.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..engine import forward_batch


def _param_names(model) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def fisher_diagonal(model, loader, cfg, device, max_batches: int | None = None) -> dict:
    """Diagonal empirical Fisher = mean over batches of grad(MSE)^2 per param.
    Faithful to SSD's ``calc_importance`` but for the forecasting MSE objective."""
    model.to(device).eval()
    imp = {n: torch.zeros_like(p, device=device) for n, p in model.named_parameters()
           if p.requires_grad}
    crit = nn.MSELoss()
    nb = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        model.zero_grad(set_to_none=True)
        y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                      cfg.data.pred_len, device)
        crit(y_hat, y_true).backward()
        for n, p in model.named_parameters():
            if p.grad is not None and n in imp:
                imp[n] += p.grad.detach() ** 2
        nb += 1
    for n in imp:
        imp[n] /= max(nb, 1)
    model.zero_grad(set_to_none=True)
    return imp


def history_footprint(history, forget_clients, model) -> dict:
    """Sum of squared per-round deltas of the revoked client(s) over training."""
    names = set(_param_names(model))
    fp = {n: torch.zeros_like(p) for n, p in model.named_parameters() if n in names}
    if history is None:
        return fp
    for c in forget_clients:
        for r in history.rounds_for_client(c):
            delta = history.load_delta(r, c)
            for n in names:
                if n in delta and torch.is_floating_point(delta[n]):
                    fp[n] += delta[n].to(fp[n].device) ** 2
    return fp


# --------------------------------------------------------------- attention
