"""Selective Synaptic Dampening (method step 3).

Faithful re-implementation of Foster et al.'s ``ParameterPerturber.modify_weight``
(vendor/selective-synaptic-dampening/src/ssd.py), decoupled from their image
pipeline so it operates on any per-parameter importance dicts. The forget
importance handed in here is our *augmented* one (Fisher + history + attention),
which is what makes the dampening federation- and attention-aware.

For each parameter, where ``forget_imp > alpha * retain_imp`` (the synapse is
disproportionately responsible for the forget stream), scale it by
``min((lambda * retain_imp / forget_imp) ^ exponent, 1)`` — never amplifying.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def apply_ssd(model, forget_importance: dict, retain_importance: dict,
              alpha: float, lam: float, exponent: float = 1.0,
              lower_bound: float = 1.0) -> dict:
    """Dampen weights in place. Returns stats (count/fraction dampened)."""
    n_damp = 0
    n_tot = 0
    for n, p in model.named_parameters():
        if n not in forget_importance:
            continue
        fimp = forget_importance[n].to(p.device)
        oimp = retain_importance[n].to(p.device)
        n_tot += p.numel()

        locations = torch.where(fimp > alpha * oimp)
        if locations[0].numel() == 0:
            continue
        # dampening factor computed only at the selected synapses;
        # clamped at lower_bound so a parameter's magnitude never increases
        update = ((oimp[locations].mul(lam)).div(fimp[locations] + 1e-12)
                  .pow(exponent).clamp_max_(lower_bound))
        p[locations] = p[locations].mul(update)
        n_damp += locations[0].numel()
    return {"n_dampened": n_damp, "n_total": n_tot,
            "frac_dampened": n_damp / max(n_tot, 1)}
