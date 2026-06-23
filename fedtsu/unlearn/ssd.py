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
