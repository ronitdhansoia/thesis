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


