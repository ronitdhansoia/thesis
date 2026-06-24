"""The federated transformer unlearning pipeline (method, end to end).

    attribution  ->  misalignment  ->  selective dampening  ->  recovery

Attribution is computed once on the trained model and drives both the
misalignment restriction and the dampening selection, matching the method's
stated order. Each stage mutates the model in place.
"""
from __future__ import annotations

from torch.utils.data import DataLoader, Subset

from ..utils.device import get_device
from .attribution import localize
from .misalign import misalign
from .recover import recover_federated
from .ssd import apply_ssd


def _loader(train_ds, idx, batch_size, shuffle):
    return DataLoader(Subset(train_ds, idx), batch_size=batch_size,
                      shuffle=shuffle, drop_last=False)


