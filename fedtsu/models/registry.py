"""Model factory: build any forecaster from a Config plus channel count."""
from __future__ import annotations

import torch.nn as nn

from .forecaster import TSLibForecaster
from .lstm import LSTMForecaster


def build_model(cfg, n_channels: int) -> nn.Module:
    """Instantiate the model named in ``cfg.model.name``.

    Chronos is intentionally excluded here: it is a pretrained foundation model
    with its own loading/LoRA path (see ``fedtsu/models/chronos.py``), not a
    from-scratch forecaster trained by our centralized/federated loops.
    """
    name = cfg.model.name.lower()
    if name == "patchtst":
        return TSLibForecaster("PatchTST", cfg.model, cfg.data, n_channels)
    if name == "itransformer":
        return TSLibForecaster("iTransformer", cfg.model, cfg.data, n_channels)
    if name == "lstm":
        return LSTMForecaster(cfg.model, cfg.data, n_channels)
    raise ValueError(
        f"unknown model '{cfg.model.name}'. Expected patchtst | itransformer | lstm "
        f"(chronos is built via fedtsu.models.chronos)."
    )
