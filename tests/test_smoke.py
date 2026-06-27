"""Fast, no-network smoke tests for the Phase-0 foundation.

Uses a synthetic dataframe so CI never hits yfinance / GitHub. Verifies the
config tree round-trips, windowing produces tslib-shaped tuples with correct
shapes, and every model does a forward pass of the right output shape.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from fedtsu.utils.config import Config
from fedtsu.data.windows import build_datasets
from fedtsu.engine import forward_batch
from fedtsu.models.registry import build_model


def _synthetic_df(n=600, c=4):
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    cols = {f"v{i}": np.cumsum(rng.standard_normal(n)) for i in range(c - 1)}
    cols["OT"] = np.cumsum(rng.standard_normal(n))
    return pd.DataFrame({"date": dates, **cols})


def _cfg(model="patchtst"):
    return Config().override([
        f"model.name={model}", "data.seq_len=96", "data.label_len=48",
        "data.pred_len=24", "train.batch_size=16",
    ])


