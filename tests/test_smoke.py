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


def test_config_override_roundtrip(tmp_path):
    cfg = Config().override(["model.name=itransformer", "data.pred_len=36", "seed=7"])
    assert cfg.model.name == "itransformer"
    assert cfg.data.pred_len == 36 and cfg.seed == 7
    p = tmp_path / "c.yaml"
    cfg.save(str(p))
    assert Config.load(str(p)).data.pred_len == 36


def test_window_shapes():
    cfg = _cfg()
    df = _synthetic_df()
    train, val, test = build_datasets(cfg, df, "OT")
    assert train.n_channels == 4
    seq_x, seq_y, mx, my = train[0]
    assert seq_x.shape == (96, 4)
    assert seq_y.shape == (48 + 24, 4)
    assert mx.shape == (96, 4) and my.shape == (72, 4)
    # forecast region maps to absolute indices
    a, b = train.forecast_abs_range(0)
    assert b - a == 24


def test_cap_channels():
    from fedtsu.data.loaders import _cap_channels

    df = _synthetic_df(n=50, c=10)
    capped = _cap_channels(df, "OT", 4)
    assert list(capped.columns[:1]) == ["date"] and capped.columns[-1] == "OT"
    assert capped.shape == (50, 5)  # date + 4 series
    # deterministic + spread across the series
    assert list(capped.columns) == list(_cap_channels(df, "OT", 4).columns)
    # no-ops: cap disabled or wider than the frame
    assert _cap_channels(df, "OT", None).shape == df.shape
    assert _cap_channels(df, "OT", 99).shape == df.shape


def test_all_models_forward():
    df = _synthetic_df()
    for name in ["patchtst", "itransformer", "lstm"]:
        cfg = _cfg(name)
        train, _, _ = build_datasets(cfg, df, "OT")
        model = build_model(cfg, train.n_channels)
        batch = [t.unsqueeze(0) for t in train[0]]  # batch size 1
        y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                      cfg.data.pred_len, torch.device("cpu"))
        assert y_hat.shape == (1, 24, 4), f"{name} -> {tuple(y_hat.shape)}"
        assert y_true.shape == (1, 24, 4)
