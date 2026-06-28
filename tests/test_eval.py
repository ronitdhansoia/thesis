"""Phase-4 tests: residual influence, report formatting, utility metrics, and a
window-level MIA AUC sanity check. No network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from fedtsu.data.windows import build_datasets
from fedtsu.eval.influence_residual import residual_influence
from fedtsu.eval.mia import mia_auc
from fedtsu.eval.report import format_table
from fedtsu.eval.utility import utility_metrics
from fedtsu.models.registry import build_model
from fedtsu.utils.config import Config


def test_residual_influence():
    assert residual_influence(0.10, 0.10) == 0.0          # matches retrain -> forgotten
    assert residual_influence(0.05, 0.10) == 0.5          # still memorizes (lower loss)
    assert residual_influence(0.20, 0.10) == 0.0          # worse than retrain -> clamp 0


def test_format_table_contains_methods():
    res = {"retrain": {"mia_auc": 0.5, "test_mse": 0.1},
           "ours": {"mia_auc": 0.52, "test_mse": 0.11}}
    t = format_table(res)
    assert "retrain" in t and "ours" in t and "mia_auc" in t


def _ds(n=400, c=3):
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    cols = {f"v{i}": np.cumsum(rng.standard_normal(n)) for i in range(c - 1)}
    cols["OT"] = np.cumsum(rng.standard_normal(n))
    df = pd.DataFrame({"date": dates, **cols})
    cfg = Config().override(["model.name=patchtst", "model.d_model=16", "model.e_layers=1",
                             "model.n_heads=2", "model.d_ff=32", "data.seq_len=48",
                             "data.label_len=24", "data.pred_len=12", "train.batch_size=16"])
    train, _, test = build_datasets(cfg, df, "OT")
    return cfg, train, test


def test_utility_and_mia_valid_ranges():
    from torch.utils.data import DataLoader
    cfg, train, test = _ds()
    model = build_model(cfg, train.n_channels)
    u = utility_metrics(model, DataLoader(train, batch_size=16), cfg, torch.device("cpu"))
    assert u["mse"] >= 0 and u["mae"] >= 0
    assert 0.0 <= u["da"] <= 1.0
    auc = mia_auc(model, DataLoader(train, batch_size=16),
                  DataLoader(test, batch_size=16), cfg, torch.device("cpu"))
    assert 0.0 <= auc <= 1.0
