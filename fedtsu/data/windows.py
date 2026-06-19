"""Windowing into ``(seq_x, seq_y, seq_x_mark, seq_y_mark)`` tuples.

Matches tslib's sample contract exactly so the vendored models run unchanged,
but with modern-pandas-safe code and train-fit scaling. The dataset also tracks
the absolute time index of every window's forecast region, which Phase 1 uses to
define segment-level forget sets under patch overlap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def make_time_features(dates: pd.Series) -> np.ndarray:
    """Calendar features in [-0.5, 0.5] (tslib ``timeenc=0`` style, robust to freq)."""
    dt = pd.to_datetime(dates)
    feats = np.stack(
        [
            dt.dt.month.to_numpy() / 12.0 - 0.5,
            dt.dt.day.to_numpy() / 31.0 - 0.5,
            dt.dt.dayofweek.to_numpy() / 6.0 - 0.5,
            dt.dt.hour.to_numpy() / 23.0 - 0.5,
        ],
        axis=1,
    ).astype(np.float32)
    return feats


def _borders(n: int, seq_len: int, train_ratio: float, val_ratio: float):
    """tslib-style split borders; val/test windows look back ``seq_len`` into the
    preceding split so no samples are wasted at boundaries."""
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    b1 = [0, n_train - seq_len, n_train + n_val - seq_len]
    b2 = [n_train, n_train + n_val, n]
    return b1, b2


