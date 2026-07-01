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
    b1 = [0, max(0, n_train - seq_len), max(0, n_train + n_val - seq_len)]
    b2 = [n_train, n_train + n_val, n]
    return b1, b2


class ForecastWindows(Dataset):
    SPLITS = {"train": 0, "val": 1, "test": 2}

    def __init__(self, df: pd.DataFrame, target: str, *, flag: str, seq_len: int,
                 label_len: int, pred_len: int, features: str = "M", scale: bool = True,
                 train_ratio: float = 0.7, val_ratio: float = 0.1,
                 scaler: StandardScaler | None = None):
        assert flag in self.SPLITS
        self.seq_len, self.label_len, self.pred_len = seq_len, label_len, pred_len
        si = self.SPLITS[flag]

        cols = [c for c in df.columns if c != "date"]
        if features == "S":                      # univariate: target only
            cols = [target]
        data_df = df[cols].astype(np.float32)
        values = data_df.to_numpy()

        n = len(df)
        b1, b2 = _borders(n, seq_len, train_ratio, val_ratio)

        # fit scaler on the TRAIN slice only, then transform the whole series
        if scale:
            if scaler is None:
                scaler = StandardScaler().fit(values[b1[0]:b2[0]])
            values = scaler.transform(values)
        self.scaler = scaler

        self.data_x = values[b1[si]:b2[si]]
        self.data_y = values[b1[si]:b2[si]]
        marks = make_time_features(df["date"])
        self.data_mark = marks[b1[si]:b2[si]]
        # absolute index of each row within the full series (for forget masks)
        self.abs_index = np.arange(b1[si], b2[si])

        self.n_channels = self.data_x.shape[1]
        self.target_idx = cols.index(target)

    def __len__(self) -> int:
        return max(0, len(self.data_x) - self.seq_len - self.pred_len + 1)

    def __getitem__(self, idx: int):
        s, e = idx, idx + self.seq_len
        rb, re = e - self.label_len, e + self.pred_len
        seq_x = torch.from_numpy(self.data_x[s:e])
        seq_y = torch.from_numpy(self.data_y[rb:re])
        seq_x_mark = torch.from_numpy(self.data_mark[s:e])
        seq_y_mark = torch.from_numpy(self.data_mark[rb:re])
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def forecast_abs_range(self, idx: int) -> tuple[int, int]:
        """Absolute [start, end) time index of window ``idx``'s prediction region."""
        e = idx + self.seq_len
        return int(self.abs_index[e]), int(self.abs_index[e] + self.pred_len)


def build_datasets(cfg, df: pd.DataFrame, target: str):
    """Return (train, val, test) ForecastWindows sharing the train-fit scaler."""
    common = dict(
        seq_len=cfg.data.seq_len, label_len=cfg.data.label_len, pred_len=cfg.data.pred_len,
        features=cfg.data.features, scale=cfg.data.scale,
        train_ratio=cfg.data.train_ratio, val_ratio=cfg.data.val_ratio,
    )
    train = ForecastWindows(df, target, flag="train", **common)
    val = ForecastWindows(df, target, flag="val", scaler=train.scaler, **common)
    test = ForecastWindows(df, target, flag="test", scaler=train.scaler, **common)
    return train, val, test
