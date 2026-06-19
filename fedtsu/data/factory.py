"""One-call data assembly: raw frame -> windowed datasets -> DataLoaders."""
from __future__ import annotations

from torch.utils.data import DataLoader

from .loaders import load_raw
from .windows import build_datasets


def build_loaders(cfg, *, shuffle_train: bool = True):
    """Return (loaders, meta) where loaders is a dict and meta carries n_channels."""
    df, target = load_raw(cfg)
    train_ds, val_ds, test_ds = build_datasets(cfg, df, target)
    bs = cfg.train.batch_size
    loaders = {
        "train": DataLoader(train_ds, batch_size=bs, shuffle=shuffle_train, drop_last=True),
        "val": DataLoader(val_ds, batch_size=bs, shuffle=False),
        "test": DataLoader(test_ds, batch_size=bs, shuffle=False),
    }
    meta = {
        "n_channels": train_ds.n_channels,
        "target": target,
        "target_idx": train_ds.target_idx,
        "datasets": {"train": train_ds, "val": val_ds, "test": test_ds},
    }
    return loaders, meta
