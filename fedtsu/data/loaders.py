"""Raw data loaders. Each returns a tidy DataFrame with a ``date`` column
followed by numeric feature columns; the target column name is returned too.

Sources:
- ETT (ETTh1/h2, ETTm1/m2): auto-downloaded from the official ETDataset repo.
- finance: equity indices + FX via yfinance (adjusted close).
- electricity (UCI ECL): expects the standard LTSF ``electricity.csv`` in the
  cache (large, license-gated mirror); we give a clear message if absent.
"""
from __future__ import annotations

import os

import pandas as pd

_ETT_BASE = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small"
_ETT_FILES = {"ETTh1", "ETTh2", "ETTm1", "ETTm2"}


def _cache_path(root: str, name: str) -> str:
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, name)


def load_ett(name: str, root: str = "data_cache") -> tuple[pd.DataFrame, str]:
    """ETT-small. Columns: date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT (target)."""
    if name not in _ETT_FILES:
        raise ValueError(f"unknown ETT variant '{name}', expected one of {_ETT_FILES}")
    path = _cache_path(root, f"{name}.csv")
    if not os.path.exists(path):
        url = f"{_ETT_BASE}/{name}.csv"
        df = pd.read_csv(url)
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path)
    return df, "OT"


