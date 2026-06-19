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


def load_finance(
    tickers: list[str],
    start: str,
    end: str,
    root: str = "data_cache",
    target: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Equity indices + FX via yfinance.

    Builds a wide frame of daily adjusted closes (one column per ticker),
    forward/back-filled across non-overlapping trading calendars. The target
    defaults to the first ticker.
    """
    import yfinance as yf

    safe = "_".join(t.replace("^", "").replace("=", "").replace("/", "") for t in tickers)
    path = _cache_path(root, f"finance_{safe}_{start}_{end}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw
        close = pd.DataFrame(close)
        close = close.ffill().bfill()
        df = close.reset_index().rename(columns={"Date": "date", "index": "date"})
        df.columns = ["date"] + [str(c) for c in df.columns[1:]]
        df.to_csv(path, index=False)
    cols = [c for c in df.columns if c != "date"]
    tgt = target if (target and target in cols) else cols[0]
    # reorder so the target is last (tslib convention: target = last column)
    ordered = ["date"] + [c for c in cols if c != tgt] + [tgt]
    return df[ordered], tgt


