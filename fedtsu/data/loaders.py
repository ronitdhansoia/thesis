"""Raw data loaders. Each returns a tidy DataFrame with a ``date`` column
followed by numeric feature columns; the target column name is returned too.

Sources:
- ETT (ETTh1/h2, ETTm1/m2): auto-downloaded from the official ETDataset repo.
- finance: equity indices + FX via yfinance (adjusted close).
- electricity / traffic / solar (large benchmarks): auto-downloaded from the
  LSTNet benchmark mirror (Lai et al., github.com/laiguokun) and converted to
  the LTSF layout (date + series columns, target ``OT`` last). If the standard
  LTSF ``electricity.csv`` is already in the cache it is used as-is.
"""
from __future__ import annotations

import os
import urllib.request

import pandas as pd

_ETT_BASE = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small"
_ETT_FILES = {"ETTh1", "ETTh2", "ETTm1", "ETTm2"}

_LSTNET_BASE = "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master"
# name -> (remote path, series start, sampling freq); shapes per the LSTNet paper.
_LSTNET = {
    "electricity": ("electricity/electricity.txt.gz", "2012-01-01", "h"),    # 26304 x 321, hourly kWh
    "traffic": ("traffic/traffic.txt.gz", "2015-01-01", "h"),                # 17544 x 862, road occupancy
    "solar": ("solar-energy/solar_AL.txt.gz", "2006-01-01", "10min"),        # 52560 x 137, PV power
}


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
        if raw is None or len(raw) == 0:
            raise RuntimeError(
                f"yfinance returned no data for {tickers} ({start}..{end}); "
                "check network access / ticker symbols, or reuse a cached CSV in "
                f"'{root}'."
            )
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


def load_lstnet(name: str, root: str = "data_cache") -> tuple[pd.DataFrame, str]:
    """Large LSTNet benchmarks (electricity/traffic/solar) in LTSF layout.

    A pre-existing LTSF ``<name>.csv`` (date + series + OT) in the cache wins;
    otherwise the raw ``.txt.gz`` matrix is fetched once and dates are stamped
    from the documented series start/frequency. The last series is the target
    ``OT`` (LTSF convention).
    """
    if name not in _LSTNET:
        raise ValueError(f"unknown LSTNet dataset '{name}', expected one of {set(_LSTNET)}")
    csv_path = _cache_path(root, f"{name}.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path), "OT"

    remote, start, freq = _LSTNET[name]
    base = os.path.basename(remote)                       # e.g. electricity.txt.gz
    txt = _cache_path(root, base[:-3])                    # unpacked copy, if present
    gz = _cache_path(root, base)
    if not os.path.exists(txt) and not os.path.exists(gz):
        urllib.request.urlretrieve(f"{_LSTNET_BASE}/{remote}", gz)
    src = txt if os.path.exists(txt) else gz
    df = pd.read_csv(src, header=None, dtype="float32")
    df.columns = [str(i) for i in range(df.shape[1] - 1)] + ["OT"]
    dates = pd.Series(pd.date_range(start, periods=len(df), freq=freq), name="date")
    return pd.concat([dates, df], axis=1), "OT"


def _cap_channels(df: pd.DataFrame, target: str, max_channels: int | None) -> pd.DataFrame:
    """Deterministically subsample to ``max_channels`` series (target always kept,
    last). Evenly spaced across the series so the subset stays representative."""
    cols = [c for c in df.columns if c != "date"]
    if not max_channels or len(cols) <= max_channels:
        return df
    rest = [c for c in cols if c != target]
    step = len(rest) / max(1, max_channels - 1)
    keep = [rest[int(i * step)] for i in range(max_channels - 1)] if max_channels > 1 else []
    return df[["date"] + keep + [target]]


def load_raw(cfg) -> tuple[pd.DataFrame, str]:
    """Dispatch on ``cfg.data.dataset``."""
    ds = cfg.data.dataset
    if ds in _ETT_FILES:
        df, target = load_ett(ds, cfg.data.root)
    elif ds == "finance":
        df, target = load_finance(cfg.data.tickers, cfg.data.start, cfg.data.end,
                                  cfg.data.root, target=None)
    elif ds in _LSTNET:
        df, target = load_lstnet(ds, cfg.data.root)
    else:
        raise ValueError(f"unknown dataset '{ds}'")
    return _cap_channels(df, target, cfg.data.max_channels), target
