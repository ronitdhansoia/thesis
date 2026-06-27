"""Phase-1 tests: partitioning, FedAvg aggregation, history round-trip, and the
forget-set semantics (including patch-overlap behaviour). No network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from fedtsu.data.partition import partition_clients
from fedtsu.data.windows import build_datasets
from fedtsu.federated.history import History, state_delta
from fedtsu.federated.server import weighted_average_states
from fedtsu.unlearn.forgetset import (make_client_forget, make_segment_forget,
                                      window_span)
from fedtsu.utils.config import Config


def _train_ds(n=600, c=3):
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    cols = {f"v{i}": np.cumsum(rng.standard_normal(n)) for i in range(c - 1)}
    cols["OT"] = np.cumsum(rng.standard_normal(n))
    df = pd.DataFrame({"date": dates, **cols})
    cfg = Config().override(["data.seq_len=48", "data.label_len=24", "data.pred_len=12"])
    train, _, _ = build_datasets(cfg, df, "OT")
    return train


def _fed_cfg(num_clients=4, partition="iid"):
    return Config().override([f"federated.num_clients={num_clients}",
                              f"federated.partition={partition}"]).federated


