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


def test_partition_disjoint_cover():
    for scheme in ["iid", "by_segment"]:
        part = partition_clients(100, _fed_cfg(4, scheme), seed=1)
        allidx = [i for ix in part.values() for i in ix]
        assert sorted(allidx) == list(range(100))     # cover
        assert len(set(allidx)) == 100                  # disjoint
        assert len(part) == 4
    # by_segment must keep contiguous, temporally ordered blocks
    seg = partition_clients(100, _fed_cfg(4, "by_segment"), seed=1)
    assert seg[0][-1] < seg[1][0] < seg[2][0] < seg[3][0]


def test_weighted_average():
    a = {"w": torch.ones(3)}
    b = {"w": torch.zeros(3)}
    out = weighted_average_states([a, b], [3.0, 1.0])
    assert torch.allclose(out["w"], torch.full((3,), 0.75))


def test_history_roundtrip(tmp_path):
    g = {"w": torch.zeros(4), "b": torch.zeros(2)}
    local = {"w": torch.arange(4.0), "b": torch.ones(2)}
    h = History(str(tmp_path), enabled=True)
    h.start_round(0, g)
    h.record_client(0, 2, local, n_samples=10)
    h.finalize(1)

    delta = state_delta(local, g)
    assert torch.allclose(delta["w"], torch.arange(4.0))
    h2 = History.from_dir(str(tmp_path))
    assert h2.rounds_for_client(2) == [0]
    assert torch.allclose(h2.load_delta(0, 2)["w"], torch.arange(4.0))
    assert h2.sizes[(0, 2)] == 10


def test_client_forget_disjoint():
    part = {0: [0, 1, 2], 1: [3, 4], 2: [5, 6, 7]}
    fs = make_client_forget(part, forget_client=1)
    assert fs.forget_idx == [3, 4]
    assert fs.retain_idx == [0, 1, 2, 5, 6, 7]
    assert fs.forget_clients == [1] and fs.retain_clients == [0, 2]


def test_segment_forget_patch_overlap():
    ds = _train_ds()
    part = partition_clients(len(ds), _fed_cfg(4, "by_segment"))
    # revoke a small absolute range in the middle of the series
    lo = int(ds.abs_index[len(ds) // 2])
    abs_range = (lo, lo + 10)

    any_fs = make_segment_forget(ds, part, abs_range, overlap="any")
    fc_fs = make_segment_forget(ds, part, abs_range, overlap="forecast")
    # 'any' (input ∪ forecast) must be a superset of 'forecast'-only: windows whose
    # look-back overlaps the revoked range but whose forecast doesn't are caught
    # only by 'any' — this is the patch-overlap / temporal-dependence contamination.
    assert set(fc_fs.forget_idx).issubset(set(any_fs.forget_idx))
    assert len(any_fs.forget_idx) >= len(fc_fs.forget_idx)
    # every forgotten window genuinely intersects the range under its policy
    for i in fc_fs.forget_idx:
        s, e = window_span(ds, i, "forecast")
        assert s < abs_range[1] and abs_range[0] < e
