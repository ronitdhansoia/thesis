"""Phase-2 tests: Fisher attribution, SSD dampening invariants, and an
end-to-end pipeline run on a tiny synthetic federated setup. No network."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from fedtsu.data.factory import build_loaders
from fedtsu.data.partition import partition_clients
from fedtsu.data.windows import build_datasets
from fedtsu.federated.server import federated_train
from fedtsu.models.registry import build_model
from fedtsu.unlearn.attribution import fisher_diagonal, history_footprint
from fedtsu.unlearn.forgetset import build_forget_set
from fedtsu.unlearn.pipeline import unlearn
from fedtsu.unlearn.ssd import apply_ssd
from fedtsu.utils.config import Config
from fedtsu.utils.seed import set_seed


def _df(n=400, c=3):
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    cols = {f"v{i}": np.cumsum(rng.standard_normal(n)) for i in range(c - 1)}
    cols["OT"] = np.cumsum(rng.standard_normal(n))
    return pd.DataFrame({"date": dates, **cols})


def _tiny_cfg():
    return Config().override([
        "model.name=patchtst", "model.d_model=16", "model.e_layers=1",
        "model.n_heads=2", "model.d_ff=32", "data.dataset=finance",
        "data.seq_len=48", "data.label_len=24", "data.pred_len=12",
        "train.batch_size=16", "federated.enabled=true", "federated.num_clients=4",
        "federated.rounds=3", "federated.partition=by_segment", "train.local_epochs=1",
        "unlearn.fisher_batches=4", "unlearn.misalign_steps=5", "unlearn.recover_rounds=1",
    ])


def test_ssd_never_increases_magnitude():
    lin = nn.Linear(4, 4, bias=False)
    before = lin.weight.detach().clone()
    # force selection everywhere: forget importance >> retain importance
    fimp = {"weight": torch.ones(4, 4) * 10.0}
    oimp = {"weight": torch.ones(4, 4) * 1.0}
    stats = apply_ssd(lin, fimp, oimp, alpha=1.0, lam=0.1)
    after = lin.weight.detach()
    assert stats["n_dampened"] == 16
    assert torch.all(after.abs() <= before.abs() + 1e-9)   # only shrinks


def test_fisher_shapes_nonneg():
    cfg = _tiny_cfg()
    df = _df()
    train, _, _ = build_datasets(cfg, df, "OT")
    model = build_model(cfg, train.n_channels)
    from torch.utils.data import DataLoader
    loader = DataLoader(train, batch_size=16)
    imp = fisher_diagonal(model, loader, cfg, torch.device("cpu"), max_batches=3)
    pnames = {n for n, _ in model.named_parameters()}
    assert set(imp) == pnames
    for n, p in model.named_parameters():
        assert imp[n].shape == p.shape
        assert torch.all(imp[n] >= 0)            # grad^2 is non-negative


def test_history_footprint_accumulates():
    g = {"w": torch.zeros(3)}
    from fedtsu.federated.history import History

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(3))

    h = History("/tmp/_fp_test", enabled=True)
    h.start_round(0, {"w": torch.zeros(3)})
    h.record_client(0, 1, {"w": torch.tensor([1.0, 0.0, 2.0])}, 5)
    fp = history_footprint(h, [1], M())
    assert torch.allclose(fp["w"], torch.tensor([1.0, 0.0, 4.0]))   # squared deltas


def test_pipeline_runs_end_to_end(tmp_path):
    cfg = _tiny_cfg()
    set_seed(cfg.seed)
    loaders, meta = build_loaders(cfg)
    train_ds = meta["datasets"]["train"]
    part = partition_clients(len(train_ds), cfg.federated, seed=cfg.seed)
    model = build_model(cfg, meta["n_channels"])
    model, hist = federated_train(model, train_ds, part, loaders, cfg, str(tmp_path),
                                  device=torch.device("cpu"))
    before = copy.deepcopy(model.state_dict())
    fs = build_forget_set(train_ds, part, cfg.unlearn)
    stats = unlearn(model, train_ds, part, loaders, fs, cfg, str(tmp_path),
                    history=hist, device=torch.device("cpu"))
    assert set(stats) == {"attribution", "misalign", "dampening"}
    assert stats["attribution"]["n_total"] > 0
    # the model actually changed
    changed = any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert changed
