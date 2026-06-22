"""Federated training — Phase-1 gate.

Trains a forecaster with FedAvg across simulated clients, persists the per-round
update history, and constructs the forget set so the revocation semantics are
exercised end-to-end.

Examples:
    python -m fedtsu.experiments.run_federated --set model.name=patchtst \
        data.dataset=finance federated.num_clients=5 federated.rounds=20
"""
from __future__ import annotations

import argparse
import json
import os

from ..data.factory import build_loaders
from ..data.partition import client_sizes, partition_clients
from ..engine import evaluate
from ..federated.server import federated_train
from ..models.registry import build_model
from ..unlearn.forgetset import build_forget_set
from ..utils.checkpoint import save_checkpoint
from ..utils.config import Config
from ..utils.device import device_info, get_device
from ..utils.logging import get_logger
from ..utils.seed import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--set", nargs="*", default=[])
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.load(args.config) if args.config else Config()
    cfg = cfg.override(["federated.enabled=true"] + (args.set or []))

    log = get_logger()
    set_seed(cfg.seed)
    device = get_device(cfg.train.device)
    log.info(f"device: {device_info()}")

    loaders, meta = build_loaders(cfg)
    train_ds = meta["datasets"]["train"]
    n_windows = len(train_ds)
    partition = partition_clients(n_windows, cfg.federated, seed=cfg.seed)
    log.info(f"FL: {cfg.federated.num_clients} clients | partition={cfg.federated.partition} "
             f"| windows={n_windows} | sizes={client_sizes(partition)}")

    run_dir = os.path.join(cfg.out_dir, f"{cfg.tag}_{cfg.data.dataset}_{cfg.model.name}_fed")
    os.makedirs(run_dir, exist_ok=True)

    model = build_model(cfg, meta["n_channels"])
    log.info(f"model={cfg.model.name} params={sum(p.numel() for p in model.parameters()):,}")

    model, hist = federated_train(model, train_ds, partition, loaders, cfg, run_dir,
                                  device=device, log=log)

    test = evaluate(model, loaders["test"], cfg, device)
    log.info(f"TEST  mse={test['mse']:.4f}  mae={test['mae']:.4f}")

    # exercise forget-set semantics (validates Objective 1 machinery)
    fs = build_forget_set(train_ds, partition, cfg.unlearn)
    log.info(f"forget set: {fs}")

    save_checkpoint(os.path.join(run_dir, "global.pt"), model,
                    meta={"cfg": cfg.to_dict(), "test": test,
                          "n_channels": meta["n_channels"], "partition": partition})
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({"test": test, "sizes": client_sizes(partition),
                   "forget": {"level": fs.level, "n_forget": len(fs.forget_idx),
                              "n_retain": len(fs.retain_idx),
                              "forget_clients": fs.forget_clients}}, f, indent=2)
    log.info(f"saved global + history -> {run_dir}")
    return test


if __name__ == "__main__":
    main()
