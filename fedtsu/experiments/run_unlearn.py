"""Run the unlearning method and report pre/post forget-vs-retain utility.

Trains a federated model (or reuses one), revokes a client, runs the pipeline,
and prints the key signal: forget-set error should rise toward retain-set error
while test utility is preserved. Full verification (window-level MIA, residual
influence, retrain comparison) is Phase 4.

Example:
    python -m fedtsu.experiments.run_unlearn --set model.name=patchtst \
        data.dataset=finance federated.num_clients=5 federated.rounds=15 \
        unlearn.forget_client=0
"""
from __future__ import annotations

import argparse
import copy
import json
import os

from torch.utils.data import DataLoader, Subset

from ..data.factory import build_loaders
from ..data.partition import client_sizes, partition_clients
from ..engine import evaluate
from ..federated.server import federated_train
from ..models.registry import build_model
from ..unlearn.forgetset import build_forget_set
from ..unlearn.pipeline import unlearn
from ..utils.checkpoint import save_checkpoint
from ..utils.config import Config
from ..utils.device import device_info, get_device
from ..utils.logging import get_logger
from ..utils.seed import set_seed


def _subset_mse(model, train_ds, idx, cfg, device):
    loader = DataLoader(Subset(train_ds, idx), batch_size=cfg.train.batch_size, shuffle=False)
    return evaluate(model, loader, cfg, device)["mse"]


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
    partition = partition_clients(len(train_ds), cfg.federated, seed=cfg.seed)
    log.info(f"FL: {cfg.federated.num_clients} clients sizes={client_sizes(partition)}")

    run_dir = os.path.join(cfg.out_dir, f"{cfg.tag}_{cfg.data.dataset}_{cfg.model.name}_unlearn")
    os.makedirs(run_dir, exist_ok=True)

    # train the federated model (records history for attribution)
    model = build_model(cfg, meta["n_channels"])
    model, hist = federated_train(model, train_ds, partition, loaders, cfg, run_dir,
                                  device=device, log=log)

    fs = build_forget_set(train_ds, partition, cfg.unlearn)
    log.info(f"{fs}")

    pre = {"test": evaluate(model, loaders["test"], cfg, device)["mse"],
           "forget": _subset_mse(model, train_ds, fs.forget_idx, cfg, device),
           "retain": _subset_mse(model, train_ds, fs.retain_idx, cfg, device)}
    log.info(f"PRE   test={pre['test']:.4f} forget={pre['forget']:.4f} retain={pre['retain']:.4f}")

    stats = unlearn(model, train_ds, partition, loaders, fs, cfg, run_dir,
                    history=hist, device=device, log=log)

    post = {"test": evaluate(model, loaders["test"], cfg, device)["mse"],
            "forget": _subset_mse(model, train_ds, fs.forget_idx, cfg, device),
            "retain": _subset_mse(model, train_ds, fs.retain_idx, cfg, device)}
    log.info(f"POST  test={post['test']:.4f} forget={post['forget']:.4f} retain={post['retain']:.4f}")
    log.info(f"forget MSE change: {pre['forget']:.4f} -> {post['forget']:.4f} "
             f"({100*(post['forget']-pre['forget'])/max(pre['forget'],1e-8):+.1f}%) | "
             f"test change: {100*(post['test']-pre['test'])/max(pre['test'],1e-8):+.1f}%")

    save_checkpoint(os.path.join(run_dir, "unlearned.pt"), model,
                    meta={"cfg": cfg.to_dict(), "pre": pre, "post": post, "stats": stats})
    with open(os.path.join(run_dir, "unlearn_summary.json"), "w") as f:
        json.dump({"pre": pre, "post": post, "stats": stats}, f, indent=2)
    log.info(f"saved unlearned model -> {run_dir}")
    return {"pre": pre, "post": post}


if __name__ == "__main__":
    main()
