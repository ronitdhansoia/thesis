"""Centralized training/eval — the Phase-0 sanity gate.

Trains one forecaster on one domain and reports test MSE/MAE. Also the gold
provenance for later unlearning comparisons.

Examples:
    python -m fedtsu.experiments.run_centralized --set model.name=patchtst data.dataset=ETTh1
    python -m fedtsu.experiments.run_centralized --config fedtsu/configs/finance_itransformer.yaml
"""
from __future__ import annotations

import argparse
import json
import os

from ..data.factory import build_loaders
from ..engine import evaluate, train
from ..models.registry import build_model
from ..utils.config import Config
from ..utils.device import device_info, get_device
from ..utils.logging import get_logger
from ..utils.seed import set_seed
from ..utils.checkpoint import save_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None, help="YAML config path")
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides a.b=c")
    p.add_argument("--epochs", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.load(args.config) if args.config else Config()
    if args.set:
        cfg = cfg.override(args.set)
    if args.epochs is not None:
        cfg = cfg.override([f"train.epochs={args.epochs}"])

    log = get_logger()
    set_seed(cfg.seed)
    device = get_device(cfg.train.device)
    log.info(f"device: {device_info()}")

    loaders, meta = build_loaders(cfg)
    log.info(f"dataset={cfg.data.dataset} model={cfg.model.name} "
             f"channels={meta['n_channels']} seq_len={cfg.data.seq_len} "
             f"pred_len={cfg.data.pred_len}")

    model = build_model(cfg, meta["n_channels"])
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"model params: {n_params:,}")

    train(model, loaders, cfg, device, log=log)
    test = evaluate(model, loaders["test"], cfg, device)
    log.info(f"TEST  mse={test['mse']:.4f}  mae={test['mae']:.4f}")

    os.makedirs(cfg.out_dir, exist_ok=True)
    tag = f"{cfg.tag}_{cfg.data.dataset}_{cfg.model.name}"
    ckpt = save_checkpoint(
        os.path.join(cfg.ckpt_dir, f"{tag}.pt"), model,
        meta={"cfg": cfg.to_dict(), "test": test, "n_channels": meta["n_channels"]},
    )
    with open(os.path.join(cfg.out_dir, f"{tag}_metrics.json"), "w") as f:
        json.dump({"test": test, "params": n_params}, f, indent=2)
    log.info(f"saved checkpoint -> {ckpt}")
    return test


if __name__ == "__main__":
    main()
