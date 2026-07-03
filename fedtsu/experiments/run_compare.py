"""Method-vs-baseline comparison — the Phase-4 driver.

Trains one federated model, revokes a client, runs every method through the same
evaluation harness (window-level MIA, residual influence, utility, efficiency),
and emits a comparison table with the retrain gold standard as reference.

Example:
    python -m fedtsu.experiments.run_compare --set model.name=patchtst \
        data.dataset=finance federated.num_clients=5 federated.rounds=15 \
        federated.partition=by_segment unlearn.forget_client=0
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from torch.utils.data import DataLoader

from ..data.factory import build_loaders
from ..data.partition import client_sizes, partition_clients
from ..eval.efficiency import Timer, comm_rounds, speedup
from ..eval.influence_residual import residual_influence
from ..eval.mia import window_mia
from ..eval.report import format_table, save_report
from ..eval.utility import subset_utility, utility_metrics
from ..federated.server import federated_train
from ..models.registry import build_model
from ..unlearn.forgetset import build_forget_set
from ..unlearn.methods import Ctx, run_method
from ..utils.config import Config
from ..utils.device import device_info, get_device
from ..utils.logging import get_logger
from ..utils.seed import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--methods", nargs="*", default=["retrain", "ours", "grad_ascent",
                                                    "influence_xt", "ts_unlearn", "federaser"])
    p.add_argument("--seeds", nargs="*", type=int, default=None,
                   help="run the comparison once per seed and save a mean/std aggregate")
    return p.parse_args()


def _evaluate(model, train_ds, test_ds, fs, cfg, device, target_idx):
    test = utility_metrics(model, _test_loader(test_ds, cfg), cfg, device, target_idx)
    forget = subset_utility(model, train_ds, fs.forget_idx, cfg, device, target_idx)
    retain = subset_utility(model, train_ds, fs.retain_idx, cfg, device, target_idx)
    auc = window_mia(model, train_ds, fs.forget_idx, test_ds, cfg, device,
                     max_nonmembers=len(fs.forget_idx))
    return {"test_mse": test["mse"], "test_mae": test["mae"], "test_da": test["da"],
            "forget_mse": forget["mse"], "retain_mse": retain["mse"], "mia_auc": auc}


def _test_loader(test_ds, cfg):
    return DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False)


def compare(cfg, methods, log=None):
    """Train one federated model, run every method through the eval harness, and
    return {method: metrics}. Reusable by ablations / the full experiment matrix."""
    log = log or get_logger()
    set_seed(cfg.seed)
    device = get_device(cfg.train.device)

    loaders, meta = build_loaders(cfg)
    train_ds, test_ds = meta["datasets"]["train"], meta["datasets"]["test"]
    tgt = meta["target_idx"]
    partition = partition_clients(len(train_ds), cfg.federated, seed=cfg.seed)
    log.info(f"FL clients sizes={client_sizes(partition)}")

    run_dir = os.path.join(cfg.out_dir, f"{cfg.tag}_{cfg.data.dataset}_{cfg.model.name}_compare")
    os.makedirs(run_dir, exist_ok=True)

    set_seed(cfg.seed)
    global_model = build_model(cfg, meta["n_channels"])
    global_model, hist = federated_train(global_model, train_ds, partition, loaders,
                                          cfg, run_dir, device=device, log=log)
    fs = build_forget_set(train_ds, partition, cfg.unlearn)
    log.info(f"{fs}")

    build_fn = lambda: build_model(cfg, meta["n_channels"])
    ctx = Ctx(model=global_model, build_fn=build_fn, train_ds=train_ds, partition=partition,
              loaders=loaders, forget_set=fs, history=hist, cfg=cfg, run_dir=run_dir,
              device=device, log=log)

    results = {}
    results["original"] = _evaluate(global_model, train_ds, test_ds, fs, cfg, device, tgt)
    results["original"].update({"comm_rounds": cfg.federated.rounds, "time_s": 0.0})

    times = {}
    for name in methods:
        log.info(f"=== method: {name} ===")
        set_seed(cfg.seed)
        with Timer() as t:
            m = run_method(name, ctx)
        times[name] = t.elapsed
        results[name] = _evaluate(m, train_ds, test_ds, fs, cfg, device, tgt)
        results[name].update({"comm_rounds": comm_rounds(name, cfg), "time_s": t.elapsed})
        log.info(f"{name}: mia={results[name]['mia_auc']:.3f} "
                 f"test_mse={results[name]['test_mse']:.4f} "
                 f"forget_mse={results[name]['forget_mse']:.4f} ({t.elapsed:.1f}s)")

    # residual influence + speed-up relative to retrain
    if "retrain" in results:
        ref_forget = results["retrain"]["forget_mse"]
        ref_time = times.get("retrain", 0.0)
        for name, r in results.items():
            r["residual"] = residual_influence(r["forget_mse"], ref_forget)
            if name in times and ref_time:
                r["speedup"] = speedup(times[name], ref_time)

    log.info("\n" + format_table(results))
    save_report(results, run_dir, tag=f"{cfg.data.dataset}_{cfg.model.name}")
    return results


def compare_seeds(cfg, methods, seeds, log=None):
    """Run ``compare`` once per seed and aggregate to mean/std per method+metric —
    the seed-averaged numbers the paper should report instead of single-seed runs."""
    log = log or get_logger()
    per_seed = {}
    for s in seeds:
        log.info(f"=== seed {s} ===")
        per_seed[s] = compare(cfg.override([f"seed={s}", f"tag={cfg.tag}_s{s}"]), methods, log)

    shared = sorted(set.intersection(*(set(r) for r in per_seed.values())))
    mean, std = {}, {}
    for m in shared:
        metrics = {k for r in per_seed.values() for k, v in r[m].items()
                   if isinstance(v, (int, float))}
        mean[m], std[m] = {}, {}
        for k in sorted(metrics):
            vals = np.array([per_seed[s][m].get(k, np.nan) for s in seeds], dtype=np.float64)
            mean[m][k] = float(np.nanmean(vals))
            std[m][k] = float(np.nanstd(vals))

    out_dir = os.path.join(cfg.out_dir, f"{cfg.tag}_{cfg.data.dataset}_{cfg.model.name}_seeds")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "seed_aggregate.json"), "w") as f:
        json.dump({"seeds": list(seeds), "mean": mean, "std": std}, f, indent=2)
    log.info("\n[mean over seeds]\n" + format_table(mean))
    log.info(f"seed aggregate ({len(seeds)} seeds) -> {out_dir}/seed_aggregate.json")
    return {"per_seed": per_seed, "mean": mean, "std": std}


def main():
    args = parse_args()
    cfg = Config.load(args.config) if args.config else Config()
    cfg = cfg.override(["federated.enabled=true"] + (args.set or []))
    log = get_logger()
    log.info(f"device: {device_info()}")
    if args.seeds:
        return compare_seeds(cfg, args.methods, args.seeds, log)
    return compare(cfg, args.methods, log)


if __name__ == "__main__":
    main()
