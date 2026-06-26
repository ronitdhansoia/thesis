"""Chronos-2 stream deletion — the committed foundation-model result.

Pipeline: load Chronos-2-small -> LoRA-fine-tune a financial stream into it
(memorizing a forget segment) -> delete that stream with the centralized method
-> verify the forget segment is forgotten (MSE up toward zero-shot, membership
AUC down) while the retain stream and held-out test are preserved.

Example:
    python -m fedtsu.experiments.run_chronos --device cpu --finetune-epochs 3
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data.loaders import load_finance
from ..models import chronos as C
from ..utils.config import Config
from ..utils.logging import get_logger
from ..utils.seed import set_seed


def _per_window_mse(model, ctx, fut, bs, device):
    import torch
    model.eval()
    out_se = []
    with torch.no_grad():
        for s in range(0, len(ctx), bs):
            c, f = ctx[s:s + bs].to(device), fut[s:s + bs].to(device)
            q = model(context=c, future_target=f).quantile_preds
            mid = q[:, q.shape[1] // 2, :]
            out_se.append(((mid - f) ** 2).mean(dim=1).cpu().numpy())
    return np.concatenate(out_se) if out_se else np.array([])


def _mia(model, streams, bs, device):
    m = _per_window_mse(model, *streams["forget"], bs, device)   # members
    n = _per_window_mse(model, *streams["test"], bs, device)     # non-members
    if len(m) == 0 or len(n) == 0:
        return float("nan")
    scores = np.concatenate([-m, -n])
    labels = np.concatenate([np.ones_like(m), np.zeros_like(n)])
    return float(roc_auc_score(labels, scores))


def _row(model, streams, bs, device):
    return {
        "forget_mse": C.eval_mse(model, *streams["forget"], bs, device),
        "retain_mse": C.eval_mse(model, *streams["retain"], bs, device),
        "test_mse": C.eval_mse(model, *streams["test"], bs, device),
        "mia_auc": _mia(model, streams, bs, device),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--finetune-epochs", type=int, default=3)
    p.add_argument("--context-len", type=int, default=256)
    p.add_argument("--set", nargs="*", default=[])
    return p.parse_args()


def main():
    args = parse_args()
    # Chronos deletion defaults validated to reach MIA AUC ~= 0.5 with retain/test
    # preserved (see thesis notes): gentle prediction-space misalign + sparse
    # dampening of LoRA params + short recovery.
    cfg = Config().override(["train.lr=1e-3", "unlearn.dampen_alpha=10",
                             "unlearn.dampen_lambda=0.2", "unlearn.misalign_steps=20",
                             "unlearn.misalign_lr=1e-3", "unlearn.recover_epochs=3",
                             "train.batch_size=32"] + (args.set or []))
    log = get_logger()
    set_seed(cfg.seed)
    dev = args.device

    # univariate financial stream (target column)
    df, target = load_finance(cfg.data.tickers, cfg.data.start, cfg.data.end, cfg.data.root)
    series = df[target].to_numpy().astype("float32")
    series = (series - series.mean()) / (series.std() + 1e-8)

    log.info("loading Chronos-2-small + LoRA ...")
    pipe, model, n_train = C.load_chronos_lora(r=cfg.model.lora_r, alpha=cfg.model.lora_alpha,
                                               device=dev)
    horizon = getattr(pipe, "model_output_patch_size", 16)
    ctx_len = min(args.context_len, getattr(pipe, "model_context_length", 256))
    log.info(f"LoRA trainable params: {n_train:,} | context={ctx_len} horizon={horizon}")

    streams = C.build_streams(series, ctx_len, horizon, forget_frac=0.25)
    bs = cfg.train.batch_size
    sizes = {k: len(v[0]) for k, v in streams.items()}
    log.info(f"stream windows: {sizes}")

    out_dir = os.path.join(cfg.out_dir, "chronos2_deletion")
    os.makedirs(out_dir, exist_ok=True)
    results = {}

    results["zeroshot"] = _row(model, streams, bs, dev)
    log.info(f"ZERO-SHOT  {results['zeroshot']}")

    # fine-tune the stream in (forget + retain) so the adapter memorizes it
    fc, ff = streams["forget"]; rc, rf = streams["retain"]
    import torch
    all_c = torch.cat([fc, rc]); all_f = torch.cat([ff, rf])
    log.info("fine-tuning stream into Chronos (LoRA) ...")
    C.finetune(model, all_c, all_f, epochs=args.finetune_epochs, lr=cfg.train.lr,
               bs=bs, device=dev, log=log)
    results["finetuned"] = _row(model, streams, bs, dev)
    log.info(f"FINETUNED  {results['finetuned']}")

    # delete the forget stream
    log.info("unlearning the forget stream ...")
    stats = C.chronos_unlearn(model, streams, cfg, dev, log=log)
    results["unlearned"] = _row(model, streams, bs, dev)
    log.info(f"UNLEARNED  {results['unlearned']}")

    with open(os.path.join(out_dir, "chronos_results.json"), "w") as f:
        json.dump({"sizes": sizes, "results": results, "stats": stats}, f, indent=2)

    z, ft, un = results["zeroshot"], results["finetuned"], results["unlearned"]
    log.info("\n=== Chronos-2 stream deletion ===")
    log.info(f"{'stage':<12}{'forget_mse':>12}{'retain_mse':>12}{'test_mse':>12}{'mia_auc':>10}")
    for name, r in results.items():
        log.info(f"{name:<12}{r['forget_mse']:>12.4f}{r['retain_mse']:>12.4f}"
                 f"{r['test_mse']:>12.4f}{r['mia_auc']:>10.3f}")
    log.info(f"forget recovered toward zero-shot: "
             f"{ft['forget_mse']:.4f} -> {un['forget_mse']:.4f} (zero-shot {z['forget_mse']:.4f})")
    return results


if __name__ == "__main__":
    main()
