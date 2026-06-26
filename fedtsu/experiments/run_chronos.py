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


