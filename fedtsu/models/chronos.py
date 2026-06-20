"""Chronos-2 foundation model: load, LoRA-fine-tune a stream, and delete it.

This is the committed foundation-model result. Chronos-2-small is a pretrained
time-series transformer; a "stream" is fine-tuned into it as a LoRA adapter on the
attention projections (q/k/v/o), which is exactly the localized footprint the
method targets. Unlearning then runs centrally on the adapter parameters:
Fisher attribution -> SSD dampening -> retain recovery, with an optional
prediction-space misalignment toward noise.

Kept self-contained (separate from the from-scratch forecasters) because Chronos
has its own forward signature ``forward(context, future_target=...) -> .loss``.
"""
from __future__ import annotations

import numpy as np
import torch

from ..unlearn.ssd import apply_ssd

MODEL_ID = "autogluon/chronos-2-small"
LORA_TARGETS = ["q", "k", "v", "o"]


# ----------------------------------------------------------------- loading
def load_chronos_lora(model_id: str = MODEL_ID, r: int = 8, alpha: int = 16,
                      device: str = "cpu"):
    """Return (pipeline, model) with a trainable LoRA adapter on attention proj."""
    from chronos import BaseChronosPipeline
    from peft import LoraConfig

    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
    model = pipe.model
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=LORA_TARGETS,
                     lora_dropout=0.0, bias="none")
    model.add_adapter(cfg, adapter_name="stream")
    # freeze base, train only LoRA
    for n, p in model.named_parameters():
        p.requires_grad = "lora_" in n
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return pipe, model, n_train


def lora_param_names(model) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


# -------------------------------------------------------------------- data
def build_streams(series: np.ndarray, context_len: int, horizon: int,
                  forget_frac: float = 0.2, stride: int = 8):
    """Window a univariate series into (context, future) pairs split into a
    forget stream (earliest ``forget_frac`` of the timeline) and retain stream,
    plus a held-out test tail. Returns dict of stacked tensors."""
    n = len(series)
    n_train = int(n * 0.8)
    forget_end = int(n_train * forget_frac)

    def windows(lo, hi):
        ctx, fut = [], []
        for i in range(lo, hi - context_len - horizon + 1, stride):
            ctx.append(series[i:i + context_len])
            fut.append(series[i + context_len:i + context_len + horizon])
        if not ctx:
            return torch.empty(0, context_len), torch.empty(0, horizon)
        return (torch.tensor(np.array(ctx), dtype=torch.float32),
                torch.tensor(np.array(fut), dtype=torch.float32))

    fc, ff = windows(0, forget_end + context_len + horizon)
    rc, rf = windows(forget_end, n_train)
    tc, tf = windows(n_train, n)
    return {"forget": (fc, ff), "retain": (rc, rf), "test": (tc, tf)}


def _batched(ctx, fut, bs, shuffle, device):
    idx = torch.randperm(len(ctx)) if shuffle else torch.arange(len(ctx))
    for s in range(0, len(ctx), bs):
        b = idx[s:s + bs]
        yield ctx[b].to(device), fut[b].to(device)


# --------------------------------------------------------------- train/eval
def chronos_loss(model, ctx, fut):
    return model(context=ctx, future_target=fut).loss


def finetune(model, ctx, fut, *, epochs, lr, bs, device, log=None):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for ep in range(epochs):
        last = None
        for c, f in _batched(ctx, fut, bs, True, device):
            opt.zero_grad(set_to_none=True)
            loss = chronos_loss(model, c, f)
            loss.backward()
            opt.step()
            last = loss.item()
        if log:
            log.info(f"  chronos finetune epoch {ep}: loss {last:.4f}")
    return model


@torch.no_grad()
def eval_mse(model, ctx, fut, bs, device):
    """Point-forecast MSE using the median quantile."""
    model.eval()
    se = n = 0.0
    for c, f in _batched(ctx, fut, bs, False, device):
        out = model(context=c, future_target=f)
        q = out.quantile_preds                      # [B, n_quantiles, horizon]
        mid = q[:, q.shape[1] // 2, :]
        se += torch.sum((mid - f) ** 2).item()
        n += f.numel()
    return se / max(n, 1)


# --------------------------------------------------------------- unlearning
def chronos_fisher(model, ctx, fut, bs, device, max_batches):
    imp = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    nb = 0
    for i, (c, f) in enumerate(_batched(ctx, fut, bs, False, device)):
        if i >= max_batches:
            break
        model.zero_grad(set_to_none=True)
        chronos_loss(model, c, f).backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                imp[n] += p.grad.detach() ** 2
        nb += 1
    for n in imp:
        imp[n] /= max(nb, 1)
    model.zero_grad(set_to_none=True)
    return imp


def misalign_predictions(model, ctx, fut, retain_fut, *, steps, lr, device, log=None):
    """Prediction-space misalignment: push forget median forecasts toward noise
    matched to retain target stats (best-effort; LoRA params only)."""
    mu, sigma = retain_fut.mean().to(device), retain_fut.std().to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    done = 0
    bs = min(32, len(ctx))
    while done < steps:
        for c, f in _batched(ctx, fut, bs, True, device):
            if done >= steps:
                break
            opt.zero_grad(set_to_none=True)
            out = model(context=c, future_target=f)
            mid = out.quantile_preds[:, out.quantile_preds.shape[1] // 2, :]
            target = mu + sigma * torch.randn_like(mid)
            ((mid - target) ** 2).mean().backward()
            opt.step()
            done += 1
    if log:
        log.info(f"  chronos misalign: {done} steps")


def chronos_unlearn(model, streams, cfg, device, log=None):
    """Centralized deletion of the forget stream from the (LoRA-adapted) model:
    Fisher attribution -> misalignment -> SSD dampening -> retain recovery."""
    fc, ff = streams["forget"]
    rc, rf = streams["retain"]
    bs = cfg.train.batch_size
    mb = cfg.unlearn.fisher_batches

    fimp = chronos_fisher(model, fc, ff, bs, device, mb)
    rimp = chronos_fisher(model, rc, rf, bs, device, mb)
    if log:
        log.info(f"  chronos attribution over {sum(v.numel() for v in fimp.values()):,} LoRA params")

    misalign_predictions(model, fc, ff, rf, steps=cfg.unlearn.misalign_steps,
                         lr=cfg.unlearn.misalign_lr, device=device, log=log)

    damp = apply_ssd(model, fimp, rimp, alpha=cfg.unlearn.dampen_alpha,
                     lam=cfg.unlearn.dampen_lambda, exponent=cfg.unlearn.dampen_exponent)
    if log:
        log.info(f"  chronos dampened {damp['n_dampened']:,} LoRA weights")

    finetune(model, rc, rf, epochs=cfg.unlearn.recover_epochs,
             lr=cfg.train.lr, bs=bs, device=device, log=log)
    return {"dampening": damp}
