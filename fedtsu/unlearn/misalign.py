"""Representation misalignment (method step 2).

Drives the revoked stream's internal representation toward an *uninformative*
target so the model stops encoding anything stream-specific, while the target
itself is estimated from retain clients only:

- ``retain_mean``: the centroid of retain representations. Forget reps collapse
  onto the generic retain centroid and lose their distinctiveness.
- ``gaussian``: resampled noise matched to retain mean/std (in the spirit of
  TS-Unlearn driving erased predictions toward a Gaussian).

Updates can be restricted to the localized parameters (``misalign_restrict``) so
misalignment edits only the synapses attribution flagged as responsible.

The representation tap is model-aware: the encoder output for patch/inverted
transformers, the last hidden state for the LSTM.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..engine import forward_batch


def _first(out):
    """tslib encoders / nn.LSTM return tuples; the representation is element 0."""
    return out[0] if isinstance(out, tuple) else out


def _representation_tap(model):
    """Return (module, reducer) where reducer maps the module output to [N, D]."""
    inner = getattr(model, "net", None)
    if inner is not None and hasattr(inner, "encoder"):
        return inner.encoder, lambda o: _first(o).reshape(-1, _first(o).shape[-1])
    if hasattr(model, "lstm"):
        return model.lstm, lambda o: _first(o)[:, -1, :]
    raise ValueError("no known representation tap for this model")


class _Capture:
    def __init__(self, module, reducer):
        self.reducer = reducer
        self.rep = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.rep = self.reducer(out)

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def _retain_rep_stats(model, retain_loader, cfg, device, max_batches):
    module, reducer = _representation_tap(model)
    cap = _Capture(module, reducer)
    model.eval()
    s = ssq = n = None
    for i, batch in enumerate(retain_loader):
        if i >= max_batches:
            break
        forward_batch(model, batch, cfg.data.label_len, cfg.data.pred_len, device)
        rep = cap.rep.detach()
        if s is None:
            s = rep.sum(0); ssq = (rep ** 2).sum(0); n = rep.shape[0]
        else:
            s += rep.sum(0); ssq += (rep ** 2).sum(0); n += rep.shape[0]
    cap.remove()
    if s is None:
        raise ValueError("retain loader yielded no batches; cannot estimate the misalign target")
    mean = s / max(n, 1)
    var = (ssq / max(n, 1)) - mean ** 2
    std = var.clamp_min(1e-8).sqrt()
    return mean, std


def misalign(model, forget_loader, retain_loader, localization, cfg, device, log=None):
    """Run the misalignment phase in place. Returns a small stats dict."""
    if cfg.unlearn.misalign_steps <= 0 or cfg.unlearn.misalign_weight <= 0:
        return {"steps": 0, "loss_start": float("nan"), "loss_end": float("nan")}

    module, reducer = _representation_tap(model)
    mean, std = _retain_rep_stats(model, retain_loader, cfg, device,
                                  cfg.unlearn.fisher_batches)

    selected = localization.get("selected_mask") if localization else None
    restrict = cfg.unlearn.misalign_restrict and selected is not None
    # (param, float mask) pairs built once, so the hot loop is one in-place multiply
    masked_params = ([(p, selected[n_].to(device=p.device, dtype=p.dtype))
                      for n_, p in model.named_parameters() if n_ in selected]
                     if restrict else [])

    opt = torch.optim.Adam(model.parameters(), lr=cfg.unlearn.misalign_lr)
    crit = nn.MSELoss()
    cap = _Capture(module, reducer)
    model.train()

    losses = []
    step = 0
    while step < cfg.unlearn.misalign_steps:
        made_progress = False
        for batch in forget_loader:
            if step >= cfg.unlearn.misalign_steps:
                break
            made_progress = True
            opt.zero_grad(set_to_none=True)
            forward_batch(model, batch, cfg.data.label_len, cfg.data.pred_len, device)
            rep = cap.rep
            if cfg.unlearn.misalign_target == "gaussian":
                target = mean + std * torch.randn_like(rep)
            else:  # retain_mean
                target = mean.unsqueeze(0).expand_as(rep)
            loss = cfg.unlearn.misalign_weight * crit(rep, target)
            loss.backward()
            for p, mask in masked_params:
                if p.grad is not None:
                    p.grad.mul_(mask)
            opt.step()
            losses.append(loss.item())
            step += 1
        if not made_progress:      # empty forget loader: nothing to misalign
            break
    cap.remove()
    if not losses:
        return {"steps": 0, "loss_start": float("nan"), "loss_end": float("nan")}
    if log:
        log.info(f"misalign: {step} steps | loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    return {"steps": step, "loss_start": losses[0], "loss_end": losses[-1]}
