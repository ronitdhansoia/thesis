"""Localize a revoked stream's footprint (method step 1).

Three signals, combined into a single per-parameter forget-importance that the
SSD dampener consumes:

1. Diagonal (empirical) Fisher on the forget set — the SSD base signal:
   mean of grad(loss)^2 per parameter. Also computed on the retain set as the
   reference importance.
2. Federated update-history footprint — sum of the revoked client's squared
   per-round deltas. This is information a *centralized* method cannot see: it
   says which parameters the revoked client actually moved during training.
3. Attention responsibility — for patch/inverted transformers, how much more
   each attention layer concentrates on forget inputs than retain inputs; used
   to boost that layer's projection parameters. Empty for the LSTM, which is
   exactly why attribution is expected to degrade under recurrence.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..engine import forward_batch


def _param_names(model) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def fisher_diagonal(model, loader, cfg, device, max_batches: int | None = None) -> dict:
    """Diagonal empirical Fisher = mean over batches of grad(MSE)^2 per param.
    Faithful to SSD's ``calc_importance`` but for the forecasting MSE objective."""
    model.to(device).eval()
    imp = {n: torch.zeros_like(p, device=device) for n, p in model.named_parameters()
           if p.requires_grad}
    crit = nn.MSELoss()
    nb = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        model.zero_grad(set_to_none=True)
        y_hat, y_true = forward_batch(model, batch, cfg.data.label_len,
                                      cfg.data.pred_len, device)
        crit(y_hat, y_true).backward()
        for n, p in model.named_parameters():
            if p.grad is not None and n in imp:
                imp[n] += p.grad.detach() ** 2
        nb += 1
    for n in imp:
        imp[n] /= max(nb, 1)
    model.zero_grad(set_to_none=True)
    return imp


def history_footprint(history, forget_clients, model) -> dict:
    """Sum of squared per-round deltas of the revoked client(s) over training.

    Accumulated on CPU (where the stored deltas live) so a long history never
    round-trips through the accelerator; the caller moves the result once."""
    names = set(_param_names(model))
    fp = {n: torch.zeros(p.shape, dtype=p.dtype, device="cpu")
          for n, p in model.named_parameters() if n in names}
    if history is None:
        return fp
    for c in forget_clients:
        for r in history.rounds_for_client(c):
            delta = history.load_delta(r, c)
            for n in names:
                if n in delta and torch.is_floating_point(delta[n]):
                    fp[n] += delta[n] ** 2
    return fp


# --------------------------------------------------------------- attention
def _find_attention_layers(model):
    """Return [(name, module)] for tslib AttentionLayer modules (Q/K/V/O proj)."""
    out = []
    for name, mod in model.named_modules():
        if mod.__class__.__name__ == "AttentionLayer":
            out.append((name, mod))
    return out


def attention_responsibility(model, forget_loader, retain_loader, cfg, device) -> dict:
    """Per-parameter multiplier (>=1) boosting attention-projection params in
    layers that concentrate more on forget inputs than retain inputs.

    Concentration is the mean max-attention-weight per query (peakier attention =
    more specialized). Returns all-ones for models with no attention (LSTM)."""
    mult = {n: torch.ones_like(p) for n, p in model.named_parameters() if p.requires_grad}
    layers = _find_attention_layers(model)
    if not layers:
        return mult

    # capture attention concentration per layer via pre-hooks on the inner attention
    concentration = {name: [] for name, _ in layers}
    handles = []

    def make_hook(name):
        def hook(module, inputs):
            # AttentionLayer.forward(queries, keys, values, attn_mask, ...)
            q, k = inputs[0], inputs[1]
            B, L, _ = q.shape
            H = module.n_heads
            qh = q.view(B, L, H, -1)
            kh = k.view(B, k.shape[1], H, -1)
            scale = 1.0 / (qh.shape[-1] ** 0.5)
            scores = torch.einsum("blhe,bshe->bhls", qh, kh) * scale
            attn = torch.softmax(scores, dim=-1)
            concentration[name].append(attn.max(dim=-1).values.mean().item())
        return hook

    for name, mod in layers:
        handles.append(mod.register_forward_pre_hook(make_hook(name)))

    def run(loader):
        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= cfg.unlearn.fisher_batches:
                    break
                forward_batch(model, batch, cfg.data.label_len, cfg.data.pred_len, device)

    for name in concentration:
        concentration[name] = []
    run(forget_loader)
    forget_c = {n: (sum(v) / len(v) if v else 0.0) for n, v in concentration.items()}
    for name in concentration:
        concentration[name] = []
    run(retain_loader)
    retain_c = {n: (sum(v) / len(v) if v else 0.0) for n, v in concentration.items()}
    for h in handles:
        h.remove()

    # boost = forget/retain concentration ratio, clamped to [1, 3]
    name_to_module = dict(layers)
    for lname in name_to_module:
        ratio = forget_c[lname] / (retain_c[lname] + 1e-8)
        boost = float(max(1.0, min(3.0, ratio)))
        for pn, _ in name_to_module[lname].named_parameters():
            full = f"{lname}.{pn}"
            if full in mult:
                mult[full] = mult[full] * boost
    return mult


# ---------------------------------------------------------------- combine
def _global_max(x: dict) -> float:
    return max((t.max().item() for t in x.values() if t.numel()), default=0.0)


def localize(model, forget_loader, retain_loader, cfg, device,
             history=None, forget_clients=None) -> dict:
    """Return {forget_importance, retain_importance, selected_mask} for dampening.

    The forget signal is the Fisher forget importance, *targeted-boosted* by the
    federated history footprint and the attention responsibility. Boosts are
    bounded and applied where the secondary signals are high, so they sharpen the
    selection toward the revoked stream rather than inflating it everywhere
    (a blanket boost would make SSD dampen the whole network and destroy utility).
    """
    mb = cfg.unlearn.fisher_batches
    forget_imp = fisher_diagonal(model, forget_loader, cfg, device, max_batches=mb)
    retain_imp = fisher_diagonal(model, retain_loader, cfg, device, max_batches=mb)

    # history footprint -> per-param boost in [1, 1+hist_weight], scaled by how
    # much the revoked client moved that param (normalized to the global max).
    fp = history_footprint(history, forget_clients or [], model)
    fp = {k: v.to(device) for k, v in fp.items()}
    fp_max = _global_max(fp)
    if cfg.unlearn.hist_weight > 0 and fp_max > 0:
        forget_imp = {k: forget_imp[k] * (1.0 + cfg.unlearn.hist_weight * (fp[k] / fp_max))
                      for k in forget_imp}

    # attention responsibility -> multiplier in [1, 3] on attention-proj params.
    if cfg.unlearn.attn_weight > 0:
        mult = attention_responsibility(model, forget_loader, retain_loader, cfg, device)
        forget_imp = {k: forget_imp[k] * (mult[k] ** cfg.unlearn.attn_weight)
                      for k in forget_imp}

    # which params SSD will dampen (forget_imp > alpha * retain_imp)
    selected = {k: (forget_imp[k] > cfg.unlearn.dampen_alpha * retain_imp[k])
                for k in forget_imp}
    n_sel = int(sum(m.sum().item() for m in selected.values()))
    n_tot = int(sum(m.numel() for m in selected.values()))
    return {"forget_importance": forget_imp, "retain_importance": retain_imp,
            "selected_mask": selected, "n_selected": n_sel, "n_total": n_tot}
