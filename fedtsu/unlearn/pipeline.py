"""The federated transformer unlearning pipeline (method, end to end).

    attribution  ->  misalignment  ->  selective dampening  ->  recovery

Attribution is computed once on the trained model and drives both the
misalignment restriction and the dampening selection, matching the method's
stated order. Each stage mutates the model in place.
"""
from __future__ import annotations

from torch.utils.data import DataLoader, Subset

from ..utils.device import get_device
from .attribution import localize
from .misalign import misalign
from .recover import recover_federated
from .ssd import apply_ssd


def _loader(train_ds, idx, batch_size, shuffle):
    return DataLoader(Subset(train_ds, idx), batch_size=batch_size,
                      shuffle=shuffle, drop_last=False)


def unlearn(model, train_ds, partition, loaders, forget_set, cfg, run_dir, *,
            history=None, device=None, log=None) -> dict:
    """Run the full method. Returns a stats dict; ``model`` is unlearned in place."""
    device = device or get_device(cfg.train.device)
    model.to(device)
    bs = cfg.train.batch_size
    forget_loader = _loader(train_ds, forget_set.forget_idx, bs, shuffle=True)
    retain_loader = _loader(train_ds, forget_set.retain_idx, bs, shuffle=True)

    # 1) localize the revoked stream's footprint
    loc = localize(model, forget_loader, retain_loader, cfg, device,
                   history=history, forget_clients=forget_set.forget_clients)
    if log:
        log.info(f"attribution: selected {loc['n_selected']:,}/{loc['n_total']:,} "
                 f"params ({100*loc['n_selected']/max(loc['n_total'],1):.2f}%)")

    # 2) misalign forget representations toward an uninformative target
    mis = misalign(model, forget_loader, retain_loader, loc, cfg, device, log=log)

    # 3) selectively dampen the most-responsible synapses
    damp = apply_ssd(model, loc["forget_importance"], loc["retain_importance"],
                     alpha=cfg.unlearn.dampen_alpha, lam=cfg.unlearn.dampen_lambda,
                     exponent=cfg.unlearn.dampen_exponent)
    if log:
        log.info(f"dampening: {damp['n_dampened']:,} weights "
                 f"({100*damp['frac_dampened']:.2f}%)")

    # 4) recover utility on retain clients only (revoked client excluded)
    recover_federated(model, train_ds, partition, loaders, forget_set.forget_clients,
                      cfg, run_dir, device=device, log=log)

    return {"attribution": {"n_selected": loc["n_selected"], "n_total": loc["n_total"]},
            "misalign": mis, "dampening": damp}
