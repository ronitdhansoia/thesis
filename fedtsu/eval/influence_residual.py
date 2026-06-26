"""Residual influence of the forget set, measured against the retrain reference.

A perfectly unlearned model should fit the revoked stream no better than a model
that never saw it. We quantify leftover memorization as how much *lower* a
method's forget-set error is than the gold-standard retrain's:

    residual = max(0, (L_forget(retrain) - L_forget(method)) / L_forget(retrain))

0 means the revoked stream is fit no better than by a model trained without it
(fully forgotten); large positive means the method still memorizes it.
"""
from __future__ import annotations


def residual_influence(forget_mse_method: float, forget_mse_retrain: float) -> float:
    if forget_mse_retrain <= 0:
        return float("nan")
    return max(0.0, (forget_mse_retrain - forget_mse_method) / forget_mse_retrain)
