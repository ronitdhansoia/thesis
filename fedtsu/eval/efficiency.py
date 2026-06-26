"""Efficiency accounting: wall-clock and communication rounds.

Comm rounds are the federated cost that matters operationally: full retraining
pays the entire training schedule again, whereas our method pays only the short
recovery schedule. Wall-clock is measured directly by the comparison harness.
"""
from __future__ import annotations

import time


class Timer:
    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0


def comm_rounds(method: str, cfg) -> int:
    """Communication rounds a method incurs (0 = purely local / server-side)."""
    if method == "retrain":
        return cfg.federated.rounds
    if method == "ours":
        return cfg.unlearn.recover_rounds
    if method == "federaser":
        return getattr(cfg.federated, "rounds", 0)   # one calibration pass per round
    # grad_ascent recovers; influence/ts_unlearn are server-side fine-tunes
    if method == "grad_ascent":
        return cfg.unlearn.recover_rounds
    return 0


def speedup(method_time: float, retrain_time: float) -> float:
    return retrain_time / method_time if method_time > 0 else float("nan")
