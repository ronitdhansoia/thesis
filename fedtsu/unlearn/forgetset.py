"""Forget-set semantics for sequential data (Objective 1: formalize revocation).

A forecasting window is not an independent sample: its look-back overlaps its
neighbours' (patch overlap) and it carries temporal dependence into its forecast
region. So "which windows must be forgotten when a stream is revoked?" is not the
trivial membership test it is for classification.

We define a window's absolute spans:
    input    span = [start,            start + seq_len)
    forecast span = [start + seq_len,  start + seq_len + pred_len)
    full     span = input ∪ forecast

and two revocation levels:
    client  : revoke an entire client; forget = that client's windows.
    segment : revoke an absolute time range; forget = every window whose span
              (under the chosen overlap policy) intersects it — this is what
              captures contamination through patch overlap / dependence.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def window_span(train_ds, idx: int, kind: str = "full") -> tuple[int, int]:
    """Absolute [start, end) span of window ``idx``."""
    start = int(train_ds.abs_index[idx])
    in_lo, in_hi = start, start + train_ds.seq_len
    fc_lo, fc_hi = in_hi, in_hi + train_ds.pred_len
    if kind == "input":
        return in_lo, in_hi
    if kind == "forecast":
        return fc_lo, fc_hi
    return in_lo, fc_hi  # full


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


@dataclass
class ForgetSet:
    level: str
    forget_idx: list[int]
    retain_idx: list[int]
    forget_clients: list[int]
    retain_clients: list[int]
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"ForgetSet(level={self.level}, |forget|={len(self.forget_idx)}, "
                f"|retain|={len(self.retain_idx)}, forget_clients={self.forget_clients})")


def make_client_forget(partition: dict[int, list[int]], forget_client: int) -> ForgetSet:
    if forget_client not in partition:
        raise ValueError(f"client {forget_client} not in partition")
    forget = sorted(partition[forget_client])
    retain = sorted(i for c, ix in partition.items() if c != forget_client for i in ix)
    retain_clients = sorted(c for c in partition if c != forget_client)
    return ForgetSet("client", forget, retain, [forget_client], retain_clients,
                     meta={"forget_client": forget_client})


