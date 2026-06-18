"""Device selection with Apple-Silicon (MPS) support and a CPU fallback.

On macOS arm64 we prefer the MPS backend. Some ops are still unimplemented on
MPS; setting ``PYTORCH_ENABLE_MPS_FALLBACK=1`` lets PyTorch silently run those
on CPU instead of crashing. We set it on import so every entry point benefits.
"""
from __future__ import annotations

import os

# Must be set before the first MPS op; safe to set unconditionally.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch


def get_device(prefer: str | None = None) -> torch.device:
    """Return the best available device.

    Args:
        prefer: force a backend ("cpu", "mps", "cuda"). When None, auto-select
            cuda > mps > cpu.
    """
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_info() -> dict:
    """Small dict describing the runtime, handy for logging run provenance."""
    dev = get_device()
    return {
        "torch": torch.__version__,
        "selected": str(dev),
        "cuda": torch.cuda.is_available(),
        "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    }
