"""Bridge to the vendored Time-Series-Library (tslib) model code.

We reuse tslib's *published* PatchTST / iTransformer architectures verbatim (so
our forecasters match the papers) but drive them with our own data layer and
federated training loop. tslib model files do absolute imports like
``from layers.Transformer_EncDec import ...``, so the repo root must be importable.

We deliberately do NOT use tslib's data_provider (it relies on the removed
``df.drop(cols, 1)`` positional-axis API and breaks on pandas >= 2).
"""
from __future__ import annotations

import importlib
import os
import sys
from types import SimpleNamespace

_VENDOR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "vendor", "Time-Series-Library")
)


def _ensure_path() -> None:
    if not os.path.isdir(_VENDOR):
        raise FileNotFoundError(
            f"tslib not found at {_VENDOR}. Run scripts/setup_vendor.sh to clone it."
        )
    if _VENDOR not in sys.path:
        sys.path.append(_VENDOR)  # append so our own packages take precedence


