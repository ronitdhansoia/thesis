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


def load_tslib_model(module_name: str):
    """Return the ``Model`` class from ``models.<module_name>`` in tslib."""
    _ensure_path()
    mod = importlib.import_module(f"models.{module_name}")
    return mod.Model


def make_configs(model_cfg, data_cfg, *, task_name: str = "long_term_forecast") -> SimpleNamespace:
    """Build the flat ``configs`` namespace tslib models expect.

    Maps our typed ``ModelConfig`` / ``DataConfig`` onto tslib's attribute names.
    ``enc_in`` (number of input channels) is filled in by the caller once the
    dataset is known.
    """
    return SimpleNamespace(
        task_name=task_name,
        seq_len=data_cfg.seq_len,
        label_len=data_cfg.label_len,
        pred_len=data_cfg.pred_len,
        # channels — set by caller via .enc_in / .dec_in / .c_out after dataset load
        enc_in=1,
        dec_in=1,
        c_out=1,
        # transformer core
        d_model=model_cfg.d_model,
        n_heads=model_cfg.n_heads,
        e_layers=model_cfg.e_layers,
        d_layers=model_cfg.d_layers,
        d_ff=model_cfg.d_ff,
        dropout=model_cfg.dropout,
        activation="gelu",
        factor=1,
        # embeddings
        embed="timeF",
        freq="h",
        num_class=1,
    )
