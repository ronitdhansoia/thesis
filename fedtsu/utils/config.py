"""Typed experiment configuration.

A single nested dataclass tree drives every experiment. Configs can be loaded
from YAML and overridden with dotted CLI keys (e.g. ``model.name=itransformer``)
so sweeps stay reproducible and diff-able.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from typing import Any

import yaml


@dataclass
class DataConfig:
    dataset: str = "ETTh1"          # ETTh1/ETTh2/ETTm1/ETTm2 | electricity | finance
    root: str = "data_cache"
    # finance-specific
    tickers: list[str] = field(default_factory=lambda: ["^GSPC", "^IXIC", "EURUSD=X"])
    start: str = "2015-01-01"
    end: str = "2023-12-31"
    target: str = "OT"              # tslib convention for the target column
    features: str = "M"             # M (multivariate) | S (univariate) | MS
    # windowing
    seq_len: int = 96               # look-back window
    label_len: int = 48             # decoder warm-start (seq2seq models)
    pred_len: int = 24              # forecast horizon
    scale: bool = True
    train_ratio: float = 0.7
    val_ratio: float = 0.1


@dataclass
class ModelConfig:
    name: str = "patchtst"          # patchtst | itransformer | lstm | chronos
    d_model: int = 128
    n_heads: int = 8
    e_layers: int = 2
    d_layers: int = 1
    d_ff: int = 256
    dropout: float = 0.1
    # PatchTST patching
    patch_len: int = 16
    stride: int = 8
    # LSTM
    hidden_size: int = 128
    num_layers: int = 2
    # Chronos
    chronos_model_id: str = "autogluon/chronos-2-small"
    lora_r: int = 8
    lora_alpha: int = 16


@dataclass
class TrainConfig:
    epochs: int = 10
    local_epochs: int = 1           # client-local epochs per federated round
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 0.0
    patience: int = 5               # early stopping (centralized)
    device: str | None = None       # None => auto (cuda>mps>cpu)


@dataclass
class FederatedConfig:
    enabled: bool = False
    num_clients: int = 5
    rounds: int = 30
    partition: str = "iid"          # iid | by_series | by_segment
    client_frac: float = 1.0        # fraction sampled per round
    store_history: bool = True      # persist per-round per-client states (linchpin)


@dataclass
