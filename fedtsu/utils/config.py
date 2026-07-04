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
    dataset: str = "ETTh1"          # ETTh1/h2/m1/m2 | electricity | traffic | solar | finance
    root: str = "data_cache"
    max_channels: int | None = None  # cap #series (evenly-spaced subsample, target kept)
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
class UnlearnConfig:
    method: str = "ours"            # ours | retrain | grad_ascent | influence_xt | ts_unlearn | federaser
    forget_level: str = "client"    # client | segment
    forget_client: int = 0
    forget_segment: tuple[int, int] | None = None
    # ours — attribution
    fisher_batches: int = 32        # max batches for diagonal-Fisher estimate
    hist_weight: float = 1.0        # weight on federated update-history footprint
    attn_weight: float = 1.0        # weight on attention-responsibility boost
    # ours — SSD dampening (faithful to Foster et al.); defaults validated on
    # by_segment finance so dampening stays sparse and forget-specific.
    dampen_alpha: float = 10.0      # selection threshold: forget_imp > alpha * retain_imp
    dampen_lambda: float = 0.1      # dampening strength (lower => stronger on selected)
    dampen_exponent: float = 1.0
    # ours — representation misalignment (restricted to localized params)
    misalign_target: str = "retain_mean"   # retain_mean | gaussian
    misalign_steps: int = 200
    misalign_lr: float = 2e-3
    misalign_weight: float = 1.0
    misalign_restrict: bool = True  # only update localized params during misalign
    # ours — recovery
    recover_rounds: int = 5         # federated retain rounds (federated case)
    recover_epochs: int = 2         # local/centralized epochs


@dataclass
class EvalConfig:
    horizons: list[int] = field(default_factory=lambda: [24])
    mia_shadow_models: int = 8
    mia_window: int = 24


@dataclass
class Config:
    seed: int = 42
    out_dir: str = "results"
    ckpt_dir: str = "checkpoints"
    tag: str = "default"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    unlearn: UnlearnConfig = field(default_factory=UnlearnConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ------------------------------------------------------------------ IO
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        return _build(cls, d)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def override(self, dotted: list[str]) -> "Config":
        """Apply ``a.b.c=value`` strings (value parsed as YAML scalar)."""
        d = self.to_dict()
        for item in dotted:
            key, sep, raw = item.partition("=")
            if not sep:
                raise ValueError(f"override '{item}' is not of the form a.b.c=value")
            val = _parse_scalar(raw)
            cur = d
            parts = key.split(".")
            try:
                for p in parts[:-1]:
                    cur = cur[p]
                if parts[-1] not in cur:
                    raise KeyError(parts[-1])
            except (KeyError, TypeError):
                raise KeyError(f"unknown config key '{key}' in override '{item}'") from None
            cur[parts[-1]] = val
        return Config.from_dict(d)


def _parse_scalar(raw: str):
    """Parse a CLI override value. YAML 1.1 does not treat ``1e-3`` as a float
    (it needs ``1.0e-3``), so we coerce bare scientific-notation/numeric strings
    before falling back to YAML for everything else (bools, lists, null, ...)."""
    val = yaml.safe_load(raw)
    if isinstance(val, str):
        try:
            return int(val)
        except ValueError:
            pass
        try:
            return float(val)
        except ValueError:
            pass
    return val


def _build(klass, d: dict[str, Any]):
    """Recursively reconstruct a dataclass tree from a plain dict."""
    if not dataclasses.is_dataclass(klass):
        return d
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(klass)}
    for name, f in fields.items():
        if name not in d or d[name] is None:
            continue
        ftype = f.type
        # nested dataclass?
        nested = _nested_dataclass_type(ftype)
        if nested is not None and isinstance(d[name], dict):
            kwargs[name] = _build(nested, d[name])
        else:
            kwargs[name] = d[name]
    return klass(**kwargs)


_DATACLASS_REGISTRY = {
    "DataConfig": DataConfig,
    "ModelConfig": ModelConfig,
    "TrainConfig": TrainConfig,
    "FederatedConfig": FederatedConfig,
    "UnlearnConfig": UnlearnConfig,
    "EvalConfig": EvalConfig,
    "Config": Config,
}


def _nested_dataclass_type(ftype):
    """Map a field's (possibly string) type annotation to a dataclass, if any."""
    if isinstance(ftype, type) and dataclasses.is_dataclass(ftype):
        return ftype
    if isinstance(ftype, str):
        return _DATACLASS_REGISTRY.get(ftype)
    return None
