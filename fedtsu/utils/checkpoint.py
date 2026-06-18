"""Checkpoint save/load helpers.

Frequent checkpointing is part of the MPS-stability mitigation: long federated
runs should be resumable if an op falls over. We store the model state plus
enough metadata to reconstruct provenance (config tag, round/epoch, metrics).
"""
from __future__ import annotations

import os
from typing import Any

import torch


def save_checkpoint(path: str, model: torch.nn.Module, *, meta: dict[str, Any] | None = None,
                    optimizer: torch.optim.Optimizer | None = None) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: dict[str, Any] = {"model": model.state_dict(), "meta": meta or {}}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


def load_checkpoint(path: str, model: torch.nn.Module | None = None, *,
                    map_location: str | torch.device = "cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None and "model" in payload:
        model.load_state_dict(payload["model"])
    return payload
