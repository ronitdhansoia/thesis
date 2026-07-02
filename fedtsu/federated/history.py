"""Per-round, per-client update history — the linchpin of the whole method.

Attribution (Phase 2) localizes a revoked client's footprint by reading back its
stored updates; FedEraser (Phase 3) reconstructs a calibrated model from them.
Neither is possible unless we record histories *during* training, so this is
built into the federated loop from the start rather than bolted on.

Layout (disk-backed so long runs stay within memory):
    <run_dir>/history/
        meta.json                 # index: rounds, participating clients, sizes
        global_r{r}.pt            # global state at the START of round r
        delta_r{r}_c{c}.pt        # client c's (local - global) delta that round

Deltas (not full states) are stored: they are exactly what FedEraser and the
attention/Fisher attribution consume, and are cheaper.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import torch


def _detach_cpu(state: dict) -> dict:
    return {k: v.detach().to("cpu").clone() for k, v in state.items()}


def state_delta(local_state: dict, global_state: dict) -> dict:
    """Per-tensor (local - global). Non-float tensors (e.g. num_batches_tracked)
    are passed through as the local value since differencing them is meaningless."""
    delta = {}
    for k, lv in local_state.items():
        gv = global_state[k]
        if torch.is_floating_point(lv):
            delta[k] = (lv.detach().cpu() - gv.detach().cpu())
        else:
            delta[k] = lv.detach().cpu().clone()
    return delta


class History:
    def __init__(self, run_dir: str, enabled: bool = True):
        self.enabled = enabled
        self.dir = os.path.join(run_dir, "history")
        self._round_global: dict[int, dict] = {}     # cached global at round start
        self.client_rounds: dict[int, list[int]] = defaultdict(list)
        self.round_clients: dict[int, list[int]] = defaultdict(list)
        self.sizes: dict[tuple[int, int], int] = {}  # (round, client) -> n_samples
        if self.enabled:
            os.makedirs(self.dir, exist_ok=True)

    # ---------------------------------------------------------------- record
    def start_round(self, r: int, global_state: dict) -> None:
        if not self.enabled:
            return
        gs = _detach_cpu(global_state)
        # only the current round's global is needed for delta computation; keeping
        # every round in RAM would grow by a full model per round on long runs
        self._round_global = {r: gs}
        torch.save(gs, os.path.join(self.dir, f"global_r{r}.pt"))

    def record_client(self, r: int, c: int, local_state: dict, n_samples: int) -> None:
        if not self.enabled:
            return
        gs = self._round_global.get(r)
        if gs is None:
            raise RuntimeError(f"start_round({r}) must be called before recording clients")
        delta = state_delta(local_state, gs)
        torch.save(delta, os.path.join(self.dir, f"delta_r{r}_c{c}.pt"))
        self.client_rounds[c].append(r)
        self.round_clients[r].append(c)
        self.sizes[(r, c)] = n_samples

    def finalize(self, n_rounds: int) -> None:
        if not self.enabled:
            return
        meta = {
            "n_rounds": n_rounds,
            "client_rounds": {str(c): rs for c, rs in self.client_rounds.items()},
            "round_clients": {str(r): cs for r, cs in self.round_clients.items()},
            "sizes": {f"{r}_{c}": n for (r, c), n in self.sizes.items()},
        }
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    # ------------------------------------------------------------------ load
    def load_global(self, r: int, map_location="cpu") -> dict:
        return torch.load(os.path.join(self.dir, f"global_r{r}.pt"),
                          map_location=map_location, weights_only=True)

    def load_delta(self, r: int, c: int, map_location="cpu") -> dict:
        return torch.load(os.path.join(self.dir, f"delta_r{r}_c{c}.pt"),
                          map_location=map_location, weights_only=True)

    def rounds_for_client(self, c: int) -> list[int]:
        return sorted(self.client_rounds.get(c, []))

    @classmethod
    def from_dir(cls, run_dir: str) -> "History":
        """Reload an existing history (e.g. for offline attribution / FedEraser)."""
        h = cls(run_dir, enabled=True)
        with open(os.path.join(h.dir, "meta.json")) as f:
            meta = json.load(f)
        h.client_rounds = defaultdict(list, {int(c): rs for c, rs in meta["client_rounds"].items()})
        h.round_clients = defaultdict(list, {int(r): cs for r, cs in meta["round_clients"].items()})
        h.sizes = {tuple(int(x) for x in k.split("_")): n for k, n in meta["sizes"].items()}
        h.n_rounds = meta["n_rounds"]
        return h
