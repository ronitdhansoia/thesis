"""Representation misalignment (method step 2).

Drives the revoked stream's internal representation toward an *uninformative*
target so the model stops encoding anything stream-specific, while the target
itself is estimated from retain clients only:

- ``retain_mean``: the centroid of retain representations. Forget reps collapse
  onto the generic retain centroid and lose their distinctiveness.
- ``gaussian``: resampled noise matched to retain mean/std (in the spirit of
  TS-Unlearn driving erased predictions toward a Gaussian).

Updates can be restricted to the localized parameters (``misalign_restrict``) so
misalignment edits only the synapses attribution flagged as responsible.

The representation tap is model-aware: the encoder output for patch/inverted
transformers, the last hidden state for the LSTM.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..engine import forward_batch


def _representation_tap(model):
    """Return (module, reducer) where reducer maps the module output to [N, D]."""
    inner = getattr(model, "net", None)
    if inner is not None and hasattr(inner, "encoder"):
        enc = inner.encoder
        return enc, lambda o: (o[0] if isinstance(o, tuple) else o).reshape(
            -1, (o[0] if isinstance(o, tuple) else o).shape[-1])
    if hasattr(model, "lstm"):
        return model.lstm, lambda o: (o[0] if isinstance(o, tuple) else o)[:, -1, :]
    raise ValueError("no known representation tap for this model")


class _Capture:
    def __init__(self, module, reducer):
        self.reducer = reducer
        self.rep = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.rep = self.reducer(out)

    def remove(self):
        self.handle.remove()


