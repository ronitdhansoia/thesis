"""LSTM forecaster — the recurrence contrast.

Kept deliberately simple. Its role in the thesis is negative: attention/Fisher
attribution is stable on patch transformers but smears across hidden states in a
recurrent net, so this model is where attribution-based unlearning is expected to
degrade. It shares the uniform forecaster signature (marks/decoder ignored).

Direct multi-horizon forecasting: encode the look-back with an LSTM, take the
last hidden state, and project to ``pred_len * C`` in one shot.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    def __init__(self, model_cfg, data_cfg, n_channels: int):
        super().__init__()
        self.pred_len = data_cfg.pred_len
        self.n_channels = n_channels
        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=model_cfg.hidden_size,
            num_layers=model_cfg.num_layers,
            batch_first=True,
            dropout=model_cfg.dropout if model_cfg.num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(model_cfg.hidden_size, data_cfg.pred_len * n_channels)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        # RevIN-style instance normalization (matches the transformers' norm trick).
        means = x_enc.mean(1, keepdim=True).detach()
        stdev = torch.sqrt(x_enc.var(1, keepdim=True, unbiased=False) + 1e-5)
        x = (x_enc - means) / stdev

        out, _ = self.lstm(x)                 # [B, seq_len, H]
        last = out[:, -1, :]                  # [B, H]
        y = self.head(last)                   # [B, pred_len*C]
        y = y.reshape(-1, self.pred_len, self.n_channels)

        # de-normalize
        y = y * stdev + means
        return y
