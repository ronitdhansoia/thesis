"""Uniform forecaster interface.

Every model in this project exposes the same call signature so the training,
federated and unlearning loops never branch on model type:

    y_hat = model(x_enc, x_mark_enc, x_dec, x_mark_dec)   # -> [B, pred_len, C]

``x_enc``      : [B, seq_len, C]   look-back window
``x_mark_enc`` : [B, seq_len, T]   calendar/time features for the window
``x_dec``      : [B, label_len+pred_len, C]   decoder warm-start (seq2seq models)
``x_mark_dec`` : [B, label_len+pred_len, T]
Patch/inverted transformers ignore the decoder inputs; the LSTM ignores marks.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ._tslib_bridge import load_tslib_model, make_configs


class TSLibForecaster(nn.Module):
    """Thin wrapper around a vendored tslib ``Model`` (PatchTST / iTransformer)."""

    def __init__(self, module_name: str, model_cfg, data_cfg, n_channels: int):
        super().__init__()
        self.module_name = module_name
        self.pred_len = data_cfg.pred_len
        configs = make_configs(model_cfg, data_cfg)
        configs.enc_in = configs.dec_in = configs.c_out = n_channels
        Model = load_tslib_model(module_name)
        # PatchTST takes patch_len/stride as constructor kwargs; iTransformer doesn't.
        if module_name == "PatchTST":
            self.net = Model(configs, patch_len=model_cfg.patch_len, stride=model_cfg.stride)
        else:
            self.net = Model(configs)
        self.configs = configs

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        return self.net(x_enc, x_mark_enc, x_dec, x_mark_dec)
