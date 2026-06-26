"""Aggregate per-method evaluation into a comparison table.

Columns: forget quality (MIA AUC -> 0.5 is best; residual influence -> 0 is best),
utility on retained streams (test MSE/MAE/DA), and efficiency (comm rounds,
speed-up vs retrain). The retrain row is the gold-standard reference.
"""
from __future__ import annotations

import json
import os


COLUMNS = ["mia_auc", "residual", "test_mse", "test_mae", "test_da",
           "forget_mse", "retain_mse", "comm_rounds", "speedup", "time_s"]


