"""Phase-4 tests: residual influence, report formatting, utility metrics, and a
window-level MIA AUC sanity check. No network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from fedtsu.data.windows import build_datasets
from fedtsu.eval.influence_residual import residual_influence
from fedtsu.eval.mia import mia_auc
from fedtsu.eval.report import format_table
from fedtsu.eval.utility import utility_metrics
from fedtsu.models.registry import build_model
from fedtsu.utils.config import Config


def test_residual_influence():
    assert residual_influence(0.10, 0.10) == 0.0          # matches retrain -> forgotten
    assert residual_influence(0.05, 0.10) == 0.5          # still memorizes (lower loss)
    assert residual_influence(0.20, 0.10) == 0.0          # worse than retrain -> clamp 0


