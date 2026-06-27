#!/usr/bin/env bash
# Reproduce the headline results. Assumes `conda activate fedtsu` (or run via
# `conda run -n fedtsu`). Set HF_HOME for the Chronos download cache.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"
PY="python -m"

echo "== [1/5] centralized sanity (PatchTST / ETTh1) =="
$PY fedtsu.experiments.run_centralized --set model.name=patchtst data.dataset=ETTh1 train.epochs=5

echo "== [2/5] federated training + forget set (PatchTST / finance) =="
$PY fedtsu.experiments.run_federated --set model.name=patchtst data.dataset=finance \
    federated.num_clients=5 federated.rounds=20 federated.partition=by_segment

