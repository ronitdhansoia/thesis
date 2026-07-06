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

echo "== [3/5] method vs baselines (the main comparison table) =="
$PY fedtsu.experiments.run_compare --set model.name=patchtst data.dataset=finance \
    federated.num_clients=5 federated.rounds=20 federated.partition=by_segment unlearn.forget_client=0

echo "== [4/6] large-scale benchmarks (traffic / electricity / solar, 3 seeds) =="
for ds in traffic electricity solar; do
    $PY fedtsu.experiments.run_compare --config fedtsu/configs/${ds}_patchtst.yaml \
        --seeds 42 43 44
done

echo "== [5/6] ablations + recurrent contrast =="
$PY fedtsu.experiments.ablations --rounds 20 --clients 5

echo "== [6/6] Chronos-2 foundation-model stream deletion (committed result) =="
$PY fedtsu.experiments.run_chronos --device cpu --finetune-epochs 3

echo "All done. Tables under results/."
