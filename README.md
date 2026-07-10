# Federated Temporal Unlearning for Transformer Forecasters

Codebase for the thesis *"Federated Temporal Unlearning for Transformer Forecasters"*
(Ronit Dhansoia, BITS Pilani Dubai). Revoking proprietary data streams from
patch-based and foundation time-series models, with verifiable forgetting under
federation.

## What this delivers
1. The first **federated unlearning framework for time-series forecasting**.
2. The first **deliberate unlearning result on a time-series foundation model** (Chronos-2).

## Method (the novel core)
Attention + Fisher **attribution** over stored client updates localizes a revoked
stream → **representation misalignment** toward an uninformative target (retain
clients only) → **selective synaptic dampening** of the most-responsible params →
brief **retain-set fine-tuning** to recover utility. No data/participation from the
revoked client.

## Models & data
- **Forecasters:** PatchTST, iTransformer (patch/attention transformers) + an LSTM
  contrast (to show attribution degrades under recurrence).
- **Foundation model:** Chronos-2-small (LoRA fine-tuning).
- **Data:** financial series (equity indices, FX via `yfinance`) as the development
  benchmark; ETT for ablations; three large public benchmarks for scale — **traffic**
  (PeMS, 17,544 hourly steps × 862 sensors), **electricity** (UCI, 26,304 hourly
  steps × 321 meters), **solar** (52,560 ten-minute steps × 137 plants) — all
  auto-downloaded on first use.

## Layout
```
fedtsu/
  utils/       device (MPS/CPU), seed, config, logging, checkpoint
  data/        loaders, windowing (patch-overlap forget masks), client partition
  models/      patchtst, itransformer, lstm, chronos (LoRA wrapper)
  federated/   server (FedAvg), client, history (per-round update store)
  unlearn/     forgetset, attribution, misalign, ssd, recover, pipeline
  unlearn/baselines/  retrain, grad_ascent, influence_xt, ts_unlearn, federaser
  eval/        mia (window-level), influence_residual, utility, efficiency, report
  experiments/ run_centralized, run_federated, run_unlearn, run_chronos, ablations
```

## Setup
```bash
conda create -y -n fedtsu python=3.11
conda activate fedtsu
pip install -r requirements.txt
pip install -e .
```

Apple-Silicon note: runs on the MPS backend with `PYTORCH_ENABLE_MPS_FALLBACK=1`
(set automatically) and a CPU fallback for unsupported ops.

## Reproduce
```bash
bash scripts/run_all.sh          # all headline results -> results/
# or individually:
python -m fedtsu.experiments.run_centralized --set model.name=patchtst data.dataset=ETTh1
python -m fedtsu.experiments.run_federated   --set model.name=patchtst data.dataset=finance federated.num_clients=5 federated.rounds=20 federated.partition=by_segment
python -m fedtsu.experiments.run_compare     --set model.name=patchtst data.dataset=finance federated.num_clients=5 federated.rounds=20 federated.partition=by_segment
python -m fedtsu.experiments.ablations       --rounds 20 --clients 5
python -m fedtsu.experiments.run_chronos     --device cpu --finetune-epochs 3
```

## Headline results (3 seeds; see `paper/manuscript.md`)
- **Federated forgetting**: our method moves window-MIA AUC 0.835 → ~0.73 (toward the
  retrain gold standard 0.67) with utility preserved, at **3× fewer communication rounds**
  than retraining/FedEraser. Naive ascent and influence baselines collapse utility.
- **Scale** (traffic 17.5k steps, electricity 26.3k): ours lands within one std of the
  retrain gold standard's MIA on every benchmark at 2.2–2.4× speedup, and the
  original→retrain membership gap itself shrinks with per-client data volume — the
  footprint-dissolution effect (manuscript §6.2).
- **Foundation model**: a LoRA stream fine-tuned into Chronos-2-small (membership AUC
  0.51→0.65) is deleted back to **AUC ≈ 0.5**, retain/test preserved — the first deliberate
  unlearning result on a time-series foundation model.

## Status — all phases complete
Built in dependency-ordered phases (plan: `~/.claude/plans/we-are-going-to-gleaming-karp.md`).
P0 foundation · P1 federated substrate + forget-set semantics · P2 unlearning core ·
P3 baselines · P4 verification suite · P5 Chronos-2 deletion · P6 ablations/contrast ·
P7 manuscript (`paper/manuscript.md`), method map (`docs/METHOD.md`). See `tests/` (all green).
