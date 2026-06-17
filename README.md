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

