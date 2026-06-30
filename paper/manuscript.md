# Federated Temporal Unlearning for Transformer Forecasters

**Ronit Dhansoia, Dr. Elakkiya R** — BITS Pilani Dubai
*Draft for IEEE TNSE Special Issue on Federated Machine Learning and Unlearning.*

> Draft status: results in this manuscript are produced by the `fedtsu` codebase on a
> single seed and a laptop-scale configuration; final tables will report mean ± std over
> ≥5 seeds and the full client/round budget. Commands to reproduce every number are in
> `README.md` and `scripts/run_all.sh`.

## Abstract

Machine unlearning removes a specific contributor's influence from a trained model
without full retraining. It has matured for classification, generative, graph, and
federated models, but time-series forecasting remains an exception, and no method
addresses *federated* forecasting or pretrained *foundation* models. We present the
first federated unlearning framework for time-series forecasting and the first
deliberate unlearning result on a time-series foundation model (Chronos-2). We (i)
formalize stream-revocation semantics for sequential data under patch overlap and
temporal dependence at client and segment level; (ii) design an unlearning algorithm
that localizes a revoked client's footprint through attention and Fisher attribution
over stored federated update histories, misaligns its internal representation toward an
uninformative target, dampens the most-responsible parameters, and recovers utility on
retain clients only — with no participation or data from the revoked client; and (iii)
verify forgetting with a window-level membership-inference attack and residual-influence
measurement against full retraining. On federated PatchTST/iTransformer forecasters our
method closes the majority of the membership gap toward the retrain gold standard while
preserving utility at a fraction of the communication cost, and deletes a fine-tuned
stream from Chronos-2-small to membership AUC ≈ 0.5.

