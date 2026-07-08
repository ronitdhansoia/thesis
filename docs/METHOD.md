# Method & code map

How the pipeline maps onto the codebase, for anyone extending it.

## Data → federation → unlearning → verification

```
data/loaders.py      raw frames (ETT auto-dl, finance via yfinance, electricity/traffic/solar auto-dl)
data/windows.py      (seq_x, seq_y, seq_x_mark, seq_y_mark) + absolute-time tracking
data/partition.py    client shards (iid | by_segment)            ─┐
federated/server.py  FedAvg loop + weighted aggregation           │ trains the
federated/client.py  local update                                 │ federated model
federated/history.py per-round per-client delta store  ◀──────────┘ (the linchpin)

unlearn/forgetset.py  forget set (client | segment, patch-overlap policies)
unlearn/attribution.py  Fisher + history footprint + attention responsibility -> S_f, S_r
unlearn/misalign.py     push forget rep -> retain-derived uninformative target (restricted)
unlearn/ssd.py          selective synaptic dampening (Foster et al.)
unlearn/recover.py      retain-only FedAvg recovery (revoked client excluded)
unlearn/pipeline.py     chains the four steps
unlearn/methods.py      uniform dispatch over ours + 5 baselines
unlearn/baselines/      retrain, grad_ascent, influence_xt, ts_unlearn, federaser

eval/mia.py            window-level membership inference (AUC -> 0.5)
eval/influence_residual.py  residual influence vs retrain
eval/utility.py        MSE / MAE / directional accuracy
eval/efficiency.py     comm rounds + wall-clock speed-up
eval/report.py         comparison table

models/chronos.py      Chronos-2 + LoRA + centralized stream deletion
experiments/           run_centralized, run_federated, run_unlearn, run_compare,
                       ablations, run_chronos
```

## Key design decisions (and why)

- **Hand-rolled FedAvg, not Flower** — we need direct per-round access to client updates
  for attribution and FedEraser; the history store is built into the loop.
- **tslib models, own data layer** — tslib's data loaders use a pandas API removed in
  pandas ≥2; we reuse only the (faithful) model code and window data ourselves.
- **by-segment partitioning** — the only regime where forgetting is measurable; under IID
  even the retrain gold standard shows no forget signal.
- **Restricted misalignment** — misalignment must edit only the attribution-localized
  parameters, else it destroys retain utility (this was the single biggest tuning lesson).
- **Validated defaults** live in `UnlearnConfig` (`utils/config.py`); Chronos overrides
  live in `run_chronos.py`.

## Tuning knobs (`cfg.unlearn`)

`dampen_alpha` (selection sparsity ↑ with α), `dampen_lambda` (dampening strength, lower =
stronger), `misalign_steps` / `misalign_lr`, `misalign_restrict`, `hist_weight`,
`attn_weight`, `recover_rounds`.
