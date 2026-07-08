# Supervisor Demo Script — Pipeline & Data Walkthrough

Total time: ~15 minutes of talking, ~1 minute of live compute.
Everything below was re-verified end-to-end on 2026-07-06 (full compare pipeline: 51 s).

---

## 0. Before she arrives (5 min)

```bash
cd ~/Desktop/Thesis
conda activate fedtsu
```

- Bump the terminal font size up.
- Pre-flight once so there are no surprises (takes ~1 min, overwrite is fine):
  ```bash
  python -m fedtsu.experiments.run_compare --set model.name=patchtst data.dataset=finance \
      federated.num_clients=5 federated.rounds=15 federated.partition=by_segment \
      unlearn.forget_client=0 tag=preflight
  ```
- Have open in the editor, in tab order:
  1. `fedtsu/data/loaders.py`
  2. `fedtsu/data/windows.py`
  3. `fedtsu/data/partition.py`
  4. `results/main_finance_patchtst_compare/finance_patchtst_table.txt`

---

## 1. Frame the problem (1 min, no screen)

Say:

> "The setting is federated forecasting: several institutions jointly train a
> transformer forecaster — PatchTST — without sharing raw data. Now one client
> revokes their data (GDPR, or a data contract ends). The question my thesis
> answers: how do we remove that client's influence from the already-trained
> global model **without retraining from scratch**, and how do we **prove** the
> influence is gone? Today I'll show the pipeline that builds the data, trains
> the federated model, unlearns one client, and produces the comparison table."

---

## 2. How the data set is built (5 min — this is what she asked about)

Walk the four stages, pointing at each file. One sentence each:

**Stage 1 — raw series** (`fedtsu/data/loaders.py`)
> "Raw data comes from two sources: the ETT electricity-transformer benchmark,
> auto-downloaded, and a finance set I pull via yfinance — S&P 500, NASDAQ and
> EUR/USD, daily, 2015–2023. Both are cached as plain CSVs so runs are
> reproducible and offline."

Show the cache:
```bash
ls data_cache/
head -3 data_cache/finance_GSPC_IXIC_EURUSDX_2015-01-01_2023-12-31.csv
```

**Stage 2 — windows** (`fedtsu/data/windows.py`, class `ForecastWindows`)
> "The CSV becomes supervised samples: a chronological 70/10/20 train/val/test
> split — never shuffled, so there's no look-ahead leakage — standardization
> fitted on train only, then a sliding window turns the series into samples:
> 96 past days in, 24 future days out."

Make it concrete, live (copy-paste ready):
```bash
python -c "
from fedtsu.utils.config import Config
from fedtsu.data.factory import build_loaders
cfg = Config().override(['data.dataset=finance','federated.enabled=true','federated.partition=by_segment'])
loaders, meta = build_loaders(cfg)
ds = meta['datasets']['train']
x, y, xt, yt = ds[0]
print('train windows:', len(ds))
print('one sample: input', tuple(x.shape), '-> target', tuple(y.shape))
"
```
Output: `1523 windows`, `input (96, 3) -> target (72, 3)`.
(If she asks why the target is 72 not 24: tslib decoder convention — 48 steps of
overlap context + the 24-step forecast horizon; only the last 24 are scored.)

**Stage 3 — clients** (`fedtsu/data/partition.py`, `partition_clients`)
> "For the federated setting the 1523 windows are split across 5 simulated
> clients. The key design choice: **by_segment** — each client gets a contiguous
> block of time, so each client is a genuinely distinct data stream. I also
> support iid, but I can show that under iid even a full retrain shows no
> forgetting signal, because every client's windows are temporally redundant
> with everyone else's. by_segment is what makes forgetting measurable — and
> it's the realistic case: 'revoke MY stream'."

**Stage 4 — forget set + history store** (shown in the training log, next step)
> "When client 0 revokes, their 305 windows become the forget set, the other
> 1218 the retain set — patch-overlap aware, since windows straddling a segment
> boundary partially contain the revoked period. And crucially, during federated
> training I record every per-round, per-client model update in a **history
> store** — that's the raw material the unlearning methods consume."

---

## 3. Live run #1 — federated training builds all of that (30 s)

```bash
python -m fedtsu.experiments.run_federated --set model.name=patchtst data.dataset=finance \
    federated.num_clients=5 federated.rounds=15 federated.partition=by_segment tag=demo
```

Point at the log lines as they appear — they ARE the data story:
- `FL: 5 clients | partition=by_segment | windows=1523 | sizes={0: 305, ...}` ← stages 2+3
- `round 00 … val_mse` ← FedAvg, history recorded each round
- `forget set: |forget|=305, |retain|=1218, forget_clients=[0]` ← stage 4
- `saved global + history -> results/demo_finance_patchtst_fed` ← the artifact

```bash
ls results/demo_finance_patchtst_fed/
```

---

## 4. Live run #2 — the main pipeline (51 s)

Say: *"This one command is the whole experiment: it trains the federated model,
then applies my method and five baselines to the same trained model, and runs
the full evaluation battery on each."*

```bash
python -m fedtsu.experiments.run_compare --set model.name=patchtst data.dataset=finance \
    federated.num_clients=5 federated.rounds=15 federated.partition=by_segment \
    unlearn.forget_client=0 tag=demo
```

Narrate while it runs (~50 s):
> "Methods being compared: **retrain** — the gold standard, FedAvg from scratch
> without client 0, that's the target; **ours** — attention+Fisher attribution
> selects the ~3% of parameters where client 0's signal lives, representation
> misalignment restricted to those parameters, selective synaptic dampening,
> then a few recovery rounds with the retained clients; plus gradient ascent,
> influence functions, a time-series unlearning baseline, and FedEraser.
> Evaluation: a window-level membership-inference attack, residual influence,
> forecast utility, and cost."

---

## 5. Read the table (5 min — the payoff)

```bash
cat results/demo_finance_patchtst_compare/finance_patchtst_table.txt
```

How to walk it (rows first, then the story):

1. **`original`** — the model before unlearning. MIA AUC **0.835**: an attacker
   can easily tell client 0's data was in training. That's the problem.
2. **`retrain`** — the gold standard. MIA drops to **~0.67**, forget-set MSE
   rises 0.059 → 0.099 (the model genuinely got worse on data it no longer saw).
   *This is the target; note it costs 15 full communication rounds.*
3. **`ours`** — MIA **~0.73**, forget MSE moves most of the way to the retrain
   target (0.084 vs 0.099), retain and test MSE **preserved** — at **5 rounds
   instead of 15**, i.e. a third of the communication cost.
4. **`grad_ascent`** — test MSE explodes by orders of magnitude: naive
   forgetting destroys the whole model. *This motivates why the method must be
   parameter-localized.* (Heads-up: this row's exact blow-up magnitude varies
   run to run — it's numerically chaotic. The point is that it blows up, not
   the number.)
5. **`influence_xt` / `ts_unlearn`** — cheap but wreck utility (test MSE 4–6×).
6. **`federaser`** — the honest strong baseline: similar MIA to ours but needs
   the full 15 rounds of history replay.

Key sentence:
> "Success is not MIA = 0.5 — even the retrain gold standard sits at 0.67,
> because retained clients' data is temporally correlated with the revoked
> segment. Success is **matching retrain at a fraction of the cost**, and
> that's what the table shows."

Then the robustness claim:
```bash
cat results/main_finance_patchtst_seeds/seed_aggregate.json | python -m json.tool | head -40
```
> "That's not one lucky seed — averaged over seeds 42/43/44: ours 0.748 ± 0.021
> vs retrain 0.701 ± 0.025, original 0.831 ± 0.008. These are the numbers in
> the manuscript."

---

## 6. If time remains (2 min, pre-computed — do NOT run live)

- **Ablations / recurrent contrast**: `ls results/ablations/` + the figures in
  `paper/` — LSTM vs transformer, patch-overlap, dependency length, domain grid.
- **Foundation model**: `ls results/chronos2_deletion/` —
  > "Same idea on Chronos-2-small with LoRA: fine-tuning on a client stream
  > makes it memorize (MIA 0.65); my deletion brings it back to ~0.5,
  > indistinguishable from never having seen it."
  (Don't run live — it needs the HF model download/cache.)
- **Everything reproduces from one script**: show `scripts/run_all.sh`.

---

## Likely questions — prepared answers

- **"Why by_segment and not iid?"** Under iid every client holds windows from
  the whole timeline, so clients are informationally redundant — even full
  retraining shows no forget signal. It would make any method look perfect and
  prove nothing. by_segment makes each client a distinct stream, which is both
  the measurable and the realistic revocation setting.
- **"Why is retrain's MIA not 0.5?"** Retained data is temporally correlated
  with the forgotten segment, so some statistical trace is inherent to the
  data, not to memorization. That's exactly why retrain — not 0.5 — is the
  correct target.
- **"What does the history store cost?"** One model-delta per client per round
  (~300k params here). It's the standard price FedEraser-style methods pay;
  ours uses it only for attribution, and I quantify storage in the paper.
- **"Only 15 rounds / 5 clients?"** Demo scale so it runs in under a minute
  live. The paper runs 20 rounds; scaling rounds/clients/seeds is the current
  work item.
- **"Is this deterministic?"** Yes — seeded; the compare table reproduces
  exactly except the divergent baselines (grad_ascent, ts_unlearn), which are
  chaotic by nature.
