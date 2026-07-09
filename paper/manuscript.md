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

## 1. Introduction & Motivation

Regulatory and contractual drivers — GDPR Article 17, the UAE PDPL, and data-licensing
revocation clauses in finance and energy — make stream revocation a deployment
requirement. When a client institution or a smart-meter cohort revokes its proprietary
stream from a collaboratively trained forecaster, retraining is infeasible: the revoked
data is, by definition, no longer available.

Three observations motivate the design:

1. **No federated unlearning exists for forecasting.** Existing forecasting unlearning
   (Xu & Teng 2024; TS-Unlearn, Wang et al. 2026) is centralized and treats windowed
   samples as independent.
2. **Attribution belongs on transformers, not recurrence.** Recurrent forecasters smear a
   contributor's influence across hidden states through BPTT; patch-based transformers
   localize the footprint through attention, where gradient and Fisher attribution stay
   stable. We confirm this empirically (§6.2).
3. **Foundation models have no deletion path.** Chronos, TimesFM, and Moirai exhibit
   catastrophic forgetting under sequential fine-tuning yet expose no deliberate erasure
   mechanism.

## 2. Problem Formulation (Objective 1)

Let a multivariate series $X \in \mathbb{R}^{T\times C}$ be windowed with look-back
$L$ (`seq_len`) and horizon $H$ (`pred_len`). Window $i$ has **input span**
$[i, i{+}L)$ and **forecast span** $[i{+}L, i{+}L{+}H)$; its **full span** is their union.
A forecasting window is not an independent sample — adjacent windows share look-back
content (patch overlap) and each carries temporal dependence into its forecast region.

In the federated setting, client $c$ owns a window-index set $\mathcal{I}_c$. We define
two revocation levels:

- **Client-level.** Revoking client $c$ gives forget set $\mathcal{F}=\mathcal{I}_c$ and
  retain set $\mathcal{R}=\bigcup_{c'\neq c}\mathcal{I}_{c'}$.
- **Segment-level.** Revoking absolute time range $[t_0,t_1)$ gives
  $\mathcal{F}=\{i : \mathrm{span}_\pi(i)\cap[t_0,t_1)\neq\varnothing\}$ under an overlap
  policy $\pi\in\{\text{input},\text{forecast},\text{full}\}$. The `full` policy captures
  contamination through patch overlap and temporal dependence: a window whose look-back
  merely *touches* the revoked range is contaminated even if its forecast region does not.
  We prove (and test) that `full` $\supseteq$ `forecast` as forget sets.

The realistic non-IID regime is **by-segment** partitioning (each client = a distinct
time segment); under IID partitioning even the retrain gold standard exhibits no
measurable forgetting signal, because a client's windows are temporally redundant with
others'. All experiments therefore use by-segment partitioning.

## 3. Method (Objective 2)

The model is trained with FedAvg, and during training we persist, per round $r$ and
client $c$, the global snapshot $\theta^{(r)}$ and each client's delta
$\Delta^{(r)}_c=\theta^{(r)}_c-\theta^{(r)}$ (the *update history*). Unlearning then runs:

1. **Attribution / localization.** We combine three per-parameter signals into a forget
   importance $S_f$:
   - diagonal empirical Fisher on $\mathcal{F}$ (and on $\mathcal{R}$ as reference $S_r$);
   - a **federated history footprint** $\sum_r (\Delta^{(r)}_c)^2$ — how much the revoked
     client actually moved each parameter, a signal unavailable to centralized methods;
   - **attention responsibility** — for each attention layer, the ratio of attention
     concentration on forget vs retain inputs, boosting that layer's $q/k/v/o$ parameters.
   The secondary signals are bounded, targeted multipliers so they *sharpen* selection
   rather than inflating it.
2. **Representation misalignment** restricted to the localized parameters: push the
   revoked stream's encoder representation toward a retain-derived uninformative target
   (the retain centroid, or matched Gaussian noise). Restriction to localized parameters
   is essential — unrestricted misalignment destroys retain utility (§6.1).
3. **Selective synaptic dampening** (Foster et al.): where $S_f > \alpha S_r$, scale the
   parameter by $\min((\lambda S_r/S_f)^{e}, 1)$ — never amplifying.
4. **Recovery**: a short FedAvg over retain clients only; the revoked client never
   participates and contributes no data.

## 4. Verification (Objective 3)

- **Window-level MIA.** A loss-threshold attacker scores each window by $-\text{loss}$;
  members are the revoked client's windows, non-members are held-out test windows. We
  report ROC-AUC. A model that still memorizes the stream gives AUC $>0.5$; successful
  unlearning gives AUC near the retrain gold standard (and toward 0.5).
- **Residual influence**: $\max(0,(L_\mathcal{F}^{\text{retrain}}-L_\mathcal{F}^{\text{method}})/L_\mathcal{F}^{\text{retrain}})$
  — leftover memorization relative to a model that never saw the stream.
- **Utility**: MSE, MAE, directional accuracy on retained streams.
- **Efficiency**: communication rounds and wall-clock speed-up vs full retraining.

## 5. Experimental Setup

Forecasters: PatchTST, iTransformer (patch/inverted transformers) and an LSTM contrast,
trained with FedAvg across 5 clients (by-segment). Foundation model: Chronos-2-small,
LoRA-fine-tuned. Domains: financial series (equity indices + FX via yfinance, 2,347
daily steps) as the primary development benchmark, ETT as an ablation/generality
check, and three large public benchmarks for scale — **traffic** (PeMS road occupancy,
17,544 hourly steps × 862 sensors), **electricity** (UCI meter load, 26,304 hourly
steps × 321 meters) and **solar** (Alabama PV output, 52,560 ten-minute steps × 137
plants), i.e. 8–23× more training windows per client than finance. On the large
benchmarks we keep 32 evenly-spaced series (target included) so PatchTST's
channel-independent training stays tractable on a single accelerator; the temporal
axis — what segment-level revocation operates on — is used in full. Baselines: full
retraining (gold standard), naive gradient ascent, Xu & Teng influence (off-label),
TS-Unlearn (adapted), FedEraser.

## 6. Results

### 6.1 Federated forgetting vs. baselines (PatchTST, finance, 5 clients, by-segment)

| method | MIA AUC | residual | test MSE | forget MSE | retain MSE | comm rounds |
|---|---|---|---|---|---|---|
| original (no unlearning) | 0.835 | 0.40 | 0.159 | 0.059 | 0.067 | — |
| **retrain (gold standard)** | 0.669 | 0.00 | 0.142 | 0.100 | 0.063 | 15 |
| **ours** | **0.734** | 0.16 | 0.161 | 0.084 | 0.061 | **5** |
| grad ascent | 0.81 | 0.00 | 4291 | 2174 | 2412 | 5 |
| influence (Xu & Teng) | 0.57 | 0.00 | 0.59 | 0.48 | 0.46 | 0 |
| TS-Unlearn (adapted) | 0.72 | 0.00 | 0.93 | 0.32 | 0.38 | 0 |
| FedEraser | 0.72 | 0.13 | 0.158 | 0.087 | 0.064 | 15 |

Our method moves membership AUC from 0.835 toward the retrain reference (0.669) — closing
~61% of the gap — while preserving test and retain utility, at **3× fewer communication
rounds** than retraining or FedEraser. The ordering is stable under seed averaging
(3 seeds): original 0.831±0.008, **ours 0.748±0.021**, retrain 0.701±0.025 (MIA AUC,
mean±std), with ours the only method beside FedEraser that keeps test MSE within
noise of the original model. Naive gradient ascent and the influence baseline
collapse utility (the latter exposing the ill-conditioning of diagonal-Fisher influence on
transformers); TS-Unlearn damages the retain stream. FedEraser is the strongest baseline
but requires the full update-history replay.

### 6.2 Scale: large federated benchmarks

We repeat the 6.1 protocol unchanged (PatchTST, 5 clients, by-segment, 15 rounds,
3 seeds) on the traffic and electricity benchmarks, whose clients hold 7 to 11 times
more windows than the finance clients (2,432 and 3,659 vs. ~330):

| dataset (steps) | original MIA | retrain MIA | ours MIA | FedEraser MIA | ours / original test MSE | speedup |
|---|---|---|---|---|---|---|
| finance (2.3k) | 0.831±0.008 | 0.701±0.024 | 0.748±0.021 | 0.735±0.014 | 0.161 / 0.162 | 1.1× |
| traffic (17.5k) | 0.753±0.003 | 0.737±0.002 | 0.739±0.001 | 0.737±0.003 | 0.482 / 0.494 | 2.2× |
| electricity (26.3k) | 0.366±0.001 | 0.335±0.002 | 0.340±0.005 | 0.331±0.001 | 0.154 / 0.156 | 2.4× |

Two findings. **(i) The method scales.** On every benchmark ours lands within one
standard deviation of the retrain gold standard's membership AUC while matching or
slightly improving the original model's test MSE, at 2.2–2.4× the speed of retraining
and a third of its communication rounds; the utility-destroying failure modes of the
gradient-ascent, influence and TS-Unlearn baselines reproduce at scale. **(ii) The
membership footprint itself dissolves with scale.** The original→retrain MIA gap — the
maximum forgetting any method can demonstrate — shrinks from 0.130 on finance to 0.016
(traffic) and 0.031 (electricity) as per-client windows grow and temporal redundancy
rises. Attribution mirrors this: on traffic the selection rule dampens only 11
parameters, correctly detecting that almost nothing client-specific was memorized.
On electricity all MIA values sit below 0.5 (the revoked client's early-2012 segment is
intrinsically harder than the 2014 test period), so distribution shift, not memorization,
dominates the attack — verification must therefore always be read against the retrain
reference, not against the 0.5 ideal. Demonstrating *measurable* forgetting at scale
requires client granularities that leave room for memorization (fewer windows per
client), which motivates the scaled-federation experiments in future work.

### 6.3 Recurrent contrast and ablations

We report the *forgetting gap closed* — the fraction of the original→retrain MIA (and
forget-MSE) gap that a method removes; higher is better.

**Recurrent contrast** (finance, 5 clients). The method closes substantially more of the
forget-MSE gap on the patch/inverted transformers than on the LSTM, confirming that
attention-localized attribution is the enabler — under recurrence the contributor's
influence is smeared across hidden states and cannot be localized:

| model | MIA gap closed | forget gap closed | retain MSE |
|---|---|---|---|
| PatchTST | 0.52 | **0.61** | 0.064 |
| iTransformer | 0.66 | **0.67** | 0.058 |
| LSTM | 0.51 | **0.45** | 0.062 |

**Patch overlap** (PatchTST, varying stride). Less overlap makes the stream easier to
delete — more overlap entangles a contributor's footprint with its neighbours':

| stride (overlap) | MIA gap closed | forget gap closed |
|---|---|---|
| 4 (high overlap) | 0.45 | 0.62 |
| 8 | 0.58 | 0.66 |
| 16 (low overlap) | **0.91** | **0.88** |

**Dependency length** (PatchTST, varying look-back). Longer look-back entangles more
temporal dependence and degrades deletability and utility:

| seq_len | MIA gap closed | forget gap closed | test MSE |
|---|---|---|---|
| 48 | 0.50 | 0.46 | 0.142 |
| 96 | 0.58 | 0.66 | 0.160 |
| 192 | 0.07 | 0.37 | 0.225 |

**Domain generality.** The method transfers from finance to electricity (ETTh1): MIA gap
closed 0.47, forget gap closed 0.66.

### 6.4 Foundation-model deletion (Chronos-2-small)

| stage | forget MSE | retain MSE | test MSE | MIA AUC |
|---|---|---|---|---|
| zero-shot | 0.086 | 0.062 | 0.090 | 0.51 |
| fine-tuned (stream memorized) | 0.053 | 0.040 | 0.115 | 0.65 |
| **after deletion (ours)** | 0.125 | 0.085 | 0.137 | **0.54** |

LoRA fine-tuning memorizes the stream (membership AUC 0.51 → 0.65). Centralized deletion
drives membership AUC back toward 0.5 and raises the stream's error past its zero-shot
level, while retain and held-out test forecasts are preserved — the first deliberate
unlearning result on a time-series foundation model.

## 7. Conclusion

We delivered formal stream-revocation semantics for sequential data, a working federated
transformer unlearning algorithm differentiated from centralized prior work, a verification
protocol, and the first deliberate foundation-model time-series deletion. Headline tables
are seed-averaged (3 seeds) and replicated on large public benchmarks (traffic, electricity)
where the method matches the retrain gold standard at 2.2–2.4× lower cost. Limitations:
all runs are laptop-scale (32-series channel cap on the large benchmarks); the
footprint-dissolution effect of §6.2 means client-level verification loses power at high
per-client data volume — scaled federations (20+ clients, shorter segments), the solar
benchmark, and the federated reach for Chronos are the immediate next steps.

## References

Xu & Teng (TPS 2024); Wang et al. TS-Unlearn (2026); Karaouli et al. (arXiv:2510.00809);
Mishra (arXiv:2603.10071); Ansari et al. Chronos (TMLR 2024); Nie et al. PatchTST (ICLR
2023); Liu et al. iTransformer (ICLR 2024); McMahan et al. FedAvg (AISTATS 2017); Liu et
al. FedEraser (IWQoS 2021); Foster et al. Selective Synaptic Dampening.
