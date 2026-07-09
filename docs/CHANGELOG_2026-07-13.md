# Change summary, 2026-07-13 (large-dataset scale study + CS F376 report)

Everything below is currently uncommitted. Suggested commit messages follow the
repo's existing style (`area: imperative summary`). Ordered so that each commit
builds on the previous ones. Files in `results/`, `data_cache/`, `checkpoints/`
are gitignored; the experiment outputs live in
`results/newdata_rerun_2026-07-13.log`, `results/main_{traffic,electricity}_patchtst_seeds/`
and the per-seed compare dirs.

## Data layer

1. `data: add auto-downloading loaders for the LSTNet benchmarks`
   - `fedtsu/data/loaders.py`: `_LSTNET` registry (electricity 26,304h x 321,
     traffic 17,544h x 862, solar 52,560x10min x 137), `load_lstnet()` fetches
     the `.txt.gz` from the laiguokun mirror, stamps dates from documented
     start/frequency, returns LTSF layout (target `OT` last). Replaces the old
     license-gated `load_electricity` (a cached LTSF `electricity.csv` still
     wins if present).

2. `data: add deterministic channel capping (data.max_channels)`
   - `fedtsu/data/loaders.py`: `_cap_channels()` keeps N evenly spaced series,
     target always kept and last; applied in `load_raw` dispatch.
   - `fedtsu/utils/config.py`: new `DataConfig.max_channels` (default None) +
     updated dataset comment.
   - Why: PatchTST is channel-independent, so 862-channel traffic at full width
     is ~100x the compute of the finance runs on MPS; capping keeps the
     temporal axis (what segment revocation operates on) intact.

3. `tests: cover channel capping`
   - `tests/test_smoke.py`: `test_cap_channels` (shape, target-last,
     determinism, no-op cases). Suite: 16 tests green.

## Experiment configs

4. `configs: add traffic/electricity/solar PatchTST scale configs`
   - `fedtsu/configs/{traffic,electricity,solar}_patchtst.yaml`: minimal YAMLs,
     main-table protocol (5 clients, by_segment, 15 rounds, forget_client 0),
     max_channels 32, tag `main`. Can be 3 separate commits if preferred.

## Scripts

5. `scripts: add cross-dataset figure to make_figures`
   - `scripts/make_figures.py`: `fig_datasets()` renders seed-averaged MIA
     (original/ours/retrain) across all datasets with error bars ->
     `paper/figures/fig_datasets.png` (new file, commit with this).

6. `scripts: add scale_table helper`
   - `scripts/scale_table.py`: renders the markdown scale table from
     `seed_aggregate.json` files (used for manuscript section 6.2).

7. `scripts: add report figure generator`
   - `scripts/make_report_figures.py`: five report figures from cached data +
     result JSONs (datasets overview, by-segment partition map, architecture
     diagram, scale MIA bars, revocation wall-clock cost).

8. `scripts: run the large-benchmark scale study in run_all`
   - `scripts/run_all.sh`: new step [4/6] looping the three scale configs with
     `--seeds 42 43 44`; renumbered later steps.

## Manuscript + docs

9. `paper(manuscript): describe the large benchmarks in the setup`
   - `paper/manuscript.md` section 5: traffic/electricity/solar sizes, 32-series
     cap rationale, windows-per-client comparison vs finance.

10. `paper(manuscript): add section 6.2 scale study + footprint dissolution`
    - New table (3-seed aggregates: finance/traffic/electricity), the two
      findings (ours within 1 std of retrain everywhere at 2.2-2.4x speedup;
      original->retrain MIA gap shrinks 0.130 -> 0.016/0.032 as per-client
      windows grow), the below-0.5 electricity regime note, renumbered 6.3/6.4,
      updated conclusion + limitations.

11. `paper(manuscript): correct finance step count to 2,347`
    - One-line fix (was misstated as 2,263).

12. `paper(figures): add cross-dataset comparison figure`
    - `paper/figures/fig_datasets.png` (if not already committed with #5).

13. `docs: update dataset descriptions in README and METHOD`
    - `README.md`: data section lists the three new auto-downloaded benchmarks;
      headline results now note 3 seeds + the scale findings.
    - `docs/METHOD.md`: loaders line mentions electricity/traffic/solar auto-dl.

## CS F376 mid-semester report (new directory `paper/midsem_cs376/`)

14. `report: scaffold CS F376 mid-sem report from the official template`
    - `main.tex` (structure: cover, declaration, certificate, abstract,
      acknowledgements, 7 chapters, appendix), `bits_logo.png`, `tagline.jpg`
      copied from the template folder.

15. `report: add verified bibliography`
    - `references.bib`: 15 entries (ACM CSUR unlearning + MIA surveys, IEEE
      TNNLS federated unlearning survey, Xu&Teng TPS, FedEraser, SSD, SISA,
      PatchTST, iTransformer, Chronos, FedAvg, LSTNet, ...), each checked
      against publisher pages.

16. `report: fill chapters with experiment results`
    - Result tables generated from the results JSONs (finance/traffic/
      electricity 6-method tables, 3-seed scale table, ablations, Chronos),
      hyperparameter table, 6 metric equations, methodology equations
      (forget-set semantics, history store, Fisher, misalignment, SSD rule).

17. `report(figures): add generated figures`
    - `figures/`: fig_datasets_overview, fig_partition, fig_arch, fig_scale_mia,
      fig_efficiency + the four manuscript figures (comparison, ablation,
      recurrent, chronos).

18. `report: compile fixes`
    - Indicator-function glyph in the DA equation, lit-table column overflow,
      three wide tables to footnotesize (Speedup column was clipped).
    - TinyTeX packages installed on this machine for the template: multirow,
      textpos, algorithms, enumitem, cite, grfext, ieeetran.

19. `report: fill administrative fields`
    - HoD (Dr. Pranav Mothabhau Pawar), Associate Dean AUGSD
      (Prof. A. Somasundaram), Director (Prof. Souri Banerjee), ID
      2022A7TS0168U, Summer Term 2025-26 wording on cover + certificate.

20. `report: build PDF`
    - `main.pdf` (31 pages) + aux artifacts if you want them versioned
      (consider gitignoring `*.aux/*.log/*.bbl/*.blg/*.out/*.toc/*.lof/*.lot`).

## Pre-existing untracked files (from before today, commit if wanted)

21. `docs: add DEMO walkthrough` - `docs/DEMO.md`
22. `paper: add progress-report changelog` -
    `paper/progress_report_changelog.{md,tex,pdf}`

## Not committable as-is

- `results/`, `data_cache/` are gitignored (today's runs:
  `newdata_rerun_2026-07-13.log`, `main_{traffic,electricity}_patchtst_seeds/`,
  six `main_s4x_*_compare/` dirs, downloaded `.txt/.txt.gz` benchmark files).
  If you want the seed aggregates versioned, `git add -f` the two
  `seed_aggregate.json` files.
