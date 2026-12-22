# Implementation Plan: Exoplanet Finder (Project 1, 2-hour subset)

## Overview

Build a laptop-scale Exoplanet Finder that folds Kepler light curves around DR24 threshold-crossing events and trains a two-view 1D CNN to separate planet candidates from false positives. The local CSV has the TCE physics columns, but not the Autovetter labels, and light curves are not on disk yet. In 2 hours we ship a complete pipeline on a cached star sample: labeled table, star split, folded views, period/duration/depth baseline, CNN, test AUC, plots, and a README with real numbers.

## Current facts

- Workspace CSV: `q1_q17_dr24_tce_2026.12.22_02.47.37.csv` (20,367 TCEs, 12,669 stars, 26 columns).
- Missing from that export: `av_training_set` (and the rest of the Autovetter columns). NASA TAP still serves `av_training_set` for `q1_q17_dr24_tce`.
- Light curves: not downloaded. Full MAST pull for ~12k stars will not finish in 2 hours.
- Machine: Windows laptop, Python 3.12, pandas/numpy present, no NVIDIA GPU. `sklearn`, `torch`, `lightkurve`, and `matplotlib` are not installed yet.
- Scope already chosen: 2-hour subset (labeled table + ~200-400 stars, baseline + small CNN, AUC, plots, README).

## Architecture Decisions

- Fetch labels from NASA TAP and join on `kepid` + `tce_plnt_num`. Keep `PC` / `AFP` / `NTP` only. `planet = 1` for `PC`, else `0`. Never use `av_pred_class` or `av_pp_*` as features.
- Split by `kepid` with `GroupShuffleSplit` (`random_state=42`): ~10% test stars, then ~10% of remaining stars for validation. One star never appears in two splits.
- Cache each star once under `data/lightcurves/{kepid}.npz` (time + flux). Download a stratified sample of stars, not the full catalog. Start with ~40 stars to prove the path, then grow toward 200-400 if MAST is fast enough.
- Follow the guide's preprocessing: mask transits, `flatten(window_length=401)`, fold so transit is at phase 0, global view 2,001 bins, local view 201 bins over ±4 durations, normalize median 0 and deepest point -1. `tce_duration` is hours; period and epoch are days.
- Baseline: `HistGradientBoostingClassifier` on `tce_period`, `tce_duration`, and light-curve depth only.
- Model: two small 1D conv branches (global + local) concatenated into a binary planet probability, trained with BCE on CPU. Fix seeds. Write every run's metrics to `results/metrics.csv`.
- Report AUC plus precision/recall for the planet class on test stars. Skip accuracy as the headline metric.
- Layout from the guide: `data/` (gitignored), `src/`, `notebooks/` only if needed for plots, `README.md`, `requirements.txt`.
- Out of scope for this 2-hour pass: full 12k-star download, Gradio/Streamlit demo, hyperparameter search, matching Shallue & Vanderburg 0.988 AUC, Kepler-90 scoring unless time remains after the README.

## 2-hour clock

| Window | Work |
|--------|------|
| 0:00-0:15 | Env, labels, star split, sample list |
| 0:15-0:40 | Download/cache sample light curves (start early; code the rest while this runs if needed) |
| 0:40-1:05 | Flatten, fold, bin, save views |
| 1:05-1:20 | Baseline AUC |
| 1:20-1:40 | CNN train + test AUC |
| 1:40-2:00 | Plots + README |

If MAST is slow, freeze the sample at whatever is cached by minute 40 and train on that. A smaller honest test set beats an unfinished full download.

## Task List

### Phase 1: Foundation
- [x] Task 1: Project skeleton and Python env
- [x] Task 2: Labeled TCE table
- [x] Task 3: Star split and sample list

### Checkpoint: Foundation
- [x] Labeled rows exist with `PC`/`AFP`/`NTP` only
- [x] Train/val/test star sets are disjoint
- [x] Sample star list is written and ready to download

### Phase 2: Light curves and views
- [ ] Task 4: Download and cache sample light curves
- [ ] Task 5: Folded global and local views

### Checkpoint: Views
- [ ] One known TCE produces a 2001-bin global view and a 201-bin local view
- [ ] Views cache exists for every successfully downloaded sample TCE

### Phase 3: Models and ship
- [ ] Task 6: Period, duration, depth baseline
- [ ] Task 7: Two-view CNN
- [ ] Task 8: Test metrics, plots, README

### Checkpoint: Complete
- [ ] Baseline and CNN test AUC are in `results/metrics.csv`
- [ ] README has the results table, one planet-vs-false-positive plot, and limitations
- [ ] Ready for review

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Local CSV has no labels | High | Join NASA TAP `av_training_set` on `kepid` + `tce_plnt_num` before any modeling |
| MAST download too slow for 2 hours | High | Cache per star, sample 200-400 stars, freeze the sample at minute 40 |
| Accidental leakage (`av_pp_*`, random TCE split, flatten without mask) | High | Ban Autovetter prediction columns, split by star, mask transits before flatten |
| CPU training too slow | Med | Small CNN, few epochs, train only on cached sample views |
| Tiny sample makes AUC noisy | Med | Stratify sample by label, report n_stars and n_tces next to AUC, do not claim paper-level numbers |
| Empty bins / missing quarters | Med | Skip failed stars, fill empty bins with median, log skip counts |

## Open Questions

- None blocking. Scope is the 2-hour subset. Labels will be fetched from NASA TAP because the CSV in the folder does not include them.
- Stretch, only if the README is done with time left: score Kepler-90 (KIC 11442793).
