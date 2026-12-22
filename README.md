# TransitLens: Kepler exoplanet candidate finder

TransitLens classifies NASA Kepler threshold crossing events (TCEs) as planet candidates or false positives, and lets you explore each signal's light curve, its NASA label and the model's score in an interactive dashboard. It is an educational and portfolio project. **It does not discover or confirm planets.**

![Explore view](docs/explore.png)

## Problem statement

Kepler watched about 150,000 stars for dips in brightness. Its pipeline flagged periodic dips as TCEs, but most are not planets: some are eclipsing binaries or other astrophysical false positives, and some are instrument noise. Given a TCE's folded light curve, can a model separate planet candidates (PC) from astrophysical false positives (AFP) and non-transiting phenomena (NTP)?

## Why it matters

Candidate vetting used to be done by hand and by hand-built classifiers. A learned model scores thousands of signals consistently and ranks them so scientists can look at the most promising ones first. A candidate is still only a candidate: confirming a planet needs follow-up observation.

## Dataset

- **Source:** NASA Exoplanet Archive, Kepler Q1–Q17 DR24 TCE table (`q1_q17_dr24_tce`), with the `av_training_set` label from the Autovetter training set. Light curves: Kepler long-cadence photometry from MAST, downloaded with `lightkurve`.
- **Labels:** PC = planet candidate, AFP = astrophysical false positive, NTP = non-transiting phenomenon. PC means candidate, not confirmed planet. UNK records are removed.
- **Full labelled table (checked against the CSV):** 20,367 TCEs on 12,669 stars in the DR24 table; 15,737 carry a PC/AFP/NTP label (PC 3,600, AFP 9,596, NTP 2,541) on 9,865 stars.
- **What this project actually uses:** light curves were downloaded for a label-stratified sample only, so the models are trained and evaluated on **405 TCEs from 252 stars** (2.6% of the labelled TCEs): PC 70, AFP 251, NTP 84. The PC share is 17.3%, against 22.9% in the full table, so PR AUC here is not comparable to PR AUC on the full set.

## Technology

Python (pandas, NumPy, scikit-learn, PyTorch, lightkurve, matplotlib) for data and models; plain JavaScript with three.js (loaded from a CDN) for the dashboard; static JSON for deployment.

## Architecture

```mermaid
flowchart LR
  A[DR24 TCE table + av_training_set] --> B[make_labels.py]
  B --> C[split_stars.py]
  C --> D[download_lightcurves.py<br>MAST, cached per star]
  D --> E[make_views.py<br>global + local views]
  E --> F[cv_eval.py<br>5-fold CV, star-grouped]
  F --> G[results/*.csv, run_info.json, weights]
  G --> H[export_static.py]
  H --> I[dashboard/catalog/*.json]
  I --> J[Static dashboard]
```

`src/serve_dashboard.py` is a small local server that reads the same files directly. It is kept for local development; the deployed site uses only the static JSON.

## Method

**Preprocessing.** For each TCE the star's light curve is flattened with a window of 401 cadences, with the TCE's own transits masked so the flattening does not erase them. It is then folded on the TCE period. The global view is the whole orbit in 2001 bins; the local view is ±4 transit durations in 201 bins. Each bin is a median, empty bins take the view's median, and each view is shifted to median 0 and scaled so its deepest bin is −1.

**Features.** The CNN sees only the two folded views. The baselines use tabular features: period, duration and folded transit depth (`baseline`), and additionally the DR24 pipeline fits (SNR, impact parameter, stellar and planet radius, temperatures; `pipeline`). The Autovetter columns (`av_pred_class`, `av_pp_*`) are never used because they come from the process that made the labels.

**Baseline.** `HistGradientBoostingClassifier` with balanced class weights.

**CNN.** Two 1D conv branches, one per view. Each branch has three conv blocks (kernel 5, widths 12, 24, 48, with batch norm, ReLU and max-pooling) and ends in an adaptive average pool to 8 positions. The two branches are concatenated and passed through dropout 0.4, a 32-unit layer and one output logit trained with `BCEWithLogitsLoss` (class-weighted) to predict P(PC). Training uses Adam, time-reversal and noise augmentation, and early stopping on a star-grouped inner validation set. The final score is the mean of 3 seeds.

**Evaluation.** 5-fold cross-validation with `StratifiedGroupKFold`, grouped by star (`kepid`), seed 42. Folds hold 81 TCEs / 49 stars, 81 TCEs / 51 stars, 81 TCEs / 51 stars, 80 TCEs / 50 stars, 82 TCEs / 51 stars. A star is never in two folds, and every TCE is scored by models that never saw its star. Metrics pool all out-of-fold scores; intervals are 95% bootstrap intervals that resample stars. We use cross-validation, not one held-out test split, because with 405 TCEs a single test split would be too small to trust (`split_stars.py` also writes a train/val/test split of the full table, but the reported numbers do not use it).

## Results

| Model | ROC AUC (95% CI) | PR AUC (95% CI) | Precision | Recall |
|---|---|---|---|---|
| Period, duration, depth (boosted trees) | 0.893 (0.852–0.929) | 0.616 (0.502–0.739) | 0.619 | 0.743 |
| All DR24 pipeline-fit features (boosted trees) | 0.944 (0.909–0.969) | 0.740 (0.615–0.862) | 0.716 | 0.829 |
| CNN, global view only | 0.906 (0.863–0.947) | 0.677 (0.553–0.826) | 0.538 | 0.814 |
| CNN, local view only | 0.912 (0.877–0.943) | 0.626 (0.506–0.762) | 0.523 | 0.829 |
| Two-view CNN (3-seed ensemble) | 0.941 (0.912–0.964) | 0.719 (0.593–0.846) | 0.600 | 0.857 |

![ROC and precision-recall](results/roc_pr.png)

![AUC by model](results/auc_by_model.png)

- The two-view CNN reaches 0.941 ROC AUC and 0.719 PR AUC. Paired bootstrap over stars, same TCEs for every model:
  - CNN vs period, duration, depth: ΔAUC +0.048 (95% CI +0.013 to +0.085), higher
  - CNN vs all pipeline-fit features: ΔAUC -0.003 (95% CI -0.023 to +0.022), not distinguishable
  - two views vs local view only: ΔAUC +0.029 (95% CI +0.009 to +0.055), higher
  - two views vs global view only: ΔAUC +0.035 (95% CI +0.002 to +0.073), higher
- The pipeline-fit model gets the Kepler pipeline's own transit fits as inputs, which already encode a lot of vetting information. The CNN sees only the folded light curve.
- Ablation: global view alone 0.906, local view alone 0.912, both 0.941.
- Precision and recall use a 0.5 threshold on a class-weighted model, so they trade off differently from AUC. Treat PR AUC as the headline for a 17% positive class. There are 405 TCEs, so the intervals are wide.

![Most confident mistakes](results/errors.png)

The hardest cases for the CNN, as local views: the non-PC signals it scores highest and the PC it scores lowest. Some are plausible disagreements: the labels are Autovetter classifications, and some PC are eclipsing binaries.

## Dashboard

![Model page](docs/model.png)

Filter by NASA label or by model call, click a signal to fly to its star, play an illustrative transit, and pin up to three signals to overlay their local views. The panel shows the NASA DR24 label and the TransitLens score separately. The score is the model's output for the planet-candidate class, **not the probability that a planet exists**. The 3D scene is an illustration: the body is enlarged, the dip is exaggerated, and orbit distance and surface are not measured.

**Deployed app: https://transitlens-dashboard.vercel.app/** (static site on Vercel; it serves the committed `dashboard/catalog/` JSON and needs no server).

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m http.server 8090 --directory dashboard
```

Open http://127.0.0.1:8090. This serves the committed `dashboard/catalog/` JSON, so no data download is needed. `.\.venv\Scripts\python.exe src\serve_dashboard.py` is the alternative local server (needs the data below).

## Reproduce the experiments

1. Download the Kepler Q1–Q17 DR24 TCE table as CSV from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=q1_q17_dr24_tce) and save it as `data/q1_q17_dr24_tce.csv`. No API key is needed: labels come from the public TAP service and light curves from public MAST data.
2. Run, in order (seed 42 throughout; the download step is slow and resumable, and every light curve is cached in `data/lightcurves/`):

```powershell
.\.venv\Scripts\python.exe src\make_labels.py
.\.venv\Scripts\python.exe src\split_stars.py
.\.venv\Scripts\python.exe src\download_lightcurves.py --workers 6
.\.venv\Scripts\python.exe src\make_views.py
.\.venv\Scripts\python.exe src\cv_eval.py            # trains and evaluates everything, about 50 min on a CPU
.\.venv\Scripts\python.exe src\check_pipeline.py     # sanity checks: labels, no star overlap, weights load
.\.venv\Scripts\python.exe src\export_static.py      # writes dashboard/catalog/ for deployment
.\.venv\Scripts\python.exe src\report.py             # figures and this README
```

`cv_eval.py` writes `results/metrics.csv`, `results/oof_predictions.csv`, `results/run_info.json` and the CNN weights (`results/models/`, not committed). Re-running it with the same data and library versions reproduced every score exactly.

## Limitations and future work

- Labels are Autovetter classifications, not confirmations.
- Only 252 stars (405 TCEs) have light curves, so results have wide intervals and are not comparable to results on the full DR24 set. Downloading more light curves is the most useful next step.
- Cross-validation only; there is no untouched final test set.
- No hyperparameter search. The architecture and settings were fixed before looking at results.
- Intervals reflect sampling of stars, not label noise or the choice of folds.
- Flattening masks only the TCE being processed, not other planets in the same system.
- There is no live inference on new stars; the dashboard shows precomputed out-of-fold scores.
- Kepler DR24 only.

## Resume line

Built a two-view 1D CNN on 405 NASA Kepler TCEs from 252 stars that separates planet candidates from false positives, reaching 0.94 ROC AUC (0.91–0.96) in star-grouped 5-fold cross-validation, against 0.89 for a period, duration and depth baseline and 0.94 for boosted trees on all pipeline features.
