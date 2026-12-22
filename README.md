# TransitLens: Kepler exoplanet candidate finder

Fold Kepler DR24 light curves around each threshold crossing event (TCE) and classify planet candidates (PC) against astrophysical false positives and non-transiting phenomena. A local dashboard lets you fly through the signals, watch an illustrative transit, and inspect every model score.

## Results

405 TCEs on 252 Kepler stars, 70 of them PC (17%). Evaluation is 5-fold cross-validation with folds split by star, so a star never appears in both training and scoring. Every TCE gets one out-of-fold score; the metrics below pool all folds. Intervals are 95% bootstrap intervals that resample stars.

| Model | ROC AUC (95% CI) | PR AUC (95% CI) | Precision | Recall |
|---|---|---|---|---|
| Period, duration, depth (boosted trees) | 0.893 (0.852–0.929) | 0.616 (0.502–0.739) | 0.619 | 0.743 |
| All DR24 pipeline-fit features (boosted trees) | 0.944 (0.909–0.969) | 0.740 (0.615–0.862) | 0.716 | 0.829 |
| CNN, global view only | 0.906 (0.863–0.947) | 0.677 (0.553–0.826) | 0.538 | 0.814 |
| CNN, local view only | 0.912 (0.877–0.943) | 0.626 (0.506–0.762) | 0.523 | 0.829 |
| Two-view CNN (3-seed ensemble) | 0.941 (0.912–0.964) | 0.719 (0.593–0.846) | 0.600 | 0.857 |

![ROC and precision-recall](results/roc_pr.png)

![AUC by model](results/auc_by_model.png)

What the comparison shows:

- The two-view CNN reaches 0.941 AUC. Paired bootstrap over stars, same TCEs for every model:
  - CNN vs period, duration, depth: ΔAUC +0.048 (95% CI +0.013 to +0.085), higher
  - CNN vs all pipeline-fit features: ΔAUC -0.003 (95% CI -0.023 to +0.022), not distinguishable
  - two views vs local view only: ΔAUC +0.029 (95% CI +0.009 to +0.055), higher
  - two views vs global view only: ΔAUC +0.035 (95% CI +0.002 to +0.073), higher
- The pipeline-fit model gets the Kepler pipeline's own transit fits (SNR, impact parameter, stellar and planet radii) as inputs, which already encode a lot of vetting information. The CNN sees only the folded light curve.
- Ablation: the global view alone gives 0.906, the local view alone 0.912, and both together 0.941.
- Precision and recall use a 0.5 threshold on a class-weighted model, so they trade off differently from AUC. Treat PR AUC as the headline for a 17% positive class.

![Most confident mistakes](results/errors.png)

The CNN's hardest cases as local views: the non-PC signals it scores highest and the PC it scores lowest. Some are plausible disagreements: the label comes from the Autovetter classifier, and some PC are eclipsing binaries.

## Method

1. Labels: join the DR24 TCE table to NASA Exoplanet Archive `av_training_set` on `kepid` and `tce_plnt_num`. Keep PC, AFP and NTP. Planet = PC. The Autovetter prediction columns are never used.
2. Data: Kepler long-cadence light curves from MAST (lightkurve) for 252 stars drawn from a label-stratified sample (the download is bandwidth-limited and was stopped early).
3. Views: mask the transits, flatten (window 401), fold on the TCE period. Global view 2001 bins, local view 201 bins over ±4 durations, normalised to median 0 and depth −1.
4. Cross-validation: `StratifiedGroupKFold`, grouped by star, 5 folds, seed 42.
5. CNN: two conv branches with batch norm, dropout, class-weighted loss, flip and noise augmentation, early stopping on a star-grouped inner validation set, 3-seed ensemble.

## Limitations

- Labels are Autovetter classifications, not confirmations.
- 252 stars out of about 12,700 in DR24; Kepler DR24 only.
- No hyperparameter search. The architecture and settings were fixed before looking at results.
- Intervals reflect sampling of stars, not label noise or the choice of folds.

## Reproduce

```powershell
.\.venv\Scripts\python.exe src\make_labels.py
.\.venv\Scripts\python.exe src\split_stars.py
.\.venv\Scripts\python.exe src\download_lightcurves.py --workers 6   # resumable, slow
.\.venv\Scripts\python.exe src\make_views.py
.\.venv\Scripts\python.exe src\cv_eval.py
.\.venv\Scripts\python.exe src\report.py
```

## Dashboard

```powershell
.\.venv\Scripts\python.exe src\serve_dashboard.py
```

Open http://127.0.0.1:8765. Filter by label or by model call (All, Unsure, Wrong), click a signal to fly to its star and play the illustrative transit, pin up to three to overlay their local views. The Model page reproduces the table and ROC curves above from the same out-of-fold scores. The 3D transit is an illustration: the body is enlarged, the dip is exaggerated, and orbit distance and surface are not measured.

## Resume line

Built a two-view 1D CNN on 405 NASA Kepler TCEs from 252 stars that separates planet candidates from false positives, reaching 0.94 ROC AUC (0.91–0.96) in star-grouped 5-fold cross-validation, against 0.89 for a period, duration and depth baseline and 0.94 for boosted trees on all pipeline features.
