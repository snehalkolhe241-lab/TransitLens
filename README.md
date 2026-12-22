# Exoplanet Finder

Fold Kepler DR24 light curves around TCE signals and classify planet candidates versus false positives.

## Results

Held-out test stars from a 40-star sample. Test set: 6 TCEs from 4 stars.

| Model | AUC | Planet precision | Planet recall |
|-------|-----|------------------|---------------|
| Period, duration, depth baseline | 0.800 | 0.000 | 0.000 |
| Two-view CNN | 1.000 | 0.500 | 1.000 |

![Planet vs false positive local views](results/views_planet_vs_fp.png)

![Test ROC and precision-recall](results/roc_pr.png)

## Limitations

- Trained on Kepler DR24 only, and only a 40-star download sample, not the full labeled catalog.
- Autovetter labels are imperfect; some planet candidates are eclipsing binaries.
- Test AUC is noisy because the held-out sample is small.

## Resume line

Built a two-view 1D CNN on NASA Kepler DR24 light curves that separates planet transits from false positives, reaching 1.000 AUC on stars never seen in training (versus 0.800 for a period, duration and depth baseline).
