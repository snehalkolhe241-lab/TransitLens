"""Figures and README from the cross-validated results (results/oof_predictions.csv, results/metrics.csv)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_eval import NAMES

ROOT = Path(__file__).resolve().parents[1]
OOF_PATH = ROOT / "results" / "oof_predictions.csv"
METRICS_PATH = ROOT / "results" / "metrics.csv"
VIEW_DIR = ROOT / "data" / "views"
README_PATH = ROOT / "README.md"
CURVES = ROOT / "results" / "roc_pr.png"
ABLATION = ROOT / "results" / "auc_by_model.png"
ERRORS = ROOT / "results" / "errors.png"
COLORS = {"baseline": "#8a8d94", "pipeline": "#9a8fb0", "cnn_global": "#5f8294", "cnn_local": "#8aafc0", "cnn": "#c7a878"}
N_ERRORS = 4


def curves(oof):
    y = oof["planet"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for name in NAMES:
        kw = {"label": NAMES[name].split(" (")[0], "color": COLORS[name], "lw": 2.2 if name == "cnn" else 1.2}
        fpr, tpr, _ = roc_curve(y, oof[f"p_{name}"])
        prec, rec, _ = precision_recall_curve(y, oof[f"p_{name}"])
        axes[0].plot(fpr, tpr, **kw)
        axes[1].plot(rec, prec, **kw)
    axes[0].plot([0, 1], [0, 1], "--", color="#bbb", lw=0.8)
    axes[1].axhline(y.mean(), ls="--", color="#bbb", lw=0.8)
    axes[0].set(title="ROC, out-of-fold", xlabel="false positive rate", ylabel="true positive rate")
    axes[1].set(title=f"Precision-recall, out-of-fold (chance = {y.mean():.2f})", xlabel="recall", ylabel="precision")
    for ax in axes:
        ax.legend(fontsize=7, loc="lower right" if ax is axes[0] else "lower left")
    fig.tight_layout()
    fig.savefig(CURVES, dpi=130)
    plt.close(fig)


def ablation(metrics):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    m = metrics.set_index("model").loc[list(NAMES)]
    pos = np.arange(len(m))[::-1]
    ax.barh(pos, m["auc"], color=[COLORS[k] for k in m.index], height=0.6)
    ax.errorbar(m["auc"], pos, xerr=[m["auc"] - m["auc_lo"], m["auc_hi"] - m["auc"]], fmt="none", ecolor="#222", capsize=3, lw=1)
    ax.set_yticks(pos, [NAMES[k] for k in m.index], fontsize=8)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC AUC, out-of-fold (95% bootstrap interval, resampling stars)")
    fig.tight_layout()
    fig.savefig(ABLATION, dpi=130)
    plt.close(fig)


def errors(oof):
    """Highest-scoring non-PC and lowest-scoring PC of the two-view CNN, as local views."""
    fp = oof[oof["planet"] == 0].nlargest(N_ERRORS, "p_cnn")
    fn = oof[oof["planet"] == 1].nsmallest(N_ERRORS, "p_cnn")
    fig, axes = plt.subplots(2, N_ERRORS, figsize=(2.6 * N_ERRORS, 4.6), sharex=True, sharey=True, squeeze=False)
    for row, (title, frame) in enumerate((("highest-scoring non-PC", fp), ("lowest-scoring PC", fn))):
        for col in range(N_ERRORS):
            ax = axes[row, col]
            if col >= len(frame):
                ax.axis("off")
                continue
            rec = frame.iloc[col]
            loc = np.load(VIEW_DIR / f"{int(rec.kepid)}_{int(rec.tce_plnt_num)}.npz")["loc"]
            ax.plot(np.linspace(-1, 1, len(loc)), loc, lw=0.9, color="#4a6f82")
            ax.set_title(f"{title}\nKIC {int(rec.kepid)}.{int(rec.tce_plnt_num)}  score {rec.p_cnn:.2f}", fontsize=7)
    fig.supxlabel("local view (±4 transit durations)", fontsize=8)
    fig.tight_layout()
    fig.savefig(ERRORS, dpi=130)
    plt.close(fig)


def table(metrics):
    lines = ["| Model | ROC AUC (95% CI) | PR AUC (95% CI) | Precision | Recall |", "|---|---|---|---|---|"]
    for name in NAMES:
        m = metrics[metrics["model"] == name].iloc[0]
        lines.append(
            f"| {NAMES[name]} | {m.auc:.3f} ({m.auc_lo:.3f}–{m.auc_hi:.3f}) | {m.ap:.3f} ({m.ap_lo:.3f}–{m.ap_hi:.3f}) | {m.precision:.3f} | {m.recall:.3f} |"
        )
    return "\n".join(lines)


def paired_diff(oof, a, b, reps=1000, seed=42):
    """AUC(a) - AUC(b) on the same TCEs, with a 95% interval from resampling stars (paired bootstrap)."""
    y = oof["planet"].to_numpy()
    pa, pb = oof[f"p_{a}"].to_numpy(), oof[f"p_{b}"].to_numpy()
    by_star = pd.Series(np.arange(len(y))).groupby(oof["kepid"].to_numpy()).apply(np.array)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        idx = np.concatenate([by_star.iloc[i] for i in rng.choice(len(by_star), len(by_star))])
        if y[idx].min() != y[idx].max():
            diffs.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), np.percentile(diffs, [2.5, 97.5])


def compare(oof, a, b, what):
    d, (lo, hi) = paired_diff(oof, a, b)
    verdict = "higher" if lo > 0 else "lower" if hi < 0 else "not distinguishable"
    return f"{what}: ΔAUC {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}), {verdict}"


def readme(metrics, oof):
    cnn = metrics[metrics["model"] == "cnn"].iloc[0]
    base = metrics[metrics["model"] == "baseline"].iloc[0]
    pipe = metrics[metrics["model"] == "pipeline"].iloc[0]
    glob = metrics[metrics["model"] == "cnn_global"].iloc[0]
    loc = metrics[metrics["model"] == "cnn_local"].iloc[0]
    return f"""# TransitLens: Kepler exoplanet candidate finder

Fold Kepler DR24 light curves around each threshold crossing event (TCE) and classify planet candidates (PC) against astrophysical false positives and non-transiting phenomena. A local dashboard lets you fly through the signals, watch an illustrative transit, and inspect every model score.

## Results

{int(cnn.n_tce)} TCEs on {int(cnn.n_stars)} Kepler stars, {int(cnn.n_planet)} of them PC ({cnn.n_planet / cnn.n_tce:.0%}). Evaluation is 5-fold cross-validation with folds split by star, so a star never appears in both training and scoring. Every TCE gets one out-of-fold score; the metrics below pool all folds. Intervals are 95% bootstrap intervals that resample stars.

{table(metrics)}

![ROC and precision-recall](results/roc_pr.png)

![AUC by model](results/auc_by_model.png)

What the comparison shows:

- The two-view CNN reaches {cnn.auc:.3f} AUC. Paired bootstrap over stars, same TCEs for every model:
  - {compare(oof, "cnn", "baseline", "CNN vs period, duration, depth")}
  - {compare(oof, "cnn", "pipeline", "CNN vs all pipeline-fit features")}
  - {compare(oof, "cnn", "cnn_local", "two views vs local view only")}
  - {compare(oof, "cnn", "cnn_global", "two views vs global view only")}
- The pipeline-fit model gets the Kepler pipeline's own transit fits (SNR, impact parameter, stellar and planet radii) as inputs, which already encode a lot of vetting information. The CNN sees only the folded light curve.
- Ablation: the global view alone gives {glob.auc:.3f}, the local view alone {loc.auc:.3f}, and both together {cnn.auc:.3f}.
- Precision and recall use a 0.5 threshold on a class-weighted model, so they trade off differently from AUC. Treat PR AUC as the headline for a {cnn.n_planet / cnn.n_tce:.0%} positive class.

![Most confident mistakes](results/errors.png)

The CNN's hardest cases as local views: the non-PC signals it scores highest and the PC it scores lowest. Some are plausible disagreements: the label comes from the Autovetter classifier, and some PC are eclipsing binaries.

## Method

1. Labels: join the DR24 TCE table to NASA Exoplanet Archive `av_training_set` on `kepid` and `tce_plnt_num`. Keep PC, AFP and NTP. Planet = PC. The Autovetter prediction columns are never used.
2. Data: Kepler long-cadence light curves from MAST (lightkurve) for {int(cnn.n_stars)} stars drawn from a label-stratified sample (the download is bandwidth-limited and was stopped early).
3. Views: mask the transits, flatten (window 401), fold on the TCE period. Global view 2001 bins, local view 201 bins over ±4 durations, normalised to median 0 and depth −1.
4. Cross-validation: `StratifiedGroupKFold`, grouped by star, 5 folds, seed 42.
5. CNN: two conv branches with batch norm, dropout, class-weighted loss, flip and noise augmentation, early stopping on a star-grouped inner validation set, 3-seed ensemble.

## Limitations

- Labels are Autovetter classifications, not confirmations.
- {int(cnn.n_stars)} stars out of about 12,700 in DR24; Kepler DR24 only.
- No hyperparameter search. The architecture and settings were fixed before looking at results.
- Intervals reflect sampling of stars, not label noise or the choice of folds.

## Reproduce

```powershell
.\\.venv\\Scripts\\python.exe src\\make_labels.py
.\\.venv\\Scripts\\python.exe src\\split_stars.py
.\\.venv\\Scripts\\python.exe src\\download_lightcurves.py --workers 6   # resumable, slow
.\\.venv\\Scripts\\python.exe src\\make_views.py
.\\.venv\\Scripts\\python.exe src\\cv_eval.py
.\\.venv\\Scripts\\python.exe src\\report.py
```

## Dashboard

```powershell
.\\.venv\\Scripts\\python.exe src\\serve_dashboard.py
```

Open http://127.0.0.1:8765. Filter by label or by model call (All, Unsure, Wrong), click a signal to fly to its star and play the illustrative transit, pin up to three to overlay their local views. The Model page reproduces the table and ROC curves above from the same out-of-fold scores. The 3D transit is an illustration: the body is enlarged, the dip is exaggerated, and orbit distance and surface are not measured.

## Resume line

Built a two-view 1D CNN on {int(cnn.n_tce)} NASA Kepler TCEs from {int(cnn.n_stars)} stars that separates planet candidates from false positives, reaching {cnn.auc:.2f} ROC AUC ({cnn.auc_lo:.2f}–{cnn.auc_hi:.2f}) in star-grouped 5-fold cross-validation, against {base.auc:.2f} for a period, duration and depth baseline and {pipe.auc:.2f} for boosted trees on all pipeline features.
"""


def main():
    oof = pd.read_csv(OOF_PATH)
    metrics = pd.read_csv(METRICS_PATH)
    curves(oof)
    ablation(metrics)
    errors(oof)
    README_PATH.write_text(readme(metrics, oof), encoding="utf-8")
    for path in (CURVES, ABLATION, ERRORS, README_PATH):
        assert path.exists()
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
