"""Figures and README from the cross-validated results (results/oof_predictions.csv, results/metrics.csv)."""

import json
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
LABELED_PATH = ROOT / "data" / "tce_labeled.csv"
RAW_PATH = ROOT / "data" / "q1_q17_dr24_tce.csv"
RUN_INFO_PATH = ROOT / "results" / "run_info.json"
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
    m = {k: metrics[metrics["model"] == k].iloc[0] for k in NAMES}
    cnn, base, pipe, glob, loc = m["cnn"], m["baseline"], m["pipeline"], m["cnn_global"], m["cnn_local"]
    full = pd.read_csv(LABELED_PATH)
    raw = pd.read_csv(RAW_PATH, comment="#", usecols=["kepid"])
    counts = full["av_training_set"].value_counts()
    run = json.loads(RUN_INFO_PATH.read_text())
    folds = ", ".join(f"{v['tces']} TCEs / {v['stars']} stars" for v in run["per_fold"].values())
    return rf"""# TransitLens: Kepler exoplanet candidate finder

TransitLens classifies NASA Kepler threshold crossing events (TCEs) as planet candidates or false positives, and lets you explore each signal's light curve, its NASA label and the model's score in an interactive dashboard. It is an educational and portfolio project. **It does not discover or confirm planets.**

![Explore view](docs/explore.png)

## Problem statement

Kepler watched about 150,000 stars for dips in brightness. Its pipeline flagged periodic dips as TCEs, but most are not planets: some are eclipsing binaries or other astrophysical false positives, and some are instrument noise. Given a TCE's folded light curve, can a model separate planet candidates (PC) from astrophysical false positives (AFP) and non-transiting phenomena (NTP)?

## Why it matters

Candidate vetting used to be done by hand and by hand-built classifiers. A learned model scores thousands of signals consistently and ranks them so scientists can look at the most promising ones first. A candidate is still only a candidate: confirming a planet needs follow-up observation.

## Dataset

- **Source:** NASA Exoplanet Archive, Kepler Q1–Q17 DR24 TCE table (`q1_q17_dr24_tce`), with the `av_training_set` label from the Autovetter training set. Light curves: Kepler long-cadence photometry from MAST, downloaded with `lightkurve`.
- **Labels:** PC = planet candidate, AFP = astrophysical false positive, NTP = non-transiting phenomenon. PC means candidate, not confirmed planet. UNK records are removed.
- **Full labelled table (checked against the CSV):** {len(raw):,} TCEs on {raw["kepid"].nunique():,} stars in the DR24 table; {len(full):,} carry a PC/AFP/NTP label (PC {counts["PC"]:,}, AFP {counts["AFP"]:,}, NTP {counts["NTP"]:,}) on {full["kepid"].nunique():,} stars.
- **What this project actually uses:** light curves were downloaded for a label-stratified sample only, so the models are trained and evaluated on **{int(cnn.n_tce)} TCEs from {int(cnn.n_stars)} stars** ({int(cnn.n_tce) / len(full):.1%} of the labelled TCEs): PC {run["labels"]["PC"]}, AFP {run["labels"]["AFP"]}, NTP {run["labels"]["NTP"]}. The PC share is {cnn.n_planet / cnn.n_tce:.1%}, against {counts["PC"] / len(full):.1%} in the full table, so PR AUC here is not comparable to PR AUC on the full set.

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

**Evaluation.** 5-fold cross-validation with `StratifiedGroupKFold`, grouped by star (`kepid`), seed {run["seed"]}. Folds hold {folds}. A star is never in two folds, and every TCE is scored by models that never saw its star. Metrics pool all out-of-fold scores; intervals are 95% bootstrap intervals that resample stars. We use cross-validation, not one held-out test split, because with {int(cnn.n_tce)} TCEs a single test split would be too small to trust (`split_stars.py` also writes a train/val/test split of the full table, but the reported numbers do not use it).

## Results

{table(metrics)}

![ROC and precision-recall](results/roc_pr.png)

![AUC by model](results/auc_by_model.png)

- The two-view CNN reaches {cnn.auc:.3f} ROC AUC and {cnn.ap:.3f} PR AUC. Paired bootstrap over stars, same TCEs for every model:
  - {compare(oof, "cnn", "baseline", "CNN vs period, duration, depth")}
  - {compare(oof, "cnn", "pipeline", "CNN vs all pipeline-fit features")}
  - {compare(oof, "cnn", "cnn_local", "two views vs local view only")}
  - {compare(oof, "cnn", "cnn_global", "two views vs global view only")}
- The pipeline-fit model gets the Kepler pipeline's own transit fits as inputs, which already encode a lot of vetting information. The CNN sees only the folded light curve.
- Ablation: global view alone {glob.auc:.3f}, local view alone {loc.auc:.3f}, both {cnn.auc:.3f}.
- Precision and recall use a 0.5 threshold on a class-weighted model, so they trade off differently from AUC. Treat PR AUC as the headline for a {cnn.n_planet / cnn.n_tce:.0%} positive class. There are {int(cnn.n_tce)} TCEs, so the intervals are wide.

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
- Only {int(cnn.n_stars)} stars ({int(cnn.n_tce)} TCEs) have light curves, so results have wide intervals and are not comparable to results on the full DR24 set. Downloading more light curves is the most useful next step.
- Cross-validation only; there is no untouched final test set.
- No hyperparameter search. The architecture and settings were fixed before looking at results.
- Intervals reflect sampling of stars, not label noise or the choice of folds.
- Flattening masks only the TCE being processed, not other planets in the same system.
- There is no live inference on new stars; the dashboard shows precomputed out-of-fold scores.
- Kepler DR24 only.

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
