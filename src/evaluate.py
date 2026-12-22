"""Write ROC/PR plots, a planet-vs-FP view figure, and the README results."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import TwoViewCNN
from train_baseline import FEATS, SEED
from train_cnn import load_split, predict

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "views" / "views_meta.csv"
METRICS_PATH = ROOT / "results" / "metrics.csv"
VIEW_DIR = ROOT / "data" / "views"
ROC_PATH = ROOT / "results" / "roc_pr.png"
VIEW_PLOT = ROOT / "results" / "views_planet_vs_fp.png"
README_PATH = ROOT / "README.md"
WEIGHTS_PATH = ROOT / "results" / "cnn.pt"


def main():
    meta = pd.read_csv(META_PATH)
    ok = meta[meta["status"] == "ok"].copy()
    train = ok[ok["split"] == "train"]
    test = ok[ok["split"] == "test"]
    metrics = pd.read_csv(METRICS_PATH)

    base = HistGradientBoostingClassifier(random_state=SEED)
    base.fit(train[FEATS], train["planet"])
    base_proba = base.predict_proba(test[FEATS])[:, 1]

    g_te, l_te, y_te, test_rows = load_split(meta, "test")
    model = TwoViewCNN()
    model.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))
    cnn_proba = predict(model, g_te, l_te)
    y = y_te.numpy()

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    RocCurveDisplay.from_predictions(y, base_proba, name="baseline", ax=axes[0])
    RocCurveDisplay.from_predictions(y, cnn_proba, name="cnn", ax=axes[0])
    axes[0].set_title("Test ROC")
    PrecisionRecallDisplay.from_predictions(y, base_proba, name="baseline", ax=axes[1])
    PrecisionRecallDisplay.from_predictions(y, cnn_proba, name="cnn", ax=axes[1])
    axes[1].set_title("Test precision-recall")
    fig.tight_layout()
    fig.savefig(ROC_PATH, dpi=120)
    plt.close(fig)

    planet = ok[ok["planet"] == 1].iloc[0]
    fp = ok[ok["planet"] == 0].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, rec, title in (
        (axes[0], planet, "Planet candidate"),
        (axes[1], fp, "False positive"),
    ):
        loc = np.load(VIEW_DIR / f"{int(rec.kepid)}_{int(rec.tce_plnt_num)}.npz")["loc"]
        ax.plot(np.linspace(-1, 1, 201), loc, lw=1)
        ax.set_title(f"{title}: KIC {int(rec.kepid)}")
        ax.set_xlabel("local phase window")
        ax.set_ylabel("normalized flux")
    fig.tight_layout()
    fig.savefig(VIEW_PLOT, dpi=120)
    plt.close(fig)

    base_row = metrics[metrics["model"] == "baseline"].iloc[0]
    cnn_row = metrics[metrics["model"] == "cnn"].iloc[0]
    n_stars = int(ok["kepid"].nunique())
    readme = f"""# Exoplanet Finder

Fold Kepler DR24 light curves around TCE signals and classify planet candidates versus false positives.

## Results

Held-out test stars from a {n_stars}-star sample. Test set: {int(cnn_row.n_tce)} TCEs from {int(cnn_row.n_stars)} stars.

| Model | AUC | Planet precision | Planet recall |
|-------|-----|------------------|---------------|
| Period, duration, depth baseline | {base_row.auc:.3f} | {base_row.precision:.3f} | {base_row.recall:.3f} |
| Two-view CNN | {cnn_row.auc:.3f} | {cnn_row.precision:.3f} | {cnn_row.recall:.3f} |

![Planet vs false positive local views](results/views_planet_vs_fp.png)

![Test ROC and precision-recall](results/roc_pr.png)

## Limitations

- Trained on Kepler DR24 only, and only a 40-star download sample, not the full labeled catalog.
- Autovetter labels are imperfect; some planet candidates are eclipsing binaries.
- Test AUC is noisy because the held-out sample is small.

## Resume line

Built a two-view 1D CNN on NASA Kepler DR24 light curves that separates planet transits from false positives, reaching {cnn_row.auc:.3f} AUC on stars never seen in training (versus {base_row.auc:.3f} for a period, duration and depth baseline).
"""
    README_PATH.write_text(readme, encoding="utf-8")
    assert ROC_PATH.exists() and VIEW_PLOT.exists()
    print(metrics.to_string(index=False))
    print(f"baseline auc check {roc_auc_score(test.planet, base_proba):.3f}")
    print(f"wrote {ROC_PATH}")
    print(f"wrote {VIEW_PLOT}")
    print(f"wrote {README_PATH}")


if __name__ == "__main__":
    main()
