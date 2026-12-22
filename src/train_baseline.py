"""Gradient boosting baseline on period, duration, and depth."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "views" / "views_meta.csv"
METRICS_PATH = ROOT / "results" / "metrics.csv"
FEATS = ["tce_period", "tce_duration", "depth"]
SEED = 42


def upsert_metrics(row):
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        metrics = metrics[metrics["model"] != row["model"]]
        metrics = pd.concat([metrics, pd.DataFrame([row])], ignore_index=True)
    else:
        metrics = pd.DataFrame([row])
    metrics.to_csv(METRICS_PATH, index=False)


def main():
    meta = pd.read_csv(META_PATH)
    ok = meta[meta["status"] == "ok"].copy()
    train = ok[ok["split"] == "train"]
    test = ok[ok["split"] == "test"]
    assert set(FEATS) <= set(ok.columns)

    model = HistGradientBoostingClassifier(random_state=SEED)
    model.fit(train[FEATS], train["planet"])
    proba = model.predict_proba(test[FEATS])[:, 1]
    pred = (proba >= 0.5).astype(int)

    row = {
        "model": "baseline",
        "n_tce": int(len(test)),
        "n_stars": int(test["kepid"].nunique()),
        "auc": float(roc_auc_score(test["planet"], proba)),
        "precision": float(precision_score(test["planet"], pred, zero_division=0)),
        "recall": float(recall_score(test["planet"], pred, zero_division=0)),
    }
    upsert_metrics(row)
    print(row)


if __name__ == "__main__":
    main()
