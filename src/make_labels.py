"""Join NASA TAP Autovetter labels onto the local DR24 TCE table."""

from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TCE_PATH = ROOT / "data" / "q1_q17_dr24_tce.csv"
OUT_PATH = ROOT / "data" / "tce_labeled.csv"
TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
    + quote("select kepid,tce_plnt_num,av_training_set from q1_q17_dr24_tce")
    + "&format=csv"
)
KEEP_LABELS = ("PC", "AFP", "NTP")
FEATURE_BLOCKLIST_PREFIXES = ("av_pred_class", "av_pp_")


def fetch_labels():
    with urlopen(TAP_URL, timeout=120) as resp:
        labels = pd.read_csv(resp)
    labels["av_training_set"] = labels["av_training_set"].astype(str).str.strip()
    return labels


def main():
    tce = pd.read_csv(TCE_PATH, comment="#")
    drop_cols = [
        c
        for c in tce.columns
        if c == "av_pred_class" or c.startswith("av_pp_")
    ]
    tce = tce.drop(columns=drop_cols, errors="ignore")

    labels = fetch_labels()
    merged = tce.merge(labels, on=["kepid", "tce_plnt_num"], how="left")
    labeled = merged[merged["av_training_set"].isin(KEEP_LABELS)].copy()
    labeled["planet"] = (labeled["av_training_set"] == "PC").astype(int)

    cols = [
        "kepid",
        "tce_plnt_num",
        "tce_period",
        "tce_time0bk",
        "tce_duration",
        "av_training_set",
        "planet",
    ]
    labeled = labeled[cols]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(OUT_PATH, index=False)

    assert set(labeled["av_training_set"].unique()) <= set(KEEP_LABELS)
    assert (labeled["planet"] == (labeled["av_training_set"] == "PC").astype(int)).all()
    assert not any(
        c == "av_pred_class" or str(c).startswith("av_pp_") for c in labeled.columns
    )
    print(f"wrote {OUT_PATH} rows={len(labeled)} stars={labeled.kepid.nunique()}")
    print(labeled["av_training_set"].value_counts().to_string())


if __name__ == "__main__":
    main()
