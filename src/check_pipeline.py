"""Sanity checks on the saved pipeline outputs. Run: python src/check_pipeline.py (prints OK or fails)."""

import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_eval import BASE, PIPE, NAMES
from model import ViewCNN

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "dashboard" / "catalog"


def main():
    labeled = pd.read_csv(ROOT / "data" / "tce_labeled.csv")
    assert set(labeled["av_training_set"]) == {"PC", "AFP", "NTP"}, "unexpected labels"
    assert (labeled["planet"] == (labeled["av_training_set"] == "PC")).all(), "planet != PC"
    assert not labeled.duplicated(["kepid", "tce_plnt_num"]).any(), "duplicate TCEs"

    assert not [c for c in BASE + PIPE if c.startswith("av_")], "Autovetter column used as a feature"

    oof = pd.read_csv(ROOT / "results" / "oof_predictions.csv")
    folds = oof.groupby("fold")["kepid"].apply(set)
    for a in folds.index:
        for b in folds.index:
            assert a == b or folds[a].isdisjoint(folds[b]), f"star shared by folds {a} and {b}"
    for name in NAMES:
        assert oof[f"p_{name}"].between(0, 1).all(), f"{name}: score outside 0..1"

    run = json.loads((ROOT / "results" / "run_info.json").read_text())
    assert run["n_tce"] == len(oof) and run["n_stars"] == oof["kepid"].nunique(), "run_info does not match predictions"

    models = sorted((ROOT / "results" / "models").glob("cnn_fold*_seed*.pt"))
    assert len(models) == run["folds"] * run["cnn_seeds"], "missing saved CNN weights (run src/cv_eval.py)"
    for path in models:
        ViewCNN().load_state_dict(torch.load(path))

    # the static site must show exactly the saved predictions
    rows = json.loads((CATALOG / "tces.json").read_text())
    scores = oof.set_index(["kepid", "tce_plnt_num"])["p_cnn"]
    assert len(rows) == len(oof), "catalog and predictions differ in size"
    for r in rows:
        assert abs(r["prob"] - scores[(r["kepid"], r["tce_plnt_num"])]) < 1e-12, f"stale score for {r['id']}"
        assert (CATALOG / "tces" / f"{r['id']}.json").exists(), f"missing file for {r['id']}"
    print(f"OK: {len(labeled)} labels, {len(oof)} predictions in {len(folds)} star-disjoint folds, {len(models)} weight files load, {len(rows)} catalogue rows match")


if __name__ == "__main__":
    main()
