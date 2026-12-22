"""5-fold star-grouped cross-validation: baselines, a tabular model, and CNN view ablations.

Every TCE gets one out-of-fold score from a model that never saw its star.
Writes results/oof_predictions.csv and results/metrics.csv (bootstrap CIs resampled by star).
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ViewCNN

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "views" / "views_meta.csv"
VIEW_DIR = ROOT / "data" / "views"
RAW_PATH = ROOT / "data" / "q1_q17_dr24_tce.csv"
OOF_PATH = ROOT / "results" / "oof_predictions.csv"
METRICS_PATH = ROOT / "results" / "metrics.csv"
RUN_INFO_PATH = ROOT / "results" / "run_info.json"
MODEL_DIR = ROOT / "results" / "models"  # gitignored: the static site only needs predictions

MODEL_VERSION = "two-view-cnn-v1"
SEED = 42
FOLDS = 5
CNN_SEEDS = 3
EPOCHS = 100
PATIENCE = 12
BATCH = 32
BOOTSTRAPS = 1000

BASE = ["tce_period", "tce_duration", "depth"]
# Pipeline-fit columns from the DR24 table. No Autovetter (av_*) columns: those are the labels' source.
PIPE = BASE + ["tce_depth", "tce_model_snr", "tce_impact", "tce_prad", "tce_eqt", "tce_steff", "tce_slogg", "tce_sradius"]
CNNS = {"cnn_global": ("glob",), "cnn_local": ("loc",), "cnn": ("glob", "loc")}
NAMES = {
    "baseline": "Period, duration, depth (boosted trees)",
    "pipeline": "All DR24 pipeline-fit features (boosted trees)",
    "cnn_global": "CNN, global view only",
    "cnn_local": "CNN, local view only",
    "cnn": "Two-view CNN (3-seed ensemble)",
}


def load_data():
    meta = pd.read_csv(META_PATH)
    meta = meta[meta["status"] == "ok"].reset_index(drop=True)
    raw = pd.read_csv(RAW_PATH, comment="#")
    meta = meta.merge(raw[["kepid", "tce_plnt_num"] + [c for c in PIPE if c.startswith("tce_") and c not in meta.columns]], on=["kepid", "tce_plnt_num"], how="left")
    glob, loc = [], []
    for rec in meta.itertuples(index=False):
        view = np.load(VIEW_DIR / f"{int(rec.kepid)}_{int(rec.tce_plnt_num)}.npz")
        glob.append(view["glob"])
        loc.append(view["loc"])
    G = torch.tensor(np.stack(glob), dtype=torch.float32).unsqueeze(1)
    L = torch.tensor(np.stack(loc), dtype=torch.float32).unsqueeze(1)
    return meta, G, L


def augment(g, l):
    """Time reversal and light noise; a transit looks the same run backwards."""
    flip = torch.rand(len(g)) < 0.5
    g = torch.where(flip[:, None, None], g.flip(-1), g)
    l = torch.where(flip[:, None, None], l.flip(-1), l)
    return g + 0.03 * torch.randn_like(g), l + 0.03 * torch.randn_like(l)


def predict(model, g, l):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(g, l)).numpy()


def train_cnn(views, train_idx, seed, G, L, y, stars):
    torch.manual_seed(seed)
    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    a, b = next(inner.split(train_idx, groups=stars[train_idx]))
    fit, val = train_idx[a], train_idx[b]
    model = ViewCNN(views)
    pos = float(y[fit].sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(fit) - pos) / max(pos, 1.0)]))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    yt = torch.tensor(y, dtype=torch.float32)
    best, state, stale = float("inf"), None, 0
    for _ in range(EPOCHS):
        model.train()
        order = torch.tensor(np.random.default_rng(seed + _).permutation(fit))
        for chunk in order.split(BATCH):
            if len(chunk) < 2:  # batch norm needs more than one sample
                continue
            g, l = augment(G[chunk], L[chunk])
            opt.zero_grad()
            loss_fn(model(g, l), yt[chunk]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(G[val], L[val]), yt[val]))
        if val_loss < best - 1e-4:
            best, state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(state)
    return model


def bootstrap_ci(y, p, stars, rng):
    by_star = pd.Series(np.arange(len(y))).groupby(stars).apply(np.array)
    ids = list(by_star.index)
    aucs, aps = [], []
    for _ in range(BOOTSTRAPS):
        pick = rng.choice(len(ids), size=len(ids), replace=True)
        idx = np.concatenate([by_star.iloc[i] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
        aps.append(average_precision_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5]), np.percentile(aps, [2.5, 97.5])


def summarize(name, y, p, stars, fold, rng):
    auc_ci, ap_ci = bootstrap_ci(y, p, stars, rng)
    pred = (p >= 0.5).astype(int)
    fold_auc = [roc_auc_score(y[fold == k], p[fold == k]) for k in sorted(set(fold))]
    return {
        "model": name,
        "n_tce": len(y),
        "n_stars": len(set(stars)),
        "n_planet": int(y.sum()),
        "auc": roc_auc_score(y, p),
        "auc_lo": auc_ci[0],
        "auc_hi": auc_ci[1],
        "ap": average_precision_score(y, p),
        "ap_lo": ap_ci[0],
        "ap_hi": ap_ci[1],
        "fold_auc_mean": float(np.mean(fold_auc)),
        "fold_auc_std": float(np.std(fold_auc)),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
    }


def main():
    np.random.seed(SEED)
    meta, G, L = load_data()
    y = meta["planet"].to_numpy().astype(int)
    stars = meta["kepid"].to_numpy()
    print(f"{len(meta)} TCEs on {len(set(stars))} stars, {y.sum()} planet candidates ({y.mean():.1%})", flush=True)

    fold = np.zeros(len(meta), dtype=int)
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for k, (_, test_idx) in enumerate(cv.split(meta, y, groups=stars)):
        fold[test_idx] = k + 1
    for k in range(1, FOLDS + 1):
        in_fold = set(stars[fold == k])
        assert in_fold.isdisjoint(set(stars[fold != k])), "a star appears in two folds"

    oof = {name: np.full(len(meta), np.nan) for name in NAMES}
    for k in range(1, FOLDS + 1):
        test_idx = np.where(fold == k)[0]
        train_idx = np.where(fold != k)[0]
        for name, cols in (("baseline", BASE), ("pipeline", PIPE)):
            clf = HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced")
            clf.fit(meta.loc[train_idx, cols], y[train_idx])
            oof[name][test_idx] = clf.predict_proba(meta.loc[test_idx, cols])[:, 1]
        for name, views in CNNS.items():
            models = [train_cnn(views, train_idx, SEED + s, G, L, y, stars) for s in range(CNN_SEEDS)]
            if name == "cnn":
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                for s, m in enumerate(models):
                    torch.save(m.state_dict(), MODEL_DIR / f"cnn_fold{k}_seed{s}.pt")
            oof[name][test_idx] = np.mean([predict(m, G[test_idx], L[test_idx]) for m in models], axis=0)
        print(f"fold {k}/{FOLDS}: " + " ".join(f"{n}={roc_auc_score(y[test_idx], oof[n][test_idx]):.3f}" for n in NAMES), flush=True)

    assert all(not np.isnan(p).any() for p in oof.values()), "a TCE has no out-of-fold score"

    rng = np.random.default_rng(SEED)
    rows = [summarize(name, y, oof[name], stars, fold, rng) for name in NAMES]
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(METRICS_PATH, index=False)
    out = meta[["kepid", "tce_plnt_num", "planet"]].copy()
    out["fold"] = fold
    for name in NAMES:
        out[f"p_{name}"] = oof[name]
    out.to_csv(OOF_PATH, index=False)
    info = {
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "folds": FOLDS,
        "cnn_seeds": CNN_SEEDS,
        "n_tce": len(meta),
        "n_stars": int(len(set(stars))),
        "labels": {k: int(v) for k, v in meta["av_training_set"].value_counts().items()},
        "per_fold": {int(k): {"tces": int((fold == k).sum()), "stars": int(len(set(stars[fold == k])))} for k in range(1, FOLDS + 1)},
        "versions": {"torch": torch.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__},
    }
    RUN_INFO_PATH.write_text(json.dumps(info, indent=2))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
