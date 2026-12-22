"""Train the two-view CNN and score held-out test stars."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import TwoViewCNN
from train_baseline import upsert_metrics

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "views" / "views_meta.csv"
VIEW_DIR = ROOT / "data" / "views"
WEIGHTS_PATH = ROOT / "results" / "cnn.pt"
SEED = 42
EPOCHS = 80
PATIENCE = 10
BATCH = 16


def load_split(meta, split):
    rows = meta[(meta["status"] == "ok") & (meta["split"] == split)]
    glob, loc, y = [], [], []
    for rec in rows.itertuples(index=False):
        view = np.load(VIEW_DIR / f"{int(rec.kepid)}_{int(rec.tce_plnt_num)}.npz")
        glob.append(view["glob"])
        loc.append(view["loc"])
        y.append(rec.planet)
    glob = torch.tensor(np.stack(glob), dtype=torch.float32).unsqueeze(1)
    loc = torch.tensor(np.stack(loc), dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(y, dtype=torch.float32)
    return glob, loc, y, rows


def predict(model, glob, loc):
    model.eval()
    with torch.no_grad():
        logits = model(glob, loc)
        return torch.sigmoid(logits).cpu().numpy()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    meta = pd.read_csv(META_PATH)
    g_tr, l_tr, y_tr, _ = load_split(meta, "train")
    g_va, l_va, y_va, _ = load_split(meta, "val")
    g_te, l_te, y_te, test_rows = load_split(meta, "test")

    model = TwoViewCNN()
    with torch.no_grad():
        out = model(g_tr[:2], l_tr[:2])
    assert out.shape == (2,)

    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)]))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(g_tr, l_tr, y_tr), batch_size=BATCH, shuffle=True)

    best_loss = float("inf")
    stale = 0
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for gb, lb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(gb, lb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(g_va, l_va), y_va))
        val_proba = predict(model, g_va, l_va)
        val_auc = float(roc_auc_score(y_va.numpy(), val_proba))
        print(f"epoch {epoch} val_loss={val_loss:.3f} val_auc={val_auc:.3f}")
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            stale = 0
            torch.save(model.state_dict(), WEIGHTS_PATH)
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    model.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))
    proba = predict(model, g_te, l_te)
    pred = (proba >= 0.5).astype(int)
    y = y_te.numpy()
    row = {
        "model": "cnn",
        "n_tce": int(len(test_rows)),
        "n_stars": int(test_rows["kepid"].nunique()),
        "auc": float(roc_auc_score(y, proba)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }
    upsert_metrics(row)
    print(row)


if __name__ == "__main__":
    main()
