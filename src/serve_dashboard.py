"""Serve the local observatory dashboard and TCE JSON API."""

import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import TwoViewCNN

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "views" / "views_meta.csv"
VIEW_DIR = ROOT / "data" / "views"
LC_DIR = ROOT / "data" / "lightcurves"
TCE_PATH = ROOT / "data" / "q1_q17_dr24_tce.csv"
WEIGHTS_PATH = ROOT / "results" / "cnn.pt"
METRICS_PATH = ROOT / "results" / "metrics.csv"
# DR24 pipeline fits shown in the inspector; the CNN never sees these.
FIT_COLS = ["tce_depth", "tce_model_snr", "tce_impact", "tce_prad", "tce_steff", "tce_sradius", "tce_eqt"]
FIT_NAMES = {"tce_depth": "depth_tce"}  # "depth" is already the folded-view depth
RAW_BINS = 2400
DASH_DIR = ROOT / "dashboard"
HOST = "127.0.0.1"
PORT = 8765


def _num(value):
    value = float(value)
    return None if np.isnan(value) else value


def binned_raw(kepid):
    """Time-binned light curve: per-bin median and minimum, None where a bin has no cadences."""
    path = LC_DIR / f"{kepid}.npz"
    if not path.exists():
        return None
    lc = np.load(path)
    time, flux = lc["time"], lc["flux"]
    keep = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[keep], flux[keep]
    edges = np.linspace(time.min(), time.max(), RAW_BINS + 1)
    idx = np.clip(np.digitize(time, edges) - 1, 0, RAW_BINS - 1)
    order = np.argsort(idx, kind="stable")
    groups = np.split(flux[order], np.flatnonzero(np.diff(idx[order])) + 1)
    med = [None] * RAW_BINS
    low = [None] * RAW_BINS
    for bin_i, values in zip(np.unique(idx), groups):
        med[bin_i] = float(np.median(values))
        low[bin_i] = float(values.min())
    return {"t0": float(edges[0]), "t1": float(edges[-1]), "med": med, "min": low}


def load_metrics():
    if not METRICS_PATH.exists():
        return []
    return [{k: (None if pd.isna(v) else v) for k, v in rec.items()} for rec in pd.read_csv(METRICS_PATH).to_dict("records")]


def load_catalog():
    meta = pd.read_csv(META_PATH)
    ok = meta[meta["status"] == "ok"].copy()
    tce = pd.read_csv(TCE_PATH, comment="#", usecols=["kepid", "tce_plnt_num", *FIT_COLS])
    ok = ok.merge(tce, on=["kepid", "tce_plnt_num"], how="left")
    model = TwoViewCNN()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()

    rows = []
    for rec in ok.itertuples(index=False):
        view = np.load(VIEW_DIR / f"{int(rec.kepid)}_{int(rec.tce_plnt_num)}.npz")
        glob = torch.tensor(view["glob"], dtype=torch.float32).view(1, 1, -1)
        loc = torch.tensor(view["loc"], dtype=torch.float32).view(1, 1, -1)
        with torch.no_grad():
            prob = float(torch.sigmoid(model(glob, loc)).item())
        rows.append(
            {
                "id": f"{int(rec.kepid)}_{int(rec.tce_plnt_num)}",
                "kepid": int(rec.kepid),
                "tce_plnt_num": int(rec.tce_plnt_num),
                "label": rec.av_training_set,
                "planet": int(rec.planet),
                "split": rec.split,
                "period": float(rec.tce_period),
                "duration": float(rec.tce_duration),
                "depth": float(rec.depth),
                "epoch": float(rec.tce_time0bk),
                "prob": prob,
                **{FIT_NAMES.get(col, col.removeprefix("tce_")): _num(getattr(rec, col)) for col in FIT_COLS},
            }
        )
    rows.sort(key=lambda r: (-r["prob"], r["kepid"], r["tce_plnt_num"]))
    return rows


CATALOG = load_catalog()
BY_ID = {row["id"]: row for row in CATALOG}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DASH_DIR), **kwargs)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/tces":
            return self._json(CATALOG)
        if path == "/api/metrics":
            return self._json(load_metrics())
        if path.startswith("/api/tces/"):
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                tce_id = f"{parts[2]}_{parts[3]}"
                view_path = VIEW_DIR / f"{tce_id}.npz"
                if tce_id not in BY_ID or not view_path.exists():
                    return self._json({"error": "TCE not found"}, 404)
                view = np.load(view_path)
                payload = dict(BY_ID[tce_id])
                payload["glob"] = view["glob"].astype(float).tolist()
                payload["loc"] = view["loc"].astype(float).tolist()
                payload["raw"] = binned_raw(parts[2])
                return self._json(payload)
        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    assert DASH_DIR.exists(), "dashboard/ is missing"
    assert len(CATALOG) == 59, f"expected 59 cached TCEs, got {len(CATALOG)}"
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"TransitLens dashboard: http://{HOST}:{PORT}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
