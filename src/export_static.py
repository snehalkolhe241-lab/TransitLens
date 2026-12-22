"""Write the static JSON the dashboard fetches (dashboard/catalog/), so it runs without Python.

Reuses serve_dashboard's catalogue and light-curve binning, so static and local-server data match.
Run after cv_eval.py: python src/export_static.py
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve_dashboard import BY_ID, CATALOG, ROOT, VIEW_DIR, binned_raw, load_metrics

OUT = ROOT / "dashboard" / "catalog"


def clean(value, digits):
    """Round floats, keep None; shortest JSON that keeps ~ppm precision."""
    if isinstance(value, list):
        return [None if v is None else round(v, digits) for v in value]
    return value


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False makes a stray NaN fail here instead of producing invalid JSON in the browser
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    dump(OUT / "tces.json", CATALOG)
    dump(OUT / "metrics.json", load_metrics())
    shutil.copy(ROOT / "results" / "run_info.json", OUT / "run_info.json")

    for tce_id, row in BY_ID.items():
        view = np.load(VIEW_DIR / f"{tce_id}.npz")
        raw = binned_raw(row["kepid"])
        if raw:
            raw = {**raw, "med": clean(raw["med"], 6), "min": clean(raw["min"], 6)}
        dump(
            OUT / "tces" / f"{tce_id}.json",
            {**row, "glob": clean(view["glob"].astype(float).tolist(), 4), "loc": clean(view["loc"].astype(float).tolist(), 4), "raw": raw},
        )

    files = list(OUT.rglob("*.json"))
    total = sum(f.stat().st_size for f in files)
    print(f"wrote {len(files)} files, {total / 1e6:.1f} MB to {OUT}")
    assert len(files) == len(CATALOG) + 3
    for f in files:  # every file must parse back
        json.loads(f.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
