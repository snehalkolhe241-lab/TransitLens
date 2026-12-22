"""Build folded views for every TCE whose star light curve is cached."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from views import make_views

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "data" / "splits.csv"
SAMPLE_PATH = ROOT / "data" / "sample_stars.csv"
LC_DIR = ROOT / "data" / "lightcurves"
VIEW_DIR = ROOT / "data" / "views"
META_PATH = VIEW_DIR / "views_meta.csv"
PLOT_PATH = ROOT / "results" / "pc_local_view.png"


def view_path(kepid, tce_plnt_num):
    return VIEW_DIR / f"{int(kepid)}_{int(tce_plnt_num)}.npz"


def main():
    splits = pd.read_csv(SPLITS_PATH)
    sample = set(pd.read_csv(SAMPLE_PATH)["kepid"].astype(int))
    tces = splits[splits["kepid"].isin(sample)].copy()
    VIEW_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    plotted = False
    for rec in tces.itertuples(index=False):
        lc_path = LC_DIR / f"{int(rec.kepid)}.npz"
        if not lc_path.exists():
            rows.append({**rec._asdict(), "status": "no_lc", "depth": np.nan})
            continue
        try:
            cached = np.load(lc_path)
            glob, loc, depth = make_views(
                cached["time"],
                cached["flux"],
                rec.tce_period,
                rec.tce_time0bk,
                rec.tce_duration,
            )
            assert glob.shape == (2001,)
            assert loc.shape == (201,)
            assert abs(np.median(glob)) < 1e-6
            assert abs(np.median(loc)) < 1e-6
            assert abs(glob.min() + 1) < 1e-6
            assert abs(loc.min() + 1) < 1e-6
            np.savez_compressed(view_path(rec.kepid, rec.tce_plnt_num), glob=glob, loc=loc)
            rows.append({**rec._asdict(), "status": "ok", "depth": depth})
            if not plotted and rec.planet == 1:
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.plot(np.linspace(-1, 1, 201), loc, lw=1)
                ax.set_title(f"PC KIC {int(rec.kepid)} local view")
                ax.set_xlabel("phase / local window")
                ax.set_ylabel("normalized flux")
                fig.tight_layout()
                PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(PLOT_PATH, dpi=120)
                plt.close(fig)
                plotted = True
        except Exception as exc:
            rows.append({**rec._asdict(), "status": f"fail:{exc}", "depth": np.nan})
            print(f"fail {int(rec.kepid)}.{int(rec.tce_plnt_num)} {exc}")

    meta = pd.DataFrame(rows)
    meta.to_csv(META_PATH, index=False)
    ok = meta[meta["status"] == "ok"]
    assert len(ok) > 0
    print(meta["status"].value_counts().to_string())
    print(f"ok views={len(ok)} stars={ok.kepid.nunique()} plot={PLOT_PATH if plotted else 'none'}")


if __name__ == "__main__":
    main()
