"""Download Kepler long-cadence light curves and cache time/flux per star."""

import argparse
import time as tm
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lightkurve as lk
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "sample_stars.csv"
CACHE_DIR = ROOT / "data" / "lightcurves"
LOG_PATH = ROOT / "data" / "lightcurves" / "download_log.csv"


def cache_path(kepid):
    return CACHE_DIR / f"{int(kepid)}.npz"


def load_lc(kepid):
    search = lk.search_lightcurve(
        f"KIC {int(kepid)}", mission="Kepler", cadence="long", author="Kepler"
    )
    if len(search) == 0:
        raise RuntimeError("no Kepler long-cadence products")
    lc = search.download_all().stitch().remove_nans()
    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)
    ok = np.isfinite(time) & np.isfinite(flux)
    if ok.sum() < 10:
        raise RuntimeError("too few finite cadences")
    return time[ok], flux[ok]


def fetch_one(kepid):
    kepid = int(kepid)
    path = cache_path(kepid)
    if path.exists():
        return {"kepid": kepid, "status": "cached", "n": "", "error": ""}
    error = ""
    for attempt in range(3):  # MAST drops connections under load
        try:
            time, flux = load_lc(kepid)
            np.savez_compressed(path, time=time, flux=flux)
            return {"kepid": kepid, "status": "ok", "n": len(time), "error": ""}
        except Exception as exc:
            error = str(exc)
            if "no Kepler" in error:
                break
            tm.sleep(5 * (attempt + 1))
    return {"kepid": kepid, "status": "fail", "n": "", "error": error}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--wave", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    sample = pd.read_csv(SAMPLE_PATH)
    if args.wave is not None:
        sample = sample[sample["wave"] <= args.wave]
    if args.limit is not None:
        sample = sample.head(args.limit)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:  # lightkurve's downloader is not thread-safe
        futures = [pool.submit(fetch_one, kepid) for kepid in sample["kepid"]]
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            extra = f" n={row['n']}" if row["n"] != "" else ""
            err = f" {row['error']}" if row["error"] else ""
            try:
                print(f"{row['status']} {row['kepid']}{extra}{err}", flush=True)
            except ValueError:
                pass
            pd.DataFrame(rows).to_csv(LOG_PATH, index=False)

    log = pd.DataFrame(rows)
    try:
        print(log["status"].value_counts().to_string())
        print(f"wrote {LOG_PATH}")
    except ValueError:
        pass


if __name__ == "__main__":
    main()
