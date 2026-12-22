"""Fold Kepler light curves into global and local TCE views."""

import numpy as np
from lightkurve import LightCurve


def binned(phase, flux, lo, hi, n):
    edges = np.linspace(lo, hi, n + 1)
    idx = np.digitize(phase, edges) - 1
    out = np.array(
        [np.median(flux[idx == i]) if (idx == i).any() else np.nan for i in range(n)]
    )
    if np.all(np.isnan(out)):
        raise RuntimeError("all bins empty")
    out[np.isnan(out)] = np.nanmedian(out)
    return out


def normalize(view):
    centered = view - np.median(view)
    depth = abs(centered.min())
    if depth == 0:
        raise RuntimeError("flat view")
    return centered / depth


def make_views(time, flux, period, t0, duration_hr):
    dur = duration_hr / 24.0  # TCE table gives duration in hours
    lc = LightCurve(time=time, flux=flux)
    mask = lc.create_transit_mask(period=period, transit_time=t0, duration=2 * dur)
    flat = lc.flatten(window_length=401, mask=mask)
    t = np.asarray(flat.time.value, dtype=float)
    f = np.asarray(flat.flux.value, dtype=float)
    phase = (t - t0 + period / 2) % period - period / 2
    glob = binned(phase, f, -period / 2, period / 2, 2001)
    loc = binned(phase, f, -4 * dur, 4 * dur, 201)
    in_transit = np.abs(phase) < dur / 2
    if not in_transit.any():
        raise RuntimeError("no in-transit cadences")
    depth = 1 - np.median(f[in_transit])
    return normalize(glob), normalize(loc), float(depth)
