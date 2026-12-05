"""Noise-realisation calibration of ring-average errors at the TRUE geometry.

Mock: the reviewer's Sersic (n=1.5, r_e=15, I_e=100, eps=0.4, pa=0.6) on a
201x201 image, per-pixel noise sigma=0.5; for the edge case the centre is at
x0=30 so rings with sma >= 50 run off the image. Rings sma = 3, 6, 12, 25, 50, 80
are read at the true geometry (no fitting, so the scatter is that of the
clipped average alone). For every case and ring:
    actual = std over realisations of the reported value (ddof=1)
    ratio  = median over realisations of a method's error / actual
with a bootstrap 16-84 % interval over realisations.

Usage: python fixed_geometry_mc.py [n_realisations] [n_processes]
"""

import itertools
import json
import os
import sys
import time
import warnings
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter

from ring_error_core import Ring, gaussian_corr_1d, prepare, ring_errors

warnings.simplefilter("ignore")
HERE = os.environ.get("EVIDENCE_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "research_intens_err"))
os.makedirs(HERE, exist_ok=True)
SHAPE = (201, 201)
SIGMA = 0.5
SMAS = (3.0, 6.0, 12.0, 25.0, 50.0, 80.0)
EPS, PA = 0.4, 0.6
yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]


def sersic(x0, y0, r_e=15.0, n=1.5, i_e=100.0):
    from scipy.special import gammaincinv

    b_n = gammaincinv(2 * n, 0.5)
    dx, dy = xx - x0, yy - y0
    xr = dx * np.cos(PA) + dy * np.sin(PA)
    yr = -dx * np.sin(PA) + dy * np.cos(PA)
    r = np.sqrt(xr**2 + (yr / (1 - EPS)) ** 2)
    return i_e * np.exp(-b_n * ((r / r_e) ** (1 / n) - 1))


MASKS = {
    "full": (None, (100.0, 100.0)),
    "star": (np.hypot(xx - 130, yy - 100) < 8, (100.0, 100.0)),
    "quarter": ((xx > 100) & (yy > 100), (100.0, 100.0)),
    "half": (xx < 100, (100.0, 100.0)),
    "edge": (None, (30.0, 100.0)),
}


def make_noise(rng, noise):
    white = rng.normal(0.0, 1.0, SHAPE)
    if noise == "white":
        return SIGMA * white
    if noise == "step":
        return SIGMA * white * np.where(xx >= 110, 2.0, 1.0)
    smooth = float(noise.replace("corr", ""))
    field = gaussian_filter(white, smooth)
    # unit per-pixel variance in the interior (analytic: sum of squared kernel weights)
    return SIGMA * field / np.sqrt(gaussian_corr_norm(smooth))


def gaussian_corr_norm(smooth):
    from scipy.ndimage import _filters  # noqa: PLC2701

    g = _filters._gaussian_kernel1d(smooth, 0, int(4.0 * smooth + 0.5))
    return float(np.sum(g**2) ** 2)


def run_case(case):
    mask_name, order, noise, varmap, integrator, signal, n_real = case
    mask, (x0, y0) = MASKS[mask_name]
    base = sersic(x0, y0) if signal == "sersic" else np.full(SHAPE, 10.0)
    variance_map = None
    if varmap == "uniform":
        variance_map = np.full(SHAPE, SIGMA**2)
    elif varmap == "step":
        variance_map = SIGMA**2 * np.where(xx >= 110, 4.0, 1.0)
    corr_1d = gaussian_corr_1d(float(noise.replace("corr", "")), radius=6) if noise.startswith("corr") else None
    rings = [Ring(SHAPE, a, EPS, PA, x0, y0, order, mask=mask, corr_1d=corr_1d, variance_map=variance_map) for a in SMAS]
    seed = zlib.crc32(repr((mask_name, order, noise, varmap, integrator, signal)).encode())
    rng = np.random.default_rng(seed)
    records = [[] for _ in SMAS]
    for _ in range(n_real):
        img = base + make_noise(rng, noise)
        arr = prepare(img, order)
        for k, ring in enumerate(rings):
            if ring.x.size < 6:
                continue
            records[k].append(
                ring_errors(ring, ring.read(arr), integrator=integrator, weighted=(varmap == "step" and integrator == "mean"))
            )
    result = []
    boot = np.random.default_rng(1)
    for a, recs, ring in zip(SMAS, records, rings):
        if not recs:
            continue
        values = np.array([r["value"] for r in recs])
        actual = values.std(ddof=1)
        methods = [k for k in recs[0] if k not in ("value", "n", "rms", "sigma_pixel_hat", "mean_sample_var_factor", "redundancy", "trace_H_factor", "median_ratio_R")]
        entry = {
            "sma": a,
            "n_samples": float(np.mean([r["n"] for r in recs])),
            "n_full_ring": ring.n_total,
            "actual": actual,
            "n_realisations": len(recs),
            "diagnostics": {
                k: float(np.mean([r[k] for r in recs]))
                for k in ("mean_sample_var_factor", "redundancy", "trace_H_factor", "median_ratio_R")
                if k in recs[0]
            },
            "ratio": {},
        }
        idx_boot = boot.integers(0, len(recs), size=(300, len(recs)))
        for m in methods:
            errs = np.array([r[m] for r in recs])
            ratio = np.median(errs) / actual
            bs = np.array([np.median(errs[i]) / values[i].std(ddof=1) for i in idx_boot])
            entry["ratio"][m] = (float(ratio), float(np.percentile(bs, 16)), float(np.percentile(bs, 84)))
        result.append(entry)
    return {"mask": mask_name, "order": order, "noise": noise, "varmap": varmap, "integrator": integrator, "signal": signal, "rings": result}


def build_cases(n_real):
    """Flat signal for the noise calibration; Sersic for the realism check."""
    cases = []
    for mask, order, integ in itertools.product(MASKS, (1, 3), ("mean", "median")):
        for noise in ("white", "corr0.5", "corr1.0"):
            cases.append((mask, order, noise, "uniform", integ, "flat", n_real))
        cases.append((mask, order, "white", "uniform", integ, "sersic", n_real))
    for mask, order, integ in itertools.product(("full", "half", "quarter"), (1, 3), ("mean", "median")):
        cases.append((mask, order, "step", "step", integ, "flat", n_real))
    return cases


if __name__ == "__main__":
    import isoster

    print("isoster from", isoster.__file__, isoster.__version__, flush=True)
    n_real = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    cases = build_cases(n_real)
    if len(sys.argv) > 3:
        cases = cases[: int(sys.argv[3])]
    t0 = time.time()
    from multiprocessing import Pool

    with Pool(n_proc) as pool:
        results = pool.map(run_case, cases, chunksize=1)
    out = os.path.join(HERE, f"fixed_geometry_mc_{n_real}.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"{len(cases)} cases, {n_real} realisations each, {time.time() - t0:.0f} s; wrote {out}")
