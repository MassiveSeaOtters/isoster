"""Noise-realisation calibration on FULL isoster fits (geometry refitted every realisation).

The reviewer's set-up (probe_err_montecarlo.py): Sersic n=1.5, r_e=15, I_e=100,
eps=0.4, pa=0.6 on 201x201, per-pixel noise sigma=0.5, IsosterConfig(sma0=10,
maxsma=60), rings with stop code 0 or 2, 15 < sma < 60, present in >= 75 % of
the realisations. For every fitted ring the prototype re-reads the ring at
the FITTED geometry, forms the clipped average (the future `intens`) and every
candidate error. Three "actual" scatters are measured across realisations:
  vs_sma   std of the clipped average at fixed sma (what the reviewer measured)
  vs_req   std of (average - truth at the equivalent radius sqrt(a*b) of the fitted
           ellipse): what a profile plotted against equivalent radius sees
  package  std of the package's current `intens` (harmonic intercept), with its
           `intens_err`, reproducing the reviewer's number.

Usage: python full_fit_mc.py [n_realisations] [n_processes]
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
from scipy.special import gammaincinv

from ring_error_core import Ring, gaussian_corr_1d, prepare, ring_errors

warnings.simplefilter("ignore")
HERE = os.environ.get("EVIDENCE_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "research_intens_err"))
os.makedirs(HERE, exist_ok=True)
SHAPE = (201, 201)
SIGMA = 0.5
EPS_TRUE, PA_TRUE, R_E, N_SERSIC, I_E = 0.4, 0.6, 15.0, 1.5, 100.0
B_N = gammaincinv(2 * N_SERSIC, 0.5)
yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]


def truth(a):
    return I_E * np.exp(-B_N * ((np.asarray(a) / R_E) ** (1 / N_SERSIC) - 1))


def sersic(x0, y0):
    dx, dy = xx - x0, yy - y0
    xr = dx * np.cos(PA_TRUE) + dy * np.sin(PA_TRUE)
    yr = -dx * np.sin(PA_TRUE) + dy * np.cos(PA_TRUE)
    return truth(np.sqrt(xr**2 + (yr / (1 - EPS_TRUE)) ** 2))


MASKS = {
    "full": (None, (100.0, 100.0)),
    "star": (np.hypot(xx - 130, yy - 100) < 8, (100.0, 100.0)),
    "quarter": ((xx > 100) & (yy > 100), (100.0, 100.0)),
    "half": (xx < 100, (100.0, 100.0)),
    "edge": (None, (30.0, 100.0)),
}


def corr_norm(smooth):
    from scipy.ndimage import _filters  # noqa: PLC2701

    g = _filters._gaussian_kernel1d(smooth, 0, int(4.0 * smooth + 0.5))
    return float(np.sum(g**2) ** 2)


def one_realisation(args):
    mask_name, order, noise, varmap, integrator, seed = args
    from isoster import IsosterConfig, fit_image

    mask, (x0, y0) = MASKS[mask_name]
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, SHAPE)
    if noise == "white":
        noise_img = SIGMA * white
        corr_1d = None
    else:
        smooth = float(noise.replace("corr", ""))
        noise_img = SIGMA * gaussian_filter(white, smooth) / np.sqrt(corr_norm(smooth))
        corr_1d = gaussian_corr_1d(smooth, radius=6)
    img = sersic(x0, y0) + noise_img
    variance_map = np.full(SHAPE, SIGMA**2) if varmap == "uniform" else None
    cfg = IsosterConfig(
        sma0=10.0,
        maxsma=60.0,
        x0=x0,
        y0=y0,
        sampling_interpolation="bilinear" if order == 1 else "cubic",
        integrator=integrator,
    )
    isos = fit_image(img, mask=mask, config=cfg, variance_map=variance_map)["isophotes"]
    arr = prepare(img, order)
    rows = []
    for iso in isos:
        if iso["sma"] < 1.0 or iso["stop_code"] not in (0, 2):
            continue
        ring = Ring(SHAPE, iso["sma"], iso["eps"], iso["pa"], iso["x0"], iso["y0"], order, mask=mask, corr_1d=corr_1d, variance_map=variance_map)
        if ring.x.size < 8:
            continue
        res = ring_errors(ring, ring.read(arr), integrator=integrator, weighted=False, hac_lags=(8,))
        res.update(
            sma=round(float(iso["sma"]), 6),
            eps=float(iso["eps"]),
            pkg_intens=float(iso["intens"]),
            pkg_err=float(iso["intens_err"]),
            truth_req=float(truth(iso["sma"] * np.sqrt((1 - iso["eps"]) / (1 - EPS_TRUE)))),
            truth_sma=float(truth(iso["sma"])),
        )
        rows.append(res)
    return rows


def summarise(all_rows, n_real):
    by_sma = {}
    for rows in all_rows:
        for r in rows:
            by_sma.setdefault(r["sma"], []).append(r)
    out = []
    for sma in sorted(by_sma):
        recs = by_sma[sma]
        if len(recs) < 0.75 * n_real:
            continue
        val = np.array([r["value"] for r in recs])
        res_req = np.array([r["value"] - r["truth_req"] for r in recs])
        pkg = np.array([r["pkg_intens"] for r in recs])
        entry = {
            "sma": sma,
            "n_realisations": len(recs),
            "n_samples": float(np.mean([r["n"] for r in recs])),
            "actual_vs_sma": float(val.std(ddof=1)),
            "actual_vs_req": float(res_req.std(ddof=1)),
            "actual_package": float(pkg.std(ddof=1)),
            "package_ratio": float(np.median([r["pkg_err"] for r in recs]) / pkg.std(ddof=1)),
            "eps_std": float(np.std([r["eps"] for r in recs], ddof=1)),
            "ratio_vs_sma": {},
            "ratio_vs_req": {},
        }
        methods = [k for k, v in recs[0].items() if k not in ("value", "n", "rms", "sma", "eps", "pkg_intens", "pkg_err", "truth_req", "truth_sma", "sigma_pixel_hat", "mean_sample_var_factor", "redundancy", "trace_H_factor", "median_ratio_R") and isinstance(v, float)]
        for m in methods:
            errs = np.array([r.get(m, np.nan) for r in recs])
            med = np.nanmedian(errs)
            entry["ratio_vs_sma"][m] = float(med / entry["actual_vs_sma"])
            entry["ratio_vs_req"][m] = float(med / entry["actual_vs_req"])
        out.append(entry)
    return out


def build_cases():
    cases = []
    for mask, order, integ in itertools.product(MASKS, (1, 3), ("mean", "median")):
        cases.append((mask, order, "white", "none", integ))
    for mask, order in itertools.product(MASKS, (1, 3)):
        cases.append((mask, order, "white", "uniform", "mean"))
        cases.append((mask, order, "corr0.5", "none", "mean"))
    return cases


if __name__ == "__main__":
    import isoster

    print("isoster from", isoster.__file__, isoster.__version__, flush=True)
    n_real = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    cases = build_cases()
    if len(sys.argv) > 3:
        cases = [c for c in cases if c[0] in sys.argv[3].split(",")]
    from multiprocessing import Pool

    t0 = time.time()
    jobs = []
    for case in cases:
        base_seed = zlib.crc32(repr(case).encode())
        jobs += [(*case, base_seed + k) for k in range(n_real)]
    with Pool(n_proc) as pool:
        flat = pool.map(one_realisation, jobs, chunksize=4)
    results = []
    for i, case in enumerate(cases):
        rows = flat[i * n_real : (i + 1) * n_real]
        results.append({"mask": case[0], "order": case[1], "noise": case[2], "varmap": case[3], "integrator": case[4], "rings": summarise(rows, n_real)})
    path = os.path.join(HERE, f"full_fit_mc_{n_real}.json")
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"{len(cases)} cases x {n_real} realisations, {time.time() - t0:.0f} s; wrote {path}")
