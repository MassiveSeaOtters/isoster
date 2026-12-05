"""Inner rings on a PSF-convolved galaxy: is the no-map (residual-based) error still usable?

Same mock as full_fit_mc.py but the Sersic image is convolved with a Gaussian PSF
of FWHM 3.5 px (about HSC seeing at 0.168"/px) before the noise is added.
Complete rings, white noise sigma=0.5, mean integrator, bilinear and cubic reads,
without and with the (uniform) variance map. All rings with sma >= 1 are kept.
Usage: python full_fit_psf.py [n_realisations] [n_processes]
"""

import json
import os
import sys
import time
import warnings
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter

import full_fit_mc as base
from ring_error_core import Ring, prepare, ring_errors

warnings.simplefilter("ignore")
FWHM = 3.5
SIGNAL = gaussian_filter(base.sersic(100.0, 100.0), FWHM / 2.3548)
# the truth for a convolved image is not the intrinsic profile; vs_req is not used here


def one(args):
    order, varmap, seed = args
    from isoster import IsosterConfig, fit_image

    rng = np.random.default_rng(seed)
    img = SIGNAL + base.SIGMA * rng.normal(0.0, 1.0, base.SHAPE)
    variance_map = np.full(base.SHAPE, base.SIGMA**2) if varmap == "uniform" else None
    cfg = IsosterConfig(sma0=10.0, maxsma=60.0, x0=100.0, y0=100.0, sampling_interpolation="bilinear" if order == 1 else "cubic")
    isos = fit_image(img, config=cfg, variance_map=variance_map)["isophotes"]
    arr = prepare(img, order)
    rows = []
    for iso in isos:
        if iso["sma"] < 1.0 or iso["stop_code"] not in (0, 2):
            continue
        ring = Ring(base.SHAPE, iso["sma"], iso["eps"], iso["pa"], iso["x0"], iso["y0"], order, variance_map=variance_map)
        res = ring_errors(ring, ring.read(arr), hac_lags=(8,))
        res.update(sma=round(float(iso["sma"]), 6), pkg_intens=float(iso["intens"]), pkg_err=float(iso["intens_err"]))
        rows.append(res)
    return rows


if __name__ == "__main__":
    import isoster

    print("isoster from", isoster.__file__, isoster.__version__, flush=True)
    n_real = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    from multiprocessing import Pool

    t0 = time.time()
    cases = [(1, "none"), (3, "none"), (1, "uniform"), (3, "uniform")]
    jobs = [(o, v, zlib.crc32(repr((o, v, "psf")).encode()) + k) for o, v in cases for k in range(n_real)]
    with Pool(n_proc) as pool:
        flat = pool.map(one, jobs, chunksize=4)
    out = {}
    print(f"PSF FWHM {FWHM} px, {n_real} realisations per case; ratio = median(error)/std(value) at fixed sma")
    for i, (o, v) in enumerate(cases):
        by = {}
        for rows in flat[i * n_real : (i + 1) * n_real]:
            for r in rows:
                by.setdefault(r["sma"], []).append(r)
        print(f"order {o} map={v}")
        out[f"o{o}_{v}"] = []
        for sma in sorted(by):
            recs = by[sma]
            if len(recs) < 0.75 * n_real:
                continue
            val = np.array([r["value"] for r in recs])
            pkg = np.array([r["pkg_intens"] for r in recs])
            std = val.std(ddof=1)
            line = {"sma": sma, "n_realisations": len(recs), "package": float(np.median([r["pkg_err"] for r in recs]) / pkg.std(ddof=1))}
            for m in ("exact_white", "exact_white_geom", "exact_map", "exact_map_geom"):
                if m in recs[0]:
                    line[m] = float(np.median([r[m] for r in recs]) / std)
            out[f"o{o}_{v}"].append(line)
            if sma < 16 or abs(sma - 25.9) < 0.5 or abs(sma - 50.5) < 0.5:
                print("   " + " ".join(f"{k} {val:.2f}" if isinstance(val, float) else f"{k} {val}" for k, val in line.items()))
    with open(os.path.join(base.HERE, f"full_fit_psf_{n_real}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{time.time() - t0:.0f} s")
