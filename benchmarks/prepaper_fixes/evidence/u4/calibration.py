"""Noise-draw calibration of intens_err_with_geometry (U4): reported over actual scatter.

Full fits (geometry refitted on every draw) of the reviewer's mock: Sersic n = 1.5,
r_e = 15, I_e = 100, eps 0.4, PA 0.6 on 201x201, white noise sigma 0.5,
IsosterConfig(sma0=10, maxsma=60), rings 15 < sma < 60 with stop code 0 or 2 present in
at least 75 % of the draws. Per ring: actual = standard deviation of the reported
``intens`` over the draws (at fixed sma); reported = median of the column over the draws.
Printed: the median of the per-ring ratios and their range, for the new column and for
``intens_err``.

Fixed geometry: forced photometry of a flat image (white noise 1) at the true ellipse,
sma 3, 12 and 50, where only the shared-pixel part enters.

Usage: uv run --extra dev python calibration.py [draws] [processes]
"""

import itertools
import json
import sys
import time
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[4] / "outputs/benchmark_prepaper_fixes/rerun/u4"
HERE.mkdir(parents=True, exist_ok=True)
SHAPE = (201, 201)
yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
MASKS = {
    "complete": (None, (100.0, 100.0)),
    "star": (np.hypot(xx - 130, yy - 100) < 8, (100.0, 100.0)),
    "quarter": ((xx > 100) & (yy > 100), (100.0, 100.0)),
    "half": (xx < 100, (100.0, 100.0)),
    "edge": (None, (30.0, 100.0)),
}
VARIANTS = {
    "mean": ("mean", False, {}),
    "mean+map": ("mean", True, {}),
    "median": ("median", False, {}),
    # Fit options the research note did not test: eccentric-anomaly sampling, and the ISOFIT
    # in-loop fit (the geometry solve carries the higher harmonics).
    "mean_ea": ("mean", False, {"use_eccentric_anomaly": True}),
    "mean_isofit": ("mean", False, {"simultaneous_harmonics": True, "isofit_mode": "in_loop"}),
}
BASE_VARIANTS = ("mean", "mean+map", "median")


def mock(x0, y0, seed):
    dx, dy = xx - x0, yy - y0
    major = dx * np.cos(0.6) + dy * np.sin(0.6)
    minor = -dx * np.sin(0.6) + dy * np.cos(0.6)
    radius = np.hypot(major, minor / 0.6)
    image = 100.0 * np.exp(-2.6741 * ((radius / 15.0) ** (1 / 1.5) - 1.0))
    return image + np.random.default_rng(seed).normal(0.0, 0.5, SHAPE)


def full_fit(job):
    mask_name, interpolation, variant, seed = job
    from isoster import IsosterConfig, fit_image

    warnings.simplefilter("ignore")
    mask, (x0, y0) = MASKS[mask_name]
    integrator, use_map, options = VARIANTS[variant]
    config = IsosterConfig(
        sma0=10.0, maxsma=60.0, x0=x0, y0=y0, sampling_interpolation=interpolation, integrator=integrator, **options
    )
    variance_map = np.full(SHAPE, 0.25) if use_map else None
    rows = fit_image(mock(x0, y0, seed), mask=mask, config=config, variance_map=variance_map)["isophotes"]
    return [
        (round(float(r["sma"]), 6), float(r["intens"]), float(r["intens_err_with_geometry"]), float(r["intens_err"]))
        for r in rows
        if 15.0 < r["sma"] < 60.0 and r["stop_code"] in (0, 2)
    ]


def fixed_geometry(job):
    sma, interpolation, variant, seed = job
    from isoster.fitting import extract_forced_photometry
    from isoster.sampling import prepare_sampling_image

    integrator, use_map, _ = VARIANTS[variant]
    size = int(2 * sma) + 21
    image = 100.0 + np.random.default_rng(seed).normal(0.0, 1.0, (size, size))
    sampling_image, order = prepare_sampling_image(image, interpolation)
    row = extract_forced_photometry(
        image, None, size / 2 - 0.3, size / 2 + 0.2, sma, 0.35, 0.6, integrator=integrator,
        variance_map=np.ones((size, size)) if use_map else None, sampling_image=sampling_image,
        interpolation_order=order,
    )  # fmt: skip
    return [(sma, float(row["intens"]), float(row["intens_err_with_geometry"]), float(row["intens_err"]))]


def summarise(per_draw, draws, min_presence=0.75):
    by_sma = {}
    for rows in per_draw:
        for sma, value, error, old_error in rows:
            by_sma.setdefault(sma, []).append((value, error, old_error))
    new, old = [], []
    for records in by_sma.values():
        if len(records) < min_presence * draws:
            continue
        values, errors, old_errors = (np.array(column) for column in zip(*records))
        actual = values.std(ddof=1)
        new.append(np.median(errors) / actual)
        old.append(np.median(old_errors) / actual)
    if not new:
        return {"rings": 0, "new": [np.nan] * 3, "intens_err": np.nan}
    return {
        "rings": len(new),
        "new": [float(np.median(new)), float(min(new)), float(max(new))],
        "intens_err": float(np.median(old)),
    }


def run(pool, worker, cases, draws):
    jobs = [(*case, zlib.crc32(repr(case).encode()) + k) for case in cases for k in range(draws)]
    flat = pool.map(worker, jobs, chunksize=4)
    return {case: summarise(flat[i * draws : (i + 1) * draws], draws) for i, case in enumerate(cases)}


if __name__ == "__main__":
    import isoster

    print(f"isoster at {isoster.__file__} ({isoster.__version__})", flush=True)
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    started = time.time()
    results = {}
    with Pool(processes) as pool:
        print(f"Full fits, {draws} draws each: reported / actual, median over rings [range]; intens_err for contrast")
        cases = list(itertools.product(MASKS, ("bilinear", "cubic"), BASE_VARIANTS))
        cases += list(itertools.product(("complete", "quarter"), ("cubic",), ("mean_ea", "mean_isofit")))
        for case, summary in run(pool, full_fit, cases, draws).items():
            new = summary["new"]
            print(
                f"  {case[0]:<9} {case[1]:<9} {case[2]:<9} rings {summary['rings']:>2}: "
                f"{new[0]:.2f} [{new[1]:.2f}-{new[2]:.2f}]   intens_err {summary['intens_err']:.2f}"
            )
            results["full " + " ".join(case)] = summary
        print(f"Fixed geometry (forced photometry, flat image), {2 * draws} draws each")
        cases = list(itertools.product((3.0, 12.0, 50.0), ("bilinear", "cubic"), BASE_VARIANTS))
        for case, summary in run(pool, fixed_geometry, cases, 2 * draws).items():
            print(
                f"  sma {case[0]:>4} {case[1]:<9} {case[2]:<9}: {summary['new'][0]:.2f}   "
                f"intens_err {summary['intens_err']:.2f}"
            )
            results[f"fixed {case[0]} {case[1]} {case[2]}"] = summary
    (HERE / f"calibration_{draws}.json").write_text(json.dumps(results, indent=1))
    print(f"{time.time() - started:.0f} s; wrote {HERE / f'calibration_{draws}.json'}")
