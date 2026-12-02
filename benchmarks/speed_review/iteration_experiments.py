"""Fewer forced iterations and the all-parameter update: time, iteration count, shift from the default fit.

uv run python benchmarks/speed_review/iteration_experiments.py JOBS.pkl
"""

import pickle
import sys
import time
import warnings

import numpy as np

from isoster import fit_image
from isoster.config import IsosterConfig

warnings.simplefilter("ignore")
jobs = pickle.load(open(sys.argv[1], "rb"))


def run_all(**over):
    fits, times = [], []
    for image, mask, variance, start in jobs:
        cfg = IsosterConfig(**start, **over)
        best = 1e9
        for _ in range(3):
            t = time.perf_counter()
            r = fit_image(image, mask=mask, config=cfg)
            best = min(best, time.perf_counter() - t)
        fits.append(r["isophotes"])
        times.append(best)
    return fits, np.array(times)


ref, t_ref = run_all()
arms = {
    "minit=6 (default; 7 iterations forced)": {},
    "minit=5 (6 forced, the photutils reading of 6)": {"minit": 5},
    "minit=3": {"minit": 3},
    "minit=2": {"minit": 2},
    "minit=1 (2 forced)": {"minit": 1},
    "simultaneous update, damping 0.5, minit=6": {"geometry_update_mode": "simultaneous", "geometry_damping": 0.5},
    "simultaneous update, damping 0.5, minit=1": {
        "geometry_update_mode": "simultaneous",
        "geometry_damping": 0.5,
        "minit": 1,
    },
}
for name, over in arms.items():
    fits, t = run_all(**over)
    nit, stops, d = [], [], {k: [] for k in ("intens", "eps", "pa", "x0")}
    abs_eps, abs_pa, rel_int, changed, n_match = [], [], [], 0, 0
    for a, b in zip(ref, fits):
        for ra, rb in zip(a, b):
            nit.append(rb["niter"])
            stops.append(rb["stop_code"])
            if ra["sma"] != rb["sma"]:
                continue
            n_match += 1
            if ra["stop_code"] != rb["stop_code"]:
                changed += 1
            if ra["stop_code"] == 0 and rb["stop_code"] == 0 and ra["sma"] > 0:
                for k in d:
                    e = ra.get(k + "_err", 0.0)
                    if e and np.isfinite(e) and e > 0:
                        dv = rb[k] - ra[k]
                        if k == "pa":
                            dv = (dv + np.pi / 2) % np.pi - np.pi / 2
                        d[k].append(abs(dv) / e)
                abs_eps.append(abs(rb["eps"] - ra["eps"]))
                rel_int.append(abs(rb["intens"] / ra["intens"] - 1))
    stops = np.array(stops)
    print(
        f"{name}\n   time: median {np.median(t) * 1e3:5.1f} ms, ratio to default (median of per-galaxy ratios) {np.median(t / t_ref):.2f}; iterations/ring {np.mean(nit):.2f}; "
        f"stop codes 0/2/-1: {(stops == 0).sum()}/{(stops == 2).sum()}/{(stops == -1).sum()}; rings whose stop code changed {changed}/{n_match}"
    )
    print(
        "   shift from default in units of the reported 1-sigma error, median / 95th percentile: "
        + "; ".join(f"{k} {np.median(v):.3f}/{np.percentile(v, 95):.2f}" for k, v in d.items())
        + f"\n   |d eps| median {np.median(abs_eps):.1e} 95% {np.percentile(abs_eps, 95):.1e}; |d I|/I median {np.median(rel_int):.1e} 95% {np.percentile(rel_int, 95):.1e}"
    )
