"""Where the bare default fit spends its time: wall time, call counts, per-ring time, cProfile.

    uv run python benchmarks/speed_review/profile_bare_fit.py JOBS.pkl [var]

JOBS.pkl holds the cutouts written by ``benchmarks/harmonic_gradient/sga_bare_fit.py jobs``;
``var`` fits with the variance map.
"""

import cProfile
import pickle
import pstats
import sys
import time
import warnings

import numpy as np

import isoster
import isoster.driver as D
import isoster.fitting as F
import isoster.sampling as S
from isoster import fit_image
from isoster.config import IsosterConfig

warnings.simplefilter("ignore")
jobs = pickle.load(open(sys.argv[1], "rb"))
use_var = len(sys.argv) > 2 and sys.argv[2] == "var"
print("isoster", isoster.__version__, "galaxies", len(jobs), "variance", use_var)
print(
    "image sizes (px):",
    sorted({j[0].shape for j in jobs})[:3],
    "... median side",
    np.median([j[0].shape[0] for j in jobs]),
)


def run(j):
    image, mask, variance, start = j
    return fit_image(image, mask=mask, config=IsosterConfig(**start), variance_map=variance if use_var else None)


for j in jobs[:3]:
    run(j)  # warm up
# A. wall time
per = []
for j in jobs:
    runs = []
    for _ in range(5):
        t = time.perf_counter()
        run(j)
        runs.append(time.perf_counter() - t)
    per.append(min(runs))
per = np.array(per)
print(
    f"A. wall: median {np.median(per) * 1e3:.1f} ms  sum {per.sum() * 1e3:.0f} ms  min {per.min() * 1e3:.1f} max {per.max() * 1e3:.1f}"
)

# B. counts and per-ring time
ring_log, read_log = [], []
orig_fit, orig_ext = F.fit_isophote, S.extract_isophote_data
state = {"reads": 0, "samples": 0}


def ext(*a, **k):
    d = orig_ext(*a, **k)
    state["reads"] += 1
    state["samples"] += max(64, int(2 * np.pi * a[4]))
    return d


def counted_kernel(kernel):
    """Count the ring a compiled call reads; ``sma`` is argument 8 of both kernels."""

    def call(*a):
        state["reads"] += 1
        state["samples"] += max(64, int(2 * np.pi * a[8]))
        return kernel(*a)

    return call


def fit(*a, **k):
    state["reads"] = 0
    state["samples"] = 0
    t = time.perf_counter()
    r = orig_fit(*a, **k)
    dt = time.perf_counter() - t
    ring_log.append(
        (
            a[2],
            r["niter"],
            r["stop_code"],
            state["reads"],
            state["samples"],
            dt,
            bool(k.get("going_inwards", False)),
            k.get("interpolation_order", 1),
        )
    )
    return r


F.extract_isophote_data = ext
F.ring_loop = None  # this script profiles the Python loop, whose reads it can count
D.fit_isophote = fit
kernels = {name: getattr(F, name, None) for name in ("ring_iteration", "read_clipped_ring_samples")}
for name, kernel in kernels.items():
    if kernel is not None:
        setattr(F, name, counted_kernel(kernel))
tot = 0.0
pre = 0.0
for j in jobs:
    t = time.perf_counter()
    run(j)
    tot += time.perf_counter() - t
    t = time.perf_counter()
    S.prepare_sampling_image(j[0], "cubic")
    pre += time.perf_counter() - t
F.extract_isophote_data = orig_ext
D.fit_isophote = orig_fit
for name, kernel in kernels.items():
    if kernel is not None:
        setattr(F, name, kernel)
L = np.array(ring_log, dtype=float)
sma, niter, stop, reads, samples, dt = L[:, 0], L[:, 1], L[:, 2], L[:, 3], L[:, 4], L[:, 5]
print(
    f"B. rings {len(L)} ({len(L) / len(jobs):.1f}/galaxy)  iterations {niter.sum():.0f} ({niter.mean():.2f}/ring, median {np.median(niter):.0f})"
)
print(
    f"   ring reads {reads.sum():.0f} ({reads.mean():.2f}/ring)  samples read {samples.sum():.0f} ({samples.sum() / reads.sum():.0f}/read)"
)
print(
    f"   time inside fit_isophote {dt.sum() * 1e3:.0f} ms of {tot * 1e3:.0f} ms instrumented total; spline prefilter {pre * 1e3:.0f} ms"
)
print("   stop codes:", {int(c): int((stop == c).sum()) for c in np.unique(stop)})
print("   time share by stop code:", {int(c): round(dt[stop == c].sum() / dt.sum(), 3) for c in np.unique(stop)})
print(
    "   iterations share by stop code:",
    {int(c): round(niter[stop == c].sum() / niter.sum(), 3) for c in np.unique(stop)},
)
print(
    "   niter histogram:",
    {
        f"{lo}-{hi}": int(((niter >= lo) & (niter <= hi)).sum())
        for lo, hi in [(1, 5), (6, 10), (11, 20), (21, 49), (50, 50)]
    },
)
print(
    "   time share by niter :",
    {
        f"{lo}-{hi}": round(dt[(niter >= lo) & (niter <= hi)].sum() / dt.sum(), 3)
        for lo, hi in [(1, 5), (6, 10), (11, 20), (21, 49), (50, 50)]
    },
)
for lo, hi in [(0, 3), (3, 10), (10, 30), (30, 100), (100, 1e9)]:
    m = (sma >= lo) & (sma < hi)
    if m.any():
        print(
            f"   sma {lo:>3}-{hi:<6g}: rings {m.sum():4d} time share {dt[m].sum() / dt.sum():.3f} iters/ring {niter[m].mean():5.1f} reads/ring {reads[m].mean():5.1f} us/read {dt[m].sum() / reads[m].sum() * 1e6:6.1f} samples/read {samples[m].sum() / reads[m].sum():6.0f}"
        )
print(
    f"   time per ring read overall: {dt.sum() / reads.sum() * 1e6:.1f} us; per sample {dt.sum() / samples.sum() * 1e9:.0f} ns"
)

# C. cProfile
pr = cProfile.Profile()
pr.enable()
for j in jobs:
    run(j)
pr.disable()
st = pstats.Stats(pr)
st.sort_stats("tottime").print_stats(32)
