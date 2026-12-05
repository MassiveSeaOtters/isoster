"""Noise-draw calibration of intens_err_with_geometry on inner rings and partial edge rings.

For each configuration: N noise draws of one model, the same sma grid; at each sma, the
actual scatter of `intens` across draws vs the median reported intens_err and
intens_err_with_geometry (rows with stop codes 0/2 only)."""
import sys
import warnings
from collections import defaultdict
import numpy as np
import isoster
from isoster import IsosterConfig, fit_image

print(isoster.__version__, isoster.__file__)
warnings.simplefilter("ignore")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def model(size=121, cx=None, cy=None, eps=0.4, pa=0.5, re=10.0):
    yy, xx = np.mgrid[:size, :size].astype(float)
    cx = (size - 1) / 2 if cx is None else cx
    cy = (size - 1) / 2 if cy is None else cy
    dx, dy = xx - cx, yy - cy
    xm = dx * np.cos(pa) + dy * np.sin(pa)
    ym = -dx * np.sin(pa) + dy * np.cos(pa)
    r = np.hypot(xm, ym / (1 - eps))
    return 100 * np.exp(-1.678 * (r / re - 1))


def calibrate(label, clean, cfg, sma_filter):
    by_sma = defaultdict(lambda: {"I": [], "e": [], "g": []})
    for seed in range(N):
        img = clean + np.random.default_rng(1000 + seed).normal(0, 1.0, clean.shape)
        res = fit_image(img, None, cfg)
        for r in res["isophotes"]:
            if r["sma"] == 0 or r["stop_code"] not in (0, 2) or not sma_filter(r["sma"]):
                continue
            key = round(float(r["sma"]), 4)
            by_sma[key]["I"].append(r["intens"])
            by_sma[key]["e"].append(r["intens_err"])
            by_sma[key]["g"].append(r["intens_err_with_geometry"])
    print(f"--- {label}  (N={N})")
    print("    sma  n   actual_std  med_intens_err  med_err_geom  geom/actual")
    for key in sorted(by_sma):
        d = by_sma[key]
        if len(d["I"]) < max(10, N // 2):
            continue
        actual = np.std(d["I"], ddof=1)
        g = np.nanmedian(d["g"])
        print(f"{key:7.2f} {len(d['I']):3d} {actual:11.4g} {np.median(d['e']):15.4g} {g:13.4g} {g / actual:11.3g}")


clean = model()
calibrate("centred, cubic (default), inner rings", clean, IsosterConfig(sma0=10, maxsma=30), lambda s: s < 3 or 9 < s < 12)
calibrate("centred, bilinear, inner rings", clean, IsosterConfig(sma0=10, maxsma=30, sampling_interpolation="bilinear"), lambda s: s < 3 or 9 < s < 12)
edge = model(cx=100, cy=60)
calibrate("edge galaxy, ISOFIT in_loop [3,4,5,6], outer", edge,
          IsosterConfig(x0=100, y0=60, sma0=10, maxsma=60, fflag=0.7, isofit_mode="in_loop", simultaneous_harmonics=True, harmonic_orders=[3, 4, 5, 6]),
          lambda s: s > 20)
calibrate("edge galaxy, default, outer", edge, IsosterConfig(x0=100, y0=60, sma0=10, maxsma=60, fflag=0.7), lambda s: s > 20)
