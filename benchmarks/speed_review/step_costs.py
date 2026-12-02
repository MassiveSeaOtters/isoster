"""Cost of each step of one iteration at realistic ring sizes, and of the compiled ring iteration.

uv run python benchmarks/speed_review/step_costs.py JOBS.pkl
"""

import pickle
import sys
import timeit
import warnings

import numpy as np
from scipy.ndimage import map_coordinates

import isoster.fitting as F
import isoster.sampling as S
from isoster._shared import _std
from isoster.numba_kernels import build_harmonic_matrix, compute_ellipse_coords, harmonic_model
from isoster.numba_kernels import ring_iteration as _ring_iteration


def ring_iteration(coef, mask, x0, y0, sma, eps, pa, sclip, nclip):
    result = _ring_iteration(coef, 3, mask, True, coef, False, x0, y0, sma, eps, pa, sclip, sclip, nclip)
    return result[0], result[1], result[3], result[4], result[5], result[6]


warnings.simplefilter("ignore")
jobs = pickle.load(open(sys.argv[1], "rb"))
image, mask, variance, start = jobs[20]
mask = S.mask_non_finite_pixels(image, mask, "cubic")
coef, order = S.prepare_sampling_image(image, "cubic")
x0, y0, eps, pa = start["x0"], start["y0"], start["eps"], start["pa"]
print("cutout", image.shape, "start", {k: round(v, 2) for k, v in start.items()})


def us(f, number=3000):
    return min(timeit.repeat(f, number=number, repeat=5)) / number * 1e6


ring_iteration(coef, mask, x0, y0, 5.0, eps, pa, 3.0, 1)
for sma in (5.0, 57.0, 160.0):
    if sma * 1.1 > min(image.shape) / 2:
        continue
    n = max(64, int(2 * np.pi * sma))
    x, y, psi, phi = compute_ellipse_coords(n, sma, eps, pa, x0, y0, False)
    coords = np.empty((2, n))
    coords[0] = y
    coords[1] = x
    out = np.empty(n)
    d = S.extract_isophote_data(coef, mask, x0, y0, sma, eps, pa, interpolation_order=3)
    ang, val = d.angles, d.intens
    A = build_harmonic_matrix(ang)
    c5 = np.linalg.lstsq(A, val, rcond=None)[0]
    valid = np.isfinite(val)
    rows = {}
    rows["ring read, whole (extract_isophote_data)"] = us(
        lambda: S.extract_isophote_data(coef, mask, x0, y0, sma, eps, pa, interpolation_order=3)
    )
    rows["  ellipse coordinates"] = us(lambda: compute_ellipse_coords(n, sma, eps, pa, x0, y0, False))
    rows["  cubic read, scipy map_coordinates"] = us(
        lambda: map_coordinates(coef, coords, order=3, mode="constant", cval=np.nan, prefilter=False)
    )
    rows["  mask lookup"] = us(lambda: S._nearest_pixel_is_masked(mask, x, y))
    rows["sigma clip (1 pass)"] = us(lambda: F.sigma_clip(ang, val, 3.0, 1))
    rows["five-term fit, whole (fit_first_and_second_harmonics)"] = us(
        lambda: F.fit_first_and_second_harmonics(ang, val)
    )
    rows["  design matrix"] = us(lambda: build_harmonic_matrix(ang))
    rows["  numpy lstsq"] = us(lambda: np.linalg.lstsq(A, val, rcond=None))
    rows["  inverse of A^T A"] = us(lambda: np.linalg.inv(np.dot(A.T, A)))

    def normal():
        ata = A.T @ A
        inv = np.linalg.inv(ata)
        return inv @ (A.T @ val), inv

    rows["  alternative: normal equations, one inverse"] = us(normal)
    rows["model + rms"] = us(lambda: _std(val - harmonic_model(ang, c5)))
    rows["compiled iteration: read + mask + clip + fit + rms"] = us(
        lambda: ring_iteration(coef, mask, x0, y0, sma, eps, pa, 3.0, 1)
    )
    pa_, pv, nt, pc, pinv, prms = ring_iteration(coef, mask, x0, y0, sma, eps, pa, 3.0, 0)
    print(f"\nsma {sma:g} px, {n} samples, {ang.size} valid")
    for k, v in rows.items():
        print(f"  {v:7.1f} us  {k}")
    if pv.size == val.size:
        print(
            f"  compiled read vs scipy: identical samples {np.count_nonzero(pv == val)}/{val.size}, max |diff|/|value| {np.max(np.abs(pv - val) / np.abs(val)):.1e}"
        )
        print(f"  compiled fit vs lstsq: max |coefficient diff| / rms {np.max(np.abs(pc - c5)) / prms:.1e}")
    else:
        print("  compiled kept", pv.size, "samples, scipy", val.size)
