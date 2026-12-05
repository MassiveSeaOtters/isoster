"""U3 (f): what the sigma_bg floor does, measured against the truth (C20).

Run with the checkout under test as the current folder (its isoster is imported first).

Part 1, convergence floor. Single-band Sersic mocks (n 1 and 2.5, eps 0.2 and 0.5, 6 noise
draws, noise sigma 1, outer rings noise-dominated), free fits with the default settings,
with sigma_bg None and sigma_bg = the true noise. Per zone of the truth's signal to noise
per pixel: rings, median |eps - truth|, median |PA - truth| (eps 0.5 only), median centre
offset, median |I - truth| / truth, mean iterations, share of stop code 0 and 2.

Part 2, intensity-error calibration. Geometry fixed at the truth (n 1, eps 0.4), 150 noise
draws; per sma the scatter of the reported intensity over the draws divided by the median
reported intens_err (1 = honest), with and without sigma_bg, cubic and bilinear reads.
"""

import os
import sys
import warnings

import numpy as np
from scipy.special import gammaincinv

sys.path[:0] = [os.getcwd()]
from isoster import IsosterConfig, fit_image  # noqa: E402

warnings.simplefilter("ignore")
SIZE, R_E, I_E, SIGMA, X0, Y0, PA = 201, 20.0, 20.0, 1.0, 100.3, 99.6, 0.7
yy, xx = np.mgrid[:SIZE, :SIZE].astype(float)


def sersic(n, eps):
    dx, dy = xx - X0, yy - Y0
    radius = np.hypot(dx * np.cos(PA) + dy * np.sin(PA), (-dx * np.sin(PA) + dy * np.cos(PA)) / (1 - eps))
    b_n = gammaincinv(2 * n, 0.5)
    return I_E * np.exp(-b_n * ((radius / R_E) ** (1 / n) - 1)), b_n


def pa_difference(pa):
    return abs((pa - PA + np.pi / 2) % np.pi - np.pi / 2)


print(f"isoster from {__import__('isoster').__file__}")
print("Part 1: free fits")
zones = (("S/N > 3", 3.0, np.inf), ("0.3 < S/N < 3", 0.3, 3.0), ("S/N < 0.3", 0.0, 0.3))
for sigma_bg in (None, SIGMA):
    rings = []
    for n in (1.0, 2.5):
        for eps in (0.2, 0.5):
            truth, b_n = sersic(n, eps)
            for seed in range(6):
                image = truth + np.random.default_rng(seed).normal(0.0, SIGMA, truth.shape)
                config = IsosterConfig(x0=100.0, y0=100.0, eps=0.3, pa=0.3, sma0=10.0, maxsma=95.0, sigma_bg=sigma_bg)
                for iso in fit_image(image, None, config)["isophotes"]:
                    if iso["sma"] <= 0:
                        continue
                    true_intens = I_E * np.exp(-b_n * ((iso["sma"] / R_E) ** (1 / n) - 1))
                    rings.append(
                        (
                            true_intens / SIGMA,
                            abs(iso["eps"] - eps),
                            pa_difference(iso["pa"]) if eps == 0.5 else np.nan,
                            np.hypot(iso["x0"] - X0, iso["y0"] - Y0),
                            abs(iso["intens"] - true_intens) / true_intens,
                            iso["niter"],
                            iso["stop_code"],
                        )
                    )
    table = np.array(rings, dtype=float)
    print(f"sigma_bg = {sigma_bg}")
    print(
        f"  {'zone':15s} {'rings':>6} {'|d eps|':>8} {'|d PA|':>8} {'|d ctr|':>8} {'|dI|/I':>8} {'niter':>6} {'stop0':>6} {'stop2':>6}"
    )
    for label, low, high in zones:
        zone = table[(table[:, 0] > low) & (table[:, 0] <= high)]
        print(
            f"  {label:15s} {len(zone):6d} {np.median(zone[:, 1]):8.4f} {np.nanmedian(zone[:, 2]):8.4f}"
            f" {np.median(zone[:, 3]):8.3f} {np.median(zone[:, 4]):8.4f} {zone[:, 5].mean():6.2f}"
            f" {np.mean(zone[:, 6] == 0):6.3f} {np.mean(zone[:, 6] == 2):6.3f}"
        )

print("Part 2: scatter of intens over 150 draws / median intens_err (fixed true geometry)")
truth, _ = sersic(1.0, 0.4)
for interpolation in ("cubic", "bilinear"):
    for sigma_bg in (None, SIGMA):
        config = IsosterConfig(
            x0=X0,
            y0=Y0,
            eps=0.4,
            pa=PA,
            sma0=10.0,
            maxsma=80.0,
            fix_center=True,
            fix_eps=True,
            fix_pa=True,
            sigma_bg=sigma_bg,
            sampling_interpolation=interpolation,
        )
        intens, errors, sma = [], [], None
        for seed in range(150):
            rows = [
                row
                for row in fit_image(truth + np.random.default_rng(seed).normal(0.0, SIGMA, truth.shape), None, config)[
                    "isophotes"
                ]
                if row["sma"] > 0
            ]
            sma = np.array([row["sma"] for row in rows])
            intens.append([row["intens"] for row in rows])
            errors.append([row["intens_err"] for row in rows])
        ratio = np.std(intens, axis=0) / np.median(errors, axis=0)
        picks = [int(np.argmin(abs(sma - target))) for target in (5, 10, 20, 40, 80)]
        print(
            f"  {interpolation:8s} sigma_bg {str(sigma_bg):4s}: "
            + "  ".join(f"sma {sma[k]:5.1f}: {ratio[k]:.2f}" for k in picks)
            + f"  | median over rings {np.median(ratio):.2f}"
        )
