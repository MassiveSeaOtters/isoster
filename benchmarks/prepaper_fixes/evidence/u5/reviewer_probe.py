"""U5: the reviewer's probe cases (research exp15 single-band, exp12 part 2 multi-band).

Sersic n 1.5, r_e 15 px, 201 x 201 px, PA 0.3, noise 0.5 (S/N 200 at r_e), oversample 1,
seed 1, maxsma 80, default start (eps 0.2, PA 0). Single-band with the default centre, which
since U3b is (w - 1) / 2 = 100, the true centre (the research ran with w / 2 = 100.5).
Multi-band g = image, r = 2 x image (as exp12): default, true centre given, variance maps.
Reports usable rings and the median eps at sma >= 20.

usage: reviewer_probe.py
"""

import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import u5_common as uc  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402


def describe(res):
    good = [i for i in uc.rings(res) if i["stop_code"] in (0, 1, 2)]
    outer = [i["eps"] for i in good if i["sma"] >= 20]
    if res.get("first_isophote_failure"):
        return "FIRST-ISOPHOTE FAILURE"
    tag = " (rescued)" if res.get("first_isophote_moment_rescue") else ""
    return f"{len(good)} rings, eps(sma>=20) {np.median(outer):.3f}{tag}"


uc.banner("reviewer_probe.py")
print("single-band (exp15 cases)")
for true_eps in (0.6, 0.7, 0.8, 0.85, 0.9):
    img, sigma, truth = uc.make_galaxy("sersic", eps=true_eps, pa=0.3, n=1.5, r_e=15.0, snr=200.0, oversample=1, seed=1)
    res = uc.run_fit(img, dict(maxsma=80.0))
    res_var = uc.run_fit(img, dict(maxsma=80.0), variance_map=np.full(img.shape, sigma**2))
    print(f"  true eps {true_eps}: default: {describe(res)} | variance map: {describe(res_var)}")

print("multi-band, g = image, r = 2 x image (exp12 part 2 cases)")
for true_eps in (0.7, 0.8, 0.9):
    img, sigma, truth = uc.make_galaxy("sersic", eps=true_eps, pa=0.3, n=1.5, r_e=15.0, snr=200, oversample=1)
    row = []
    for label, kw, var in (
        ("default", {}, None),
        ("true centre", dict(x0=truth["x0"], y0=truth["y0"]), None),
        ("variance maps", {}, [np.full(img.shape, sigma**2), np.full(img.shape, 4 * sigma**2)]),
    ):
        cfg = IsosterConfigMB(bands=["g", "r"], reference_band="g", maxsma=80.0, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mb = fit_image_multiband([img, img * 2], config=cfg, variance_maps=var)
        row.append(f"{label}: {describe(mb)}")
    print(f"  true eps {true_eps}: " + " | ".join(row))
