"""Trace the reported iteration of the bad ring in mb_last_ring_leak.py (sma 74).

Wraps fitting_mb._best_iteration_row to print, for rings with sma > 70, the band
geometry scale (all ones = the first iteration, solved in raw flux units), the
reported intercepts and the shared geometry coefficients.
"""
import numpy as np
from common_new import banner, sersic
import isoster.multiband.fitting_mb as fmb
from isoster.multiband import IsosterConfigMB, fit_image_multiband

banner()
SHAPE = (201, 201)
base_img, truth = sersic(SHAPE, noise=0.0)
rng = np.random.default_rng(21)
scales = {"g": 1e-3, "r": 1.0, "i": 1e3}
images = [base_img * s + rng.normal(0, 0.5 * s, SHAPE) for s in scales.values()]

orig = fmb._best_iteration_row


def traced(**kw):
    if kw["sma"] > 70:
        c = np.asarray(kw["coeffs"])
        print(f"sma {kw['sma']:.2f}: band_geometry_scale={np.round(kw['band_geometry_scale'], 6).tolist()} "
              f"intercepts={c[:3].tolist()} shared A1,B1,A2,B2={np.round(c[3:7], 4).tolist()} n_samples={len(kw['angles'])}")
    return orig(**kw)


fmb._best_iteration_row = traced
cfg = IsosterConfigMB(bands=list(scales), reference_band="g", sma0=10.0, maxsma=80.0, eps=0.3, pa=0.5)
res = fit_image_multiband(images, config=cfg)
iso = res["isophotes"][-1]
print("reported:", {b: iso[f"intens_{b}"] for b in scales}, "truth:", {b: truth(iso["sma"]) * s for b, s in scales.items()})
