"""Does the U2 error model move a regularized fit? Run from a checkout; prints and writes JSON.

The outer and central regularizations measure geometry steps against sigma_amp,
the noise of a geometry-harmonic amplitude, which U2 recomputes from each
band's own noise. Fits a two-band mock with both regularizations on, in four
error settings, and saves the geometry per ring.
"""
import json
import os
import sys
import warnings

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tests", "multiband")]
from test_error_model_mb import TRUTH, galaxy  # noqa: E402

from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

warnings.simplefilter("ignore")
SETTINGS = {
    "ols_equal_noise": dict(noises=(0.5, 0.5)),
    "ols_noise_contrast": dict(noises=(0.05, 2.0)),
    "wls_equal_weights": dict(noises=(0.05, 2.0), variance=True),
    "wls_weights_1_5": dict(noises=(0.05, 2.0), variance=True, band_weights={"g": 1.0, "r": 5.0}),
}
out = {}
for name, spec in SETTINGS.items():
    images = [galaxy(a, s, seed=40 + b) for b, (a, s) in enumerate(zip((100.0, 200.0), spec["noises"]))]
    variances = [np.full(images[0].shape, s**2) for s in spec["noises"]] if spec.get("variance") else None
    cfg = IsosterConfigMB(
        bands=["g", "r"], reference_band="g", x0=TRUTH["x0"], y0=TRUTH["y0"], eps=0.2, pa=0.3,
        sma0=10.0, maxsma=55.0, use_outer_center_regularization=True, use_central_regularization=True,
        band_weights=spec.get("band_weights"),
    )
    rows = [r for r in fit_image_multiband(images, None, cfg, variance_maps=variances)["isophotes"] if r["sma"] > 0]
    out[name] = {k: [float(r[k]) for r in rows] for k in ("sma", "x0", "y0", "eps", "pa", "intens_g", "eps_err")}
    print(f"{name:<20} rings={len(rows)} eps at sma~{rows[-1]['sma']:.1f}: {rows[-1]['eps']:.5f}")
with open(sys.argv[1], "w") as handle:
    json.dump(out, handle)
