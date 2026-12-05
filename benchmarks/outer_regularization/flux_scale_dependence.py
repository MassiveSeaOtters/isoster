"""Outer regularization: is the fit unchanged when the image is multiplied by a constant?

An exponential mock with Gaussian noise is fitted at flux scales 1, 0.001 and 1000. For each
case the script prints the largest change of x0, y0, eps and pa against the unscaled fit, and the
largest of the four. Cases: the outer regularization off and on (ordinary least squares), on with
a variance map (the variance is scaled with the image). A last line per case gives the largest
change of the unscaled fit against the unscaled free fit, to show that the setting changes this
fit at all. (The central regularization at its defaults does not change this mock's fit; its
flux-scale test is ``tests/unit/test_regularization_scale_free.py``.)

Usage:
    uv run python benchmarks/outer_regularization/flux_scale_dependence.py
"""

import warnings

import numpy as np

import isoster
from isoster import fit_image
from isoster.config import IsosterConfig

NOISE_SIGMA = 0.05
CASES = (
    ("outer regularization off", {}, False),
    ("outer regularization on", {"use_outer_center_regularization": True}, False),
    ("outer regularization on, variance map", {"use_outer_center_regularization": True}, True),
)

warnings.simplefilter("ignore", UserWarning)  # the outer regularization announces geometry_convergence
print(f"isoster {isoster.__version__} from {isoster.__file__}")
rng = np.random.default_rng(3)
n = 401
y, x = np.mgrid[:n, :n] - 200.0
pa = 0.6
xr, yr = x * np.cos(pa) + y * np.sin(pa), -x * np.sin(pa) + y * np.cos(pa)
r = np.hypot(xr, yr / 0.7)
base = 100.0 * np.exp(-r / 25.0) + rng.normal(0, NOISE_SIGMA, (n, n))
unscaled_off = None
for label, overrides, use_variance_map in CASES:
    out = {}
    for scale in (1.0, 1e-3, 1e3):
        cfg = IsosterConfig(x0=200, y0=200, sma0=10, eps=0.2, pa=0.5, maxsma=180, **overrides)
        variance = np.full(base.shape, (NOISE_SIGMA * scale) ** 2) if use_variance_map else None
        res = fit_image(base * scale, None, cfg, variance_map=variance)
        iso = res["isophotes"]
        out[scale] = np.array([[i["sma"], i["x0"], i["y0"], i["eps"], i["pa"]] for i in iso])
    ref = out[1.0]
    if unscaled_off is None:
        unscaled_off = ref
    for scale in (1e-3, 1e3):
        o = out[scale]
        m = min(len(o), len(ref))
        d = np.abs(o[:m, 1:] - ref[:m, 1:]).max(axis=0)
        frozen = int(np.sum(np.all(np.diff(o[o[:, 0] > 10][:, 1:], axis=0) == 0, axis=1)))
        print(
            f"{label}, image x {scale:g}: rings {len(o)} vs {len(ref)}; largest change in x0,y0,eps,pa = "
            f"{d[0]:.3g} {d[1]:.3g} {d[2]:.3g} {d[3]:.3g} (largest {d.max():.2g}); "
            f"outward rings with geometry identical to the previous ring: {frozen}"
        )
    m = min(len(ref), len(unscaled_off))
    d = np.abs(ref[:m, 1:] - unscaled_off[:m, 1:]).max(axis=0)
    print(
        f"{label}, image x 1, against the free fit: largest change in x0,y0,eps,pa = "
        f"{d[0]:.3g} {d[1]:.3g} {d[2]:.3g} {d[3]:.3g}"
    )
