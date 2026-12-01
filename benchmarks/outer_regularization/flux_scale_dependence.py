"""Outer regularization: is the fit unchanged when the image is multiplied by a constant?"""

import numpy as np

from isoster import fit_image
from isoster.config import IsosterConfig

rng = np.random.default_rng(3)
n = 401
y, x = np.mgrid[:n, :n] - 200.0
pa = 0.6
xr, yr = x * np.cos(pa) + y * np.sin(pa), -x * np.sin(pa) + y * np.cos(pa)
r = np.hypot(xr, yr / 0.7)
base = 100.0 * np.exp(-r / 25.0) + rng.normal(0, 0.05, (n, n))
for reg in (False, True):
    out = {}
    for scale in (1.0, 1e-3, 1e3):
        cfg = IsosterConfig(x0=200, y0=200, sma0=10, eps=0.2, pa=0.5, maxsma=180, use_outer_center_regularization=reg)
        res = fit_image(base * scale, None, cfg)
        iso = res["isophotes"]
        out[scale] = np.array([[i["sma"], i["x0"], i["y0"], i["eps"], i["pa"]] for i in iso])
    ref = out[1.0]
    for scale in (1e-3, 1e3):
        o = out[scale]
        m = min(len(o), len(ref))
        d = np.abs(o[:m, 1:] - ref[:m, 1:]).max(axis=0)
        frozen = int(np.sum(np.all(np.diff(o[o[:, 0] > 10][:, 1:], axis=0) == 0, axis=1)))
        print(
            f"regularization={reg} image x {scale:g}: rings {len(o)} vs {len(ref)}; largest change in x0,y0,eps,pa = "
            f"{d[0]:.3g} {d[1]:.3g} {d[2]:.3g} {d[3]:.3g}; outward rings with geometry identical to the previous ring: {frozen}"
        )
