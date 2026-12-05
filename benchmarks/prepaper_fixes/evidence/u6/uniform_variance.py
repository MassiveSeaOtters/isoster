"""Does a uniform variance map change the fitted geometry relative to OLS? (1.4.2.4 claim)"""
import warnings

import numpy as np

from isoster import fit_image
from isoster.config import IsosterConfig

warnings.simplefilter("ignore")
rng = np.random.default_rng(7)
size = 301
y, x = np.mgrid[:size, :size].astype(float)
dx, dy = x - 150.2, y - 149.7
major = dx * np.cos(0.4) + dy * np.sin(0.4)
minor = -dx * np.sin(0.4) + dy * np.cos(0.4)
radius = np.hypot(major, minor / 0.7)
noise = 0.5
image = 100.0 * np.exp(-radius / 12.0) + rng.normal(scale=noise, size=(size, size))
cfg = IsosterConfig(x0=150.2, y0=149.7, eps=0.3, pa=0.4, maxsma=140.0)
ols = fit_image(image, config=cfg)["isophotes"]
wls = fit_image(image, config=cfg, variance_map=np.full(image.shape, noise**2))["isophotes"]
assert [round(a["sma"], 6) for a in ols] == [round(b["sma"], 6) for b in wls]
worst = []
for a, b in zip(ols, wls):
    if a["sma"] == 0:
        continue
    d = max(abs(a["eps"] - b["eps"]), abs(a["x0"] - b["x0"]), abs(a["y0"] - b["y0"]))
    worst.append((d, round(a["sma"], 1), a["stop_code"], b["stop_code"], round(a["intens"] / noise, 2)))
worst.sort(reverse=True)
print("max |delta geometry| over rings:", worst[:5])
print("rings with |delta| > 1e-8:", sum(1 for w in worst if w[0] > 1e-8), "of", len(worst))
print("innermost differing sma:", min((w[1] for w in worst if w[0] > 1e-8), default=None))

# Control: OLS against OLS on an image changed in its 13th digit (rounding amplification).
ols_perturbed = fit_image(image * (1 + 1e-13), config=cfg)["isophotes"]
control = max(
    max(abs(a["eps"] - b["eps"]), abs(a["x0"] - b["x0"]), abs(a["y0"] - b["y0"]))
    for a, b in zip(ols, ols_perturbed)
    if a["sma"] > 0
)
print("control (13th-digit image change) max |delta geometry|:", control)

# Gradient errors on the first ring that differs: the variance map changes grad_error.
cfg_debug = cfg.model_copy(update={"debug": True})
ols_d = fit_image(image, config=cfg_debug)["isophotes"]
wls_d = fit_image(image, config=cfg_debug, variance_map=np.full(image.shape, noise**2))["isophotes"]
for a, b in zip(ols_d, wls_d):
    if 55 < a["sma"] < 80:
        print(
            f"sma {a['sma']:.1f} OLS grad_err {a['grad_error']:.4g} rel {a['grad_r_error']:.3f} | "
            f"WLS grad_err {b['grad_error']:.4g} rel {b['grad_r_error']:.3f} | d_eps {abs(a['eps'] - b['eps']):.3g}"
        )
