"""OLS joint fit: is intens_err_<b> each band's own noise, or a pool of all bands?

Band g has noise 0.05 and band r noise 2.0 (no variance maps). The scatter of
intens_<b> across 40 noise realisations at fixed geometry-ish rings is compared
with the reported intens_err_<b>. Single-band fits of each band are shown too.
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from mock_mb import planted_galaxy  # noqa: E402

from isoster import IsosterConfig, fit_image  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

warnings.simplefilter("ignore")
common = dict(sma0=20.0, eps=0.3, pa=0.5, astep=0.2, minsma=20.0, maxsma=20.5, x0=96.0, y0=96.0, fix_center=True, fix_pa=True, fix_eps=True)
n_real = 40
NOISE_R = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
rows = {"joint g": [], "joint r": [], "decoupled g": [], "decoupled r": [], "single g": [], "single r": []}
for seed in range(n_real):
    img_g = planted_galaxy(amplitude=100.0, noise_sigma=0.05, seed=1000 + seed)
    img_r = planted_galaxy(amplitude=200.0, noise_sigma=NOISE_R, seed=2000 + seed)
    for joint in (True, False):
        cfg = IsosterConfigMB(bands=["g", "r"], reference_band="g", fit_per_band_intens_jointly=joint, **common)
        iso = [r for r in fit_image_multiband([img_g, img_r], None, cfg)["isophotes"] if r["sma"] > 0][0]
        key = "joint" if joint else "decoupled"
        rows[f"{key} g"].append((iso["intens_g"], iso["intens_err_g"]))
        rows[f"{key} r"].append((iso["intens_r"], iso["intens_err_r"]))
    for band, img in (("g", img_g), ("r", img_r)):
        iso = [r for r in fit_image(img, None, IsosterConfig(**common))["isophotes"] if r["sma"] > 0][0]
        rows[f"single {band}"].append((iso["intens"], iso["intens_err"]))

print(f"{n_real} realisations, sma=20, band g noise 0.05, band r noise {NOISE_R}, OLS, geometry fixed at the truth")
for key, values in rows.items():
    arr = np.array(values)
    print(f"{key:<12} scatter of intens = {arr[:, 0].std(ddof=1):.4e}   median reported intens_err = {np.median(arr[:, 1]):.4e}")
