"""The t04 probe (quiet g band, noise 0.05; noisy r band, noise 2.0) with each band's variance map.

Same rings and seeds as review_scripts/t04_ols_pooled_intens_err.py, joint fit only, plus
single-band g with its map. Does weighting by the noise give the quiet band its own geometry?
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "review_scripts"))
from mock_mb import planted_galaxy  # noqa: E402

import isoster  # noqa: E402
from isoster import IsosterConfig, fit_image  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

print(isoster.__file__)
warnings.simplefilter("ignore")
common = dict(sma0=20.0, eps=0.3, pa=0.5, astep=0.2, minsma=20.0, maxsma=20.5, x0=96.0, y0=96.0)
rows = {"joint g": [], "joint r": [], "single g": []}
for seed in range(40):
    img_g = planted_galaxy(amplitude=100.0, noise_sigma=0.05, seed=1000 + seed)
    img_r = planted_galaxy(amplitude=200.0, noise_sigma=2.0, seed=2000 + seed)
    maps = [np.full(img_g.shape, 0.05**2), np.full(img_r.shape, 2.0**2)]
    cfg = IsosterConfigMB(bands=["g", "r"], reference_band="g", **common)
    iso = [r for r in fit_image_multiband([img_g, img_r], None, cfg, variance_maps=maps)["isophotes"] if r["sma"] > 0][0]
    rows["joint g"].append((iso["intens_g"], iso["intens_err_g"]))
    rows["joint r"].append((iso["intens_r"], iso["intens_err_r"]))
    iso = [r for r in fit_image(img_g, None, IsosterConfig(**common), variance_map=maps[0])["isophotes"] if r["sma"] > 0][0]
    rows["single g"].append((iso["intens"], iso["intens_err"]))
print("40 realisations, sma=20, band g noise 0.05, band r noise 2.0, variance maps (WLS)")
for key, values in rows.items():
    arr = np.array(values)
    print(f"{key:<12} scatter of intens = {arr[:, 0].std(ddof=1):.4e}   median reported intens_err = {np.median(arr[:, 1]):.4e}")
