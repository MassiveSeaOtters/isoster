"""U3 (f): which multi-band errors move with sigma_bg (5 -> 50), per mode, after C20.

Two bands (Sersic, amplitudes 1 and 600, pixel noise 1), one ring at sma 20, no variance
map; ratio of each error at sigma_bg 50 over sigma_bg 5. 10.0 = floored, 1.0 = not.
"""

import warnings

import numpy as np

from isoster.multiband import IsosterConfigMB
from isoster.multiband.fitting_mb import fit_isophote_mb

warnings.simplefilter("ignore")
yy, xx = np.mgrid[:121, :121].astype(float)
radius = np.hypot(xx - 60.0, (yy - 60.0) / 0.7)
rng = np.random.default_rng(3)
images = [amplitude * np.exp(-(radius / 10.0)) + rng.normal(0.0, 1.0, radius.shape) for amplitude in (100.0, 600.0)]
start = {"x0": 60.5, "y0": 59.5, "eps": 0.25, "pa": 0.1}
modes = {
    "coupled joint": dict(),
    "decoupled": dict(fit_per_band_intens_jointly=False),
    "reference mode": dict(harmonic_combination="ref"),
}
print(f"{'error':22s}" + "".join(f"{mode:>16s}" for mode in modes))
ratios = {}
for mode, settings in modes.items():
    rows = {
        sigma_bg: fit_isophote_mb(
            images,
            None,
            20.0,
            start,
            IsosterConfigMB(bands=["g", "r"], reference_band="g", sigma_bg=sigma_bg, **settings),
        )
        for sigma_bg in (5.0, 50.0)
    }
    ratios[mode] = {
        key: rows[50.0][key] / rows[5.0][key] for key in ("eps_err", "intens_err_g", "intens_err_r", "a3_err_r")
    }
for key in ("eps_err", "intens_err_g", "intens_err_r", "a3_err_r"):
    print(f"{key:22s}" + "".join(f"{ratios[mode][key]:16.2f}" for mode in modes))
