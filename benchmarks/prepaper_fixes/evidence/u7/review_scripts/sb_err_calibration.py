"""Noise-draw calibration of intens_err_with_geometry in modes beyond the documented ones.

60 noise draws of one Sersic mock (noise 1.0 per pixel). For each mode, at every sma that
all draws share, the actual scatter of intens over the draws is compared with the median
reported intens_err_with_geometry and intens_err. Prints the median of reported/actual over
three sma zones (inner < 3 px, 3-30 px, > 30 px).
"""
import warnings
import numpy as np
from common_new import banner, sersic
from isoster import fit_image
from isoster.config import IsosterConfig

banner()
SHAPE = (201, 201)
clean, _ = sersic(SHAPE, noise=0.0)
thin, _ = sersic(SHAPE, eps=0.8, pa=0.3, noise=0.0)
yy, xx = np.mgrid[:201, :201]
N = 60
MODES = {
    "default": (clean, None, dict()),
    "isofit_in_loop": (clean, None, dict(simultaneous_harmonics=True)),
    "isofit_in_loop_3to6": (clean, None, dict(simultaneous_harmonics=True, harmonic_orders=[3, 4, 5, 6])),
    "ea": (clean, None, dict(use_eccentric_anomaly=True)),
    "thin_ea_true_start": (thin, None, dict(use_eccentric_anomaly=True, eps=0.8, pa=0.3)),
    "lsb_lock": (clean, None, dict(lsb_auto_lock=True, maxsma=99.0)),
    "sigma_bg_1": (clean, None, dict(sigma_bg=1.0)),
    "median_masked_half": (clean, xx < 100, dict(integrator="median")),
}
for name, (img, mask, kw) in MODES.items():
    rows = {}
    for seed in range(N):
        noisy = img + np.random.default_rng(1000 + seed).normal(0, 1.0, SHAPE)
        cfg = IsosterConfig(**{**dict(sma0=10.0, maxsma=90.0, eps=0.3, pa=0.5), **kw})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fit_image(noisy, mask=mask, config=cfg)
        for iso in res["isophotes"]:
            if iso["sma"] > 0 and iso["stop_code"] in (0, 1, 2):
                rows.setdefault(round(iso["sma"], 4), []).append((iso["intens"], iso["intens_err"], iso["intens_err_with_geometry"]))
    zones = {"<3": [], "3-30": [], ">30": []}
    for sma, vals in rows.items():
        if len(vals) < 0.9 * N:
            continue
        v = np.array(vals)
        actual = np.std(v[:, 0], ddof=1)
        z = "<3" if sma < 3 else ("3-30" if sma <= 30 else ">30")
        zones[z].append((np.median(v[:, 2]) / actual, np.median(v[:, 1]) / actual))
    txt = []
    for z, lst in zones.items():
        if lst:
            a = np.array(lst)
            txt.append(f"{z}: with_geometry/actual {np.median(a[:, 0]):.2f} [{a[:, 0].min():.2f}-{a[:, 0].max():.2f}], intens_err/actual {np.median(a[:, 1]):.2f} (n={len(a)})")
    print(f"{name:22s} " + " | ".join(txt))
