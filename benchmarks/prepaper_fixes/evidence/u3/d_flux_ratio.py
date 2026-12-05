"""U3 (d): from what flux ratio between bands does the opt-in amplitude solve go wrong?

Two bands of the same Sersic galaxy (n 1.5, eps 0.4, PA 0.6, r_e 15 px) at the same S/N,
the faint band scaled by 1/R, R = 1 ... 1e4; a quarter of the image masked so rings are
partial. Free multi-band fits with geometry_parameterized_solve False (amplitude form) and
True (default). Printed per R: the median over rings (sma 3-60) of |intens_b / scale_b - truth|
/ truth for the faint and the bright band, truth = the noiseless image's mean along the
fitted ring. Writes d_flux_ratio.log next to this file (via tee).
"""

import warnings

import numpy as np
from scipy.special import gammaincinv

from isoster.multiband import IsosterConfigMB, fit_image_multiband
from isoster.sampling import extract_isophote_data

warnings.simplefilter("ignore")
SIZE, CENTRE, R_E, I_E = 241, 120.0, 15.0, 100.0
yy, xx = np.mgrid[:SIZE, :SIZE].astype(float)
dx, dy = xx - CENTRE, yy - CENTRE
x_rot = dx * np.cos(0.6) + dy * np.sin(0.6)
y_rot = -dx * np.sin(0.6) + dy * np.cos(0.6)
b_n = gammaincinv(3.0, 0.5)
truth = I_E * np.exp(-b_n * ((np.hypot(x_rot, y_rot / 0.6) / R_E) ** (1 / 1.5) - 1.0))
mask = (xx > CENTRE + 5) & (yy > CENTRE + 5)

print(f"{'R':>7} {'solve':>10} {'faint |d|/I':>12} {'bright |d|/I':>13} {'rings':>6} {'stop!=0':>8}")
for ratio in (1.0, 3.0, 10.0, 30.0, 100.0, 1e3, 1e4):
    scales = (1.0 / ratio, 1.0)
    errors = {}
    for parameterized in (False, True):
        deviations = {"faint": [], "bright": []}
        n_bad = n_rings = 0
        for seed in range(3):
            rng = np.random.default_rng(seed)
            images = [scale * (truth + rng.normal(0.0, 0.5, truth.shape)) for scale in scales]
            config = IsosterConfigMB(
                bands=["faint", "bright"],
                reference_band="bright",
                x0=CENTRE,
                y0=CENTRE,
                sma0=10.0,
                maxsma=60.0,
                geometry_parameterized_solve=parameterized,
            )
            result = fit_image_multiband(images, [mask, mask], config)
            for row in result["isophotes"]:
                if row["sma"] < 3:
                    continue
                n_rings += 1
                n_bad += row["stop_code"] != 0
                ring = extract_isophote_data(truth, None, row["x0"], row["y0"], row["sma"], row["eps"], row["pa"])
                true_value = float(np.mean(ring.intens))
                for name, scale in zip(("faint", "bright"), scales):
                    deviations[name].append(abs(row[f"intens_{name}"] / scale - true_value) / true_value)
        label = "parameter" if parameterized else "amplitude"
        print(
            f"{ratio:7.0f} {label:>10} {np.nanmedian(deviations['faint']):12.5f} "
            f"{np.nanmedian(deviations['bright']):13.5f} {n_rings:6d} {n_bad:8d}"
        )
