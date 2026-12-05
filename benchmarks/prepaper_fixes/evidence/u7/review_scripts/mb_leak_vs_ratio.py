"""How the first-iteration leak in multi-band intensities scales with the flux ratio of the bands.

Three bands of one Sersic galaxy (same S/N per band), default IsosterConfigMB (OLS, joint
intercepts, clipping on). For each flux-ratio set and three noise seeds: the number of
rings whose reported iteration was solved in raw flux units (band scale all ones), and per
band the relative error of each band on those rings.
"""
import sys
import numpy as np
from common_new import banner, sersic
import isoster.multiband.fitting_mb as fmb
from isoster.multiband import IsosterConfigMB, fit_image_multiband

banner()
SHAPE = (201, 201)
base_img, truth = sersic(SHAPE, noise=0.0)
raw_rings = []
orig = fmb._best_iteration_row


def traced(**kw):
    raw_rings.append((kw["sma"], bool(np.all(np.asarray(kw["band_geometry_scale"]) == 1.0))))
    return orig(**kw)


fmb._best_iteration_row = traced
for scales in [tuple(float(x) for x in a.split(",")) for a in sys.argv[1:]] or [(1e-3, 1.0, 1e3), (1e-2, 1.0, 1e2), (0.1, 1.0, 10.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1e3)]:
    for seed in range(21, 31):
        rng = np.random.default_rng(seed)
        images = [base_img * s + rng.normal(0, 0.5 * s, SHAPE) for s in scales]
        raw_rings.clear()
        cfg = IsosterConfigMB(bands=["g", "r", "i"], reference_band="g", sma0=10.0, maxsma=80.0, eps=0.3, pa=0.5)
        res = fit_image_multiband(images, config=cfg)
        isos = [i for i in res["isophotes"] if i["sma"] > 0 and i["stop_code"] in (0, 2)]
        n_raw = sum(1 for _, raw in raw_rings if raw)
        raw_sma = [round(sm, 2) for sm, raw in raw_rings if raw]
        worst = []
        for b, sc in zip("gri", scales):
            for iso in isos:
                if any(abs(iso["sma"] - rs) < 0.01 for rs in raw_sma):
                    rel = iso[f"intens_{b}"] / (truth(iso["sma"]) * sc) - 1
                    worst.append(f"{b}@{iso['sma']:.1f}: rel {rel:+.3g}, err/truth {iso[f'intens_err_{b}'] / (truth(iso['sma']) * sc):.2g}")
        pulls = worst or ["-"]
        print(f"scales {scales} seed {seed}: {len(isos)} good rings, {n_raw} reported from a raw-unit first iteration | " + " | ".join(pulls))
