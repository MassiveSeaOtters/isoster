"""Multi-band default fit (OLS, 3 bands with flux 1e-3 / 1 / 1e3): the last ring's faint-band intensity.

Same mock as the 1.5.3 attack case `mb_baseline`. Prints the outer rings of each band
against the truth, then repeats with variations to locate the cause.
"""
import warnings
import numpy as np
from common_new import banner, sersic
from isoster.multiband import IsosterConfigMB, fit_image_multiband

banner()
SHAPE = (201, 201)
base_img, truth = sersic(SHAPE, noise=0.0)
rng = np.random.default_rng(21)
scales = {"g": 1e-3, "r": 1.0, "i": 1e3}
images = [base_img * s + rng.normal(0, 0.5 * s, SHAPE) for s in scales.values()]
bands = list(scales)


def run(label, **kw):
    cfg = IsosterConfigMB(bands=bands, **{**dict(reference_band="g", sma0=10.0, maxsma=80.0, eps=0.3, pa=0.5), **kw})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fit_image_multiband(images, config=cfg)
    isos = res["isophotes"]
    print(f"--- {label}: {len(isos)} rings, warnings: {sorted(set(str(w.message)[:80] for w in caught))}")
    for iso in isos[-3:]:
        s = iso["sma"]
        line = f"  sma {s:6.2f} code {iso['stop_code']} niter {iso.get('niter')}"
        for b in bands:
            t = truth(s) * scales[b]
            line += f" | {b}: {iso[f'intens_{b}']:.4g}/{t:.4g} = {iso[f'intens_{b}'] / t:.3f} (err {iso[f'intens_err_{b}']:.3g}, uf {iso.get(f'usable_fraction_{b}', np.nan):.3f})"
        print(line)
    return res


r0 = run("default")
r1 = run("maxsma 76 (ring 74 not last)", maxsma=76.0)
r2 = run("maxsma 90", maxsma=90.0)
r3 = run("debug=True", debug=True)
iso = r3["isophotes"][-1]
print("  debug keys of last ring:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in iso.items() if any(t in k for t in ("grad", "ndata", "nflag", "intercept", "fixed", "lsb", "valid"))})
r4 = run("reference_band r", reference_band="r")
r5 = run("fit_per_band_intens_jointly=False", fit_per_band_intens_jointly=False)
r6 = run("bilinear", sampling_interpolation="bilinear")
r7 = run("variance maps", maxsma=80.0) if False else None
cfg = IsosterConfigMB(bands=bands, reference_band="g", sma0=10.0, maxsma=80.0, eps=0.3, pa=0.5)
res = fit_image_multiband(images, config=cfg, variance_maps=[np.full(SHAPE, (0.5 * s) ** 2) for s in scales.values()])
iso = res["isophotes"][-1]
print("--- variance maps: last ring g", iso["intens_g"], "r", iso["intens_r"], "i", iso["intens_i"])
r8 = run("geometry_parameterized_solve=False", geometry_parameterized_solve=False)
r9 = run("integrator median", integrator="median") if False else None
r10 = run("sclip off (nclip=0)", nclip=0)
r11 = run("harmonics_shared off? compute_deviations False", compute_deviations=False)

