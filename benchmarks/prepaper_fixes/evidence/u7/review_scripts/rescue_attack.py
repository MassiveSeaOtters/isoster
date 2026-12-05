"""Attacks on the 1.6.0 first-isophote moment rescue (single- and multi-band).

Every case uses the default start (eps 0.2, pa 0) unless stated, so a flat galaxy's first
ring tends to fail and the rescue is reached. For each case: did the rescue fire, the
retry log's rescue entries, the number of rings with code 0/2, and the median eps / pa of
those rings against the truth. "GARBAGE?" marks a rescued fit whose good rings disagree
with the truth by > 0.15 in eps or > 0.3 rad in pa, or a rescued fit on an image with no
galaxy. "FIX VIOLATED" marks a fit whose eps / pa differ from the user's fixed value.
Writes JSON for the numba on/off comparison.
"""
import json
import os
import warnings

import numpy as np
from common_new import NUMBA_TAG, banner, sersic
from isoster import fit_image
from isoster.config import IsosterConfig
from isoster.multiband import IsosterConfigMB, fit_image_multiband

banner()
SHAPE = (201, 201)
yy, xx = np.mgrid[:201, :201]
out = {}


def pa_diff(a, b):
    d = (a - b) % np.pi
    return min(d, np.pi - d)


def report(name, res, truth=None, fixed=None, no_galaxy=False, warns=()):
    isos = res["isophotes"]
    good = [i for i in isos if i["sma"] > 0 and i["stop_code"] in (0, 2)]
    rescued = bool(res.get("first_isophote_moment_rescue"))
    log = [e for e in res.get("first_isophote_retry_log", []) if e.get("method") == "second_moments"]
    rescue_txt = [(round(e["sma0"], 1), None if e["eps"] is None else round(e["eps"], 3), None if e["pa"] is None else round(e["pa"], 3), e["stop_code"]) for e in log]
    line = f"{name:34s} rescue={'YES' if rescued else 'no '} fail={bool(res.get('first_isophote_failure'))!s:5s} rings={len(isos):3d} good={len(good):3d}"
    flags = []
    if good:
        eps = np.median([i["eps"] for i in good])
        pa = float(np.median([i["pa"] for i in good]))
        line += f" med eps {eps:.3f} pa {pa:.3f}"
        if truth is not None:
            de, dp = abs(eps - truth[0]), pa_diff(pa, truth[1])
            line += f" (truth {truth[0]:.2f}/{truth[1]:.2f})"
            if rescued and (de > 0.15 or (truth[0] > 0.1 and dp > 0.3)):
                flags.append("GARBAGE?")
        if fixed:
            for key, val in fixed.items():
                dev = max(abs(i[key] - val) for i in good)
                if dev > 1e-6:
                    flags.append(f"FIX VIOLATED {key}: max |{key} - {val}| = {dev:.3f}")
    if rescued and no_galaxy:
        flags.append("GARBAGE? (no galaxy)")
    print(line + (" " + " ".join(flags) if flags else ""))
    if rescue_txt:
        print(f"      rescue attempts (sma0, eps, pa, code): {rescue_txt}")
    out[name] = {"rescued": rescued, "n": len(isos), "codes": [int(i["stop_code"]) for i in isos],
                 "eps": [float(i["eps"]) for i in isos], "intens": [float(i.get("intens", i.get("intens_r", np.nan))) for i in isos]}


def run(name, image, mask=None, truth=None, fixed=None, no_galaxy=False, var=None, **kw):
    cfg = IsosterConfig(**{**dict(sma0=10.0, maxsma=90.0), **kw})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = fit_image(image, mask=mask, config=cfg, variance_map=var)
        except Exception as exc:  # noqa: BLE001
            print(f"{name:34s} EXC {type(exc).__name__}: {str(exc)[:150]}")
            return
    report(name, res, truth, fixed, no_galaxy)


thin, _ = sersic(SHAPE, eps=0.85, pa=1.0, r_e=20.0, noise=0.5, seed=11)
run("thin_0p85", thin, truth=(0.85, 1.0))
run("thin_0p85_maxretry0", thin, truth=(0.85, 1.0), max_retry_first_isophote=0)
run("thin_0p85_fix_eps_0p3", thin, truth=(0.85, 1.0), fixed={"eps": 0.3}, fix_eps=True, eps=0.3)
run("thin_0p85_fix_pa_0", thin, truth=(0.85, 1.0), fixed={"pa": 0.0}, fix_pa=True, pa=0.0)
run("thin_0p85_fix_eps_pa", thin, truth=(0.85, 1.0), fixed={"eps": 0.2, "pa": 0.0}, fix_eps=True, fix_pa=True)
run("thin_0p85_fix_center", thin, truth=(0.85, 1.0), fixed={"x0": 100.0, "y0": 100.0}, fix_center=True, x0=100.0, y0=100.0)
run("thin_0p85_fix_center_off3", thin, truth=(0.85, 1.0), fixed={"x0": 103.0}, fix_center=True, x0=103.0, y0=100.0)
run("thin_0p85_start_off8px", thin, truth=(0.85, 1.0), x0=108.0, y0=100.0)
edge_thin, _ = sersic(SHAPE, x0=12.0, y0=100.0, eps=0.85, pa=1.4, r_e=20.0, noise=0.5, seed=12)
run("thin_at_edge_x12", edge_thin, truth=(0.85, 1.4), x0=12.0, y0=100.0)
run("thin_masked_60pct", thin, mask=(np.random.default_rng(3).random(SHAPE) < 0.6), truth=(0.85, 1.0))
run("thin_masked_half", thin, mask=xx < 100, truth=(0.85, 1.0))
run("thin_masked_core_r6", thin, mask=np.hypot(xx - 100, yy - 100) < 6, truth=(0.85, 1.0))
# Two galaxies: the thin target and a bright round neighbour whose light crosses the level circle.
nb, _ = sersic(SHAPE, x0=100.0, y0=128.0, eps=0.05, pa=0.0, r_e=8.0, i_e=400.0, noise=0.0)
run("thin_plus_bright_neighbour_28px", thin + nb, truth=(0.85, 1.0))
nb2, _ = sersic(SHAPE, x0=100.0, y0=115.0, eps=0.05, pa=0.0, r_e=6.0, i_e=800.0, noise=0.0)
run("thin_plus_bright_neighbour_15px", thin + nb2, truth=(0.85, 1.0))
# Start centre between two round galaxies (a merger / pair).
g1, _ = sersic(SHAPE, x0=85.0, y0=100.0, eps=0.1, pa=0.0, noise=0.0)
g2, _ = sersic(SHAPE, x0=115.0, y0=100.0, eps=0.1, pa=0.0, noise=0.0)
pair = g1 + g2 + np.random.default_rng(13).normal(0, 0.5, SHAPE)
run("pair_start_between", pair, truth=None)
noise = np.random.default_rng(14).normal(0, 1.0, SHAPE)
run("pure_noise", noise, no_galaxy=True)
run("pure_noise_sky100", noise + 100.0, no_galaxy=True)
run("flat_100", np.full(SHAPE, 100.0), no_galaxy=True)
run("flat_100_plus_noise", np.full(SHAPE, 100.0) + 0.01 * noise, no_galaxy=True)
ramp = 0.5 * xx + noise
run("sky_ramp", ramp.astype(float), no_galaxy=True)
streak = np.where(np.abs(yy - 100 - 0.3 * (xx - 100)) < 1.0, 50.0, 0.0) + noise
run("satellite_trail_only", streak, no_galaxy=True)
star = 5000.0 * np.exp(-0.5 * ((xx - 100) ** 2 + (yy - 100) ** 2) / 1.5**2) + noise
run("point_source_only", star, no_galaxy=True)
run("negative_thin", -thin, no_galaxy=True)
cosmic = noise.copy()
cosmic[100, 100:115] = 1e4
run("cosmic_ray_track_at_centre", cosmic, no_galaxy=True)
run("thin_var_map", thin, var=np.full(SHAPE, 0.25), truth=(0.85, 1.0))
run("thin_ea", thin, truth=(0.85, 1.0), use_eccentric_anomaly=True)
run("thin_sma0_200_maxsma_90", thin, truth=(0.85, 1.0), sma0=200.0)
run("thin_sma0_60_maxsma_90", thin, truth=(0.85, 1.0), sma0=60.0)
run("thin_linear_growth", thin, truth=(0.85, 1.0), linear_growth=True, astep=3.0)
run("thin_fail_count_1", thin, truth=(0.85, 1.0), first_isophote_fail_count=1)
run("thin_lsb_lock", thin, truth=(0.85, 1.0), lsb_auto_lock=True)

# Multi-band
def run_mb(name, images, truth=None, fixed=None, no_galaxy=False, masks=None, **kw):
    cfg = IsosterConfigMB(**{**dict(bands=["g", "r"], reference_band="g", sma0=10.0, maxsma=90.0), **kw})
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        try:
            res = fit_image_multiband(images, masks=masks, config=cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"{name:34s} EXC {type(exc).__name__}: {str(exc)[:150]}")
            return
    report(name, res, truth, fixed, no_galaxy)


thin_r, _ = sersic(SHAPE, eps=0.85, pa=1.0, r_e=20.0, noise=0.5, seed=15)
run_mb("mb_thin", [thin, thin_r], truth=(0.85, 1.0))
run_mb("mb_thin_ref_is_noise", [noise, thin_r], truth=(0.85, 1.0))
run_mb("mb_thin_fix_eps_0p3", [thin, thin_r], truth=(0.85, 1.0), fixed={"eps": 0.3}, fix_eps=True, eps=0.3)
run_mb("mb_thin_maxretry0", [thin, thin_r], truth=(0.85, 1.0), max_retry_first_isophote=0)
run_mb("mb_pure_noise", [noise, np.random.default_rng(16).normal(0, 1, SHAPE)], no_galaxy=True)
run_mb("mb_thin_loose_masks", [thin, thin_r], truth=(0.85, 1.0), loose_validity=True, masks=[xx < 100, None])
run_mb("mb_thin_ref_mode", [thin, thin_r], truth=(0.85, 1.0), harmonic_combination="ref")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "u7", "item9", f"rescue_attack_{NUMBA_TAG}.json"), "w") as fh:
    json.dump(out, fh)
