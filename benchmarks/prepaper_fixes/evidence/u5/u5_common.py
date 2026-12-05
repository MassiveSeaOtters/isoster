"""Shared helpers for the U5 re-measurement of the edge-on study on branch prepaper-fixes.

The mock maker is copied from the research study (`outputs/research_edge_on/edge_common.py`,
2026-12-04) without its isoster import, so the same seeds give the same images. The isoster
under test is whichever one Python imports: run every script with
`uv run --project <checkout> --extra dev python <script>` and the log's first line names it.
"""

import os
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import gammaincinv

import isoster
from isoster import IsosterConfig, fit_image

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.join(HERE, "..", "..", "..", "..", "outputs", "research_edge_on")


def banner(script_name):
    """Print which isoster is under test (first line of every log)."""
    print(f"# {script_name}: isoster {isoster.__version__} from {isoster.__file__}", flush=True)


def _radius(shape, x0, y0, pa, q, c0=0.0, oversample=1):
    """Generalized elliptical radius; c0 > 0 boxy, c0 < 0 disky (Peng 2002 C0)."""
    h, w = shape
    if oversample > 1:
        off = (np.arange(oversample) + 0.5) / oversample - 0.5
        yy, xx = np.mgrid[:h, :w].astype(float)
        yy = (yy[:, :, None, None] + off[None, None, :, None]).reshape(h, w, -1)
        xx = (xx[:, :, None, None] + off[None, None, None, :]).reshape(h, w, -1)
    else:
        yy, xx = np.mgrid[:h, :w].astype(float)
    dx, dy = xx - x0, yy - y0
    xr = dx * np.cos(pa) + dy * np.sin(pa)
    yr = -dx * np.sin(pa) + dy * np.cos(pa)
    power = c0 + 2.0
    return (np.abs(xr) ** power + np.abs(yr / q) ** power) ** (1.0 / power)


def sersic_profile(r, r_e, n, i_e):
    b_n = gammaincinv(2 * n, 0.5)
    return i_e * np.exp(-b_n * ((r / r_e) ** (1.0 / n) - 1.0))


def make_galaxy(
    kind="disk",
    shape=(201, 201),
    eps=0.8,
    pa=0.3,
    r_e=15.0,
    n=1.0,
    i_e=100.0,
    bulge_frac_ie=3.0,
    bulge_re=3.0,
    bulge_n=4.0,
    bulge_eps=0.2,
    c0=0.0,
    psf_fwhm=0.0,
    snr=200.0,
    seed=1,
    oversample=3,
):
    """Return (image, noise_sigma, truth). Identical to the research study's make_galaxy."""
    h, w = shape
    x0, y0 = (w - 1) / 2.0, (h - 1) / 2.0
    q = 1.0 - eps
    if kind == "sersic":
        img = sersic_profile(_radius(shape, x0, y0, pa, q, 0.0, oversample), r_e, n, i_e)
    elif kind in ("disk", "bulge+disk"):
        img = sersic_profile(_radius(shape, x0, y0, pa, q, 0.0, oversample), r_e, 1.0, i_e)
        if kind == "bulge+disk":
            rb = _radius(shape, x0, y0, pa, 1.0 - bulge_eps, 0.0, oversample)
            img = img + sersic_profile(rb, bulge_re, bulge_n, bulge_frac_ie * i_e)
    elif kind == "boxy":
        img = sersic_profile(_radius(shape, x0, y0, pa, q, c0 if c0 else 1.0, oversample), r_e, 1.0, i_e)
    else:
        raise ValueError(kind)
    if oversample > 1:
        img = img.mean(axis=-1)
    if psf_fwhm and psf_fwhm > 0:
        img = gaussian_filter(img, psf_fwhm / 2.3548, mode="constant")
    sigma = i_e / snr
    if snr and np.isfinite(snr):
        img = img + np.random.default_rng(seed).normal(0.0, sigma, img.shape)
    truth = dict(x0=x0, y0=y0, eps=eps, pa=pa % np.pi, kind=kind, psf_fwhm=psf_fwhm, snr=snr, c0=c0)
    return img, sigma, truth


def run_fit(img, config_kwargs, variance_map=None, mask=None):
    """Fit with the imported isoster, warnings silenced (the result dict records the outcome)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image(img, mask=mask, config=IsosterConfig(**config_kwargs), variance_map=variance_map)


def rings(res):
    """Rows with sma > 0 (the central pixel is not a ring)."""
    return [i for i in res["isophotes"] if i["sma"] > 0]


def ring_arrays(res):
    """Per-ring columns kept in the JSON records (plain Python types)."""
    rr = rings(res)
    out = {
        "sma": [float(i["sma"]) for i in rr],
        "eps": [float(i["eps"]) for i in rr],
        "pa": [float(i["pa"]) for i in rr],
        "x0": [float(i["x0"]) for i in rr],
        "y0": [float(i["y0"]) for i in rr],
        "intens": [float(i["intens"]) for i in rr],
        "code": [int(i["stop_code"]) for i in rr],
    }
    if rr and "minor_axis_below_one_pixel" in rr[0]:
        out["thin"] = [bool(i["minor_axis_below_one_pixel"]) for i in rr]
    return out


def outcome(res):
    """Fit-level outcome: failure, whether the moment rescue supplied the first ring."""
    return dict(
        fail=bool(res.get("first_isophote_failure", False)),
        rescued=bool(res.get("first_isophote_moment_rescue", False)),
        n_retry_log=len(res.get("first_isophote_retry_log", [])),
    )


def pa_diff(a, b):
    """Smallest difference of two position angles (radians, modulo pi)."""
    d = (np.asarray(a) - np.asarray(b)) % np.pi
    return np.minimum(d, np.pi - d)
