"""Shared mock builders for the 1.6.0 runtime review."""
import os
import sys
import numpy as np
from scipy.special import gammaincinv

import isoster

NUMBA_TAG = "nojit" if os.environ.get("NUMBA_DISABLE_JIT", "0") == "1" else "jit"


def banner():
    print(f"isoster {isoster.__version__} from {isoster.__file__} [{NUMBA_TAG}]")


def sersic(shape=(201, 201), x0=None, y0=None, r_e=15.0, n=1.5, i_e=100.0, eps=0.4, pa=0.6, noise=1.0, seed=1, sky=0.0):
    h, w = shape
    x0 = (w - 1) / 2.0 if x0 is None else x0
    y0 = (h - 1) / 2.0 if y0 is None else y0
    b_n = gammaincinv(2 * n, 0.5)
    yy, xx = np.mgrid[:h, :w].astype(float)
    dx, dy = xx - x0, yy - y0
    xr = dx * np.cos(pa) + dy * np.sin(pa)
    yr = -dx * np.sin(pa) + dy * np.cos(pa)
    r = np.sqrt(xr**2 + (yr / (1 - eps)) ** 2)
    img = i_e * np.exp(-b_n * ((r / r_e) ** (1 / n) - 1)) + sky
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)

    def truth(sma):
        sma = np.asarray(sma, float)
        return i_e * np.exp(-b_n * ((sma / r_e) ** (1 / n) - 1)) + sky

    return img, truth
