"""Shared mock-galaxy helper for the multi-band review scripts."""

import numpy as np


def planted_galaxy(h=192, w=192, x0=96.0, y0=96.0, eps=0.3, pa=0.5, re=25.0, n_sersic=1.5,
                   amplitude=100.0, noise_sigma=0.05, seed=0):
    """Sersic profile on elliptical coordinates plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = x - x0, y - y0
    cos_pa, sin_pa = np.cos(pa), np.sin(pa)
    x_rot = dx * cos_pa + dy * sin_pa
    y_rot = -dx * sin_pa + dy * cos_pa
    r = np.sqrt(x_rot**2 + (y_rot / (1.0 - eps)) ** 2)
    bn = 2.0 * n_sersic - 0.327
    img = amplitude * np.exp(-bn * ((r / re) ** (1.0 / n_sersic) - 1.0))
    img += rng.normal(0.0, noise_sigma, size=img.shape)
    return img


def two_bands(noise_sigma=0.05):
    return (planted_galaxy(amplitude=100.0, noise_sigma=noise_sigma, seed=1),
            planted_galaxy(amplitude=200.0, noise_sigma=noise_sigma, seed=2))


def row_at(result, sma, tol=1e-6):
    for iso in result["isophotes"]:
        if abs(float(iso["sma"]) - sma) < tol:
            return iso
    return None
