"""Iteration 0 of a multi-band ring solves in geometry steps, like every later one (U7 fix 7, 1.6.0).

It used to solve one harmonic in raw flux units shared by every band. On a clipped ring
the harmonics do not average to zero over the kept samples, so each band's intercept
absorbed that shared harmonic: a band 1e6 times fainter than another took the bright
band's harmonics into its intensity (394 times the truth at sma 74 in the first test),
whenever iteration 0 was the one reported. Both tests fail on b0d815f.
"""

import warnings

import numpy as np
import pytest
from scipy.special import gammaincinv

from isoster.multiband import IsosterConfigMB, fit_image_multiband

SHAPE = (201, 201)
SCALES = (1e-3, 1.0, 1e3)
B_N = gammaincinv(3.0, 0.5)  # Sersic n = 1.5


def _sersic_and_truth():
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]].astype(float)
    dx, dy = xx - 100.0, yy - 100.0
    major = dx * np.cos(0.6) + dy * np.sin(0.6)
    minor = -dx * np.sin(0.6) + dy * np.cos(0.6)
    image = 100.0 * np.exp(-B_N * ((np.hypot(major, minor / 0.6) / 15.0) ** (1 / 1.5) - 1))
    return image, lambda sma: 100.0 * np.exp(-B_N * ((sma / 15.0) ** (1 / 1.5) - 1))


def _good_rings(images):
    config = IsosterConfigMB(bands=["g", "r", "i"], reference_band="g", sma0=10.0, maxsma=80.0, eps=0.3, pa=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = fit_image_multiband(images, config=config)["isophotes"]
    return [row for row in rows if row["sma"] > 0 and row["stop_code"] in (0, 2)]


def test_a_band_a_million_times_fainter_keeps_its_own_intensity():
    image, truth = _sersic_and_truth()
    rng = np.random.default_rng(21)
    rings = _good_rings([image * scale + rng.normal(0.0, 0.5 * scale, SHAPE) for scale in SCALES])
    assert len(rings) > 40
    worst = max(abs(row["intens_g"] / (truth(row["sma"]) * SCALES[0]) - 1.0) for row in rings)
    assert worst < 0.5, worst  # 393 on b0d815f, at sma 74; 0.125 since (an inner ring)


def test_bands_that_are_scaled_copies_report_scaled_intensities():
    """Each band's model is its own scale times one shape, so intens_b / scale_b agree to rounding.

    Worst relative disagreement over the rings: 75.3 on b0d815f, 1.8e-15 since.
    """
    image, _ = _sersic_and_truth()
    noisy = image + np.random.default_rng(21).normal(0.0, 0.5, SHAPE)
    rings = _good_rings([noisy * scale for scale in SCALES])
    assert len(rings) > 40
    for row in rings:
        faint, bright = row["intens_g"] / SCALES[0], row["intens_i"] / SCALES[2]
        assert faint == pytest.approx(bright, rel=1e-9), row["sma"]
