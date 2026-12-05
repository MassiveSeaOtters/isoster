"""The reported intensity of a ring and its usable fraction (1.6.0, decision 1).

A ring reports the average of the samples that survive clipping: the inverse-variance
weighted mean with a variance map, the plain mean without one, the median under the
median integrator. The constant term of the harmonic fit, reported before 1.6.0, is the
debug column ``intens_fit_intercept``. On a partial ring (masked, off the image) the
two differ; ``usable_fraction`` says how much of the ring the average describes.
"""

import numpy as np
import pytest

from isoster import IsosterConfig, fit_image
from isoster.fitting import (
    extract_forced_photometry,
    fit_first_and_second_harmonics,
    fit_isophote,
    sigma_clip,
)
from isoster.multiband import IsosterConfigMB, fit_image_multiband
from isoster.sampling import extract_isophote_data, ring_sample_count

CENTRE = 60.0
SMA = 20.0
GEOMETRY = {"x0": CENTRE, "y0": CENTRE, "eps": 0.3, "pa": 0.5}


def lopsided_galaxy(seed=4):
    """Exponential disk with a strong m = 1 asymmetry, so a half ring's mean is not the intercept."""
    yy, xx = np.mgrid[:121, :121].astype(float)
    dx, dy = xx - CENTRE, yy - CENTRE
    radius = np.hypot(dx, dy / 0.7)
    image = 500.0 * np.exp(-radius / 12.0) * (1.0 + 0.3 * np.cos(np.arctan2(dy, dx)))
    noise = np.random.default_rng(seed).normal(0.0, 0.5, image.shape)
    variance = np.full(image.shape, 0.25)
    variance[: int(CENTRE), :] = 1.0  # one half noisier: weights differ around the kept arc
    return image + noise * np.sqrt(variance / 0.25), variance


def half_mask():
    mask = np.zeros((121, 121), dtype=bool)
    mask[:, int(CENTRE) + 3 :] = True  # a bit less than the bright half of the ring
    return mask


def fixed_config(**settings):
    return IsosterConfig(**{"fix_center": True, "fix_eps": True, "fix_pa": True, "nclip": 2, "debug": True, **settings})


def clipped_samples(image, mask, variance, config):
    data = extract_isophote_data(
        image, mask, CENTRE, CENTRE, SMA, GEOMETRY["eps"], GEOMETRY["pa"], variance_map=variance
    )
    if variance is None:
        angles, intens, _ = sigma_clip(data.angles, data.intens, config.sclip, config.nclip)
        return angles, intens, None
    angles, intens, _, variances = sigma_clip(
        data.angles, data.intens, config.sclip, config.nclip, extra_arrays=[data.variances]
    )
    return angles, intens, variances


@pytest.mark.parametrize("with_variance", [False, True])
@pytest.mark.parametrize("integrator", ["mean", "median"])
def test_partial_ring_reports_the_average_of_its_samples(with_variance, integrator):
    image, variance_map = lopsided_galaxy()
    variance = variance_map if with_variance else None
    mask = half_mask()
    config = fixed_config(integrator=integrator)
    ring = fit_isophote(image, mask, SMA, GEOMETRY, config, variance_map=variance)
    angles, intens, variances = clipped_samples(image, mask, variance, config)
    assert ring["ndata"] == intens.size

    if integrator == "median":
        assert ring["intens"] == pytest.approx(np.median(intens), rel=1e-12)
    elif with_variance:
        weights = 1.0 / variances
        assert ring["intens"] == pytest.approx(np.sum(weights * intens) / np.sum(weights), rel=1e-12)
        assert ring["intens_err"] == pytest.approx(1.0 / np.sqrt(np.sum(weights)), rel=1e-12)
    else:
        assert ring["intens"] == pytest.approx(np.mean(intens), rel=1e-12)
        assert ring["intens_err"] == pytest.approx(ring["rms"] / np.sqrt(intens.size), rel=1e-12)

    # The constant term of the harmonic fit is kept for debugging; on this half ring
    # of a lopsided galaxy it is far from the average of the samples.
    intercept = fit_first_and_second_harmonics(angles, intens, variances=variances)[0][0]
    assert ring["intens_fit_intercept"] == pytest.approx(intercept, rel=1e-9)
    assert abs(ring["intens_fit_intercept"] - np.mean(intens)) > 10 * ring["intens_err"]

    assert ring["usable_fraction"] == pytest.approx(intens.size / ring_sample_count(SMA))
    assert 0.4 < ring["usable_fraction"] < 0.6


def test_complete_ring_average_equals_the_intercept():
    """On a full, evenly sampled ring the mean and the harmonic intercept agree."""
    image, _ = lopsided_galaxy()
    ring = fit_isophote(image, None, SMA, GEOMETRY, fixed_config(nclip=0))
    assert ring["intens"] == pytest.approx(ring["intens_fit_intercept"], rel=1e-12)
    assert ring["usable_fraction"] == 1.0


def test_usable_fraction_counts_clipped_samples_as_unusable():
    image, _ = lopsided_galaxy()
    image[int(CENTRE), int(CENTRE + SMA) - 1 : int(CENTRE + SMA) + 2] += 1e4  # a hot spot on the ring
    ring = fit_isophote(image, None, SMA, GEOMETRY, fixed_config())
    assert ring["nflag"] > 0
    assert ring["usable_fraction"] == pytest.approx(ring["ndata"] / ring_sample_count(SMA))
    assert ring["usable_fraction"] < 1.0


def test_forced_photometry_reports_the_same_average():
    image, variance_map = lopsided_galaxy()
    mask = half_mask()
    for integrator in ("mean", "median"):
        config = fixed_config(integrator=integrator)
        free = fit_isophote(image, mask, SMA, GEOMETRY, config, variance_map=variance_map)
        forced = extract_forced_photometry(
            image,
            mask,
            CENTRE,
            CENTRE,
            SMA,
            GEOMETRY["eps"],
            GEOMETRY["pa"],
            integrator=integrator,
            sclip=config.sclip,
            nclip=config.nclip,
            config=config,
            variance_map=variance_map,
        )
        assert forced["intens"] == pytest.approx(free["intens"], rel=1e-12), integrator
        assert forced["intens_err"] == pytest.approx(free["intens_err"], rel=1e-12), integrator
        assert forced["usable_fraction"] == pytest.approx(free["usable_fraction"])


def test_every_row_carries_the_usable_fraction():
    image, _ = lopsided_galaxy()
    result = fit_image(image, half_mask(), IsosterConfig(x0=CENTRE, y0=CENTRE, minsma=0.0, maxsma=40.0))
    rows = result["isophotes"]
    assert all(0.0 <= row["usable_fraction"] <= 1.0 for row in rows)
    assert rows[0]["sma"] == 0.0 and rows[0]["usable_fraction"] == 1.0
    outer = [row for row in rows if row["sma"] > 10]
    assert max(row["usable_fraction"] for row in outer) < 0.7  # the mask removes about half


def test_multiband_usable_fraction_per_band():
    image, _ = lopsided_galaxy()
    masks = [half_mask(), np.zeros_like(half_mask())]
    config = IsosterConfigMB(
        bands=["g", "r"], reference_band="r", x0=CENTRE, y0=CENTRE, sma0=10.0, maxsma=30.0, loose_validity=True
    )
    result = fit_image_multiband([image, 0.5 * image], masks, config)
    rings = [row for row in result["isophotes"] if row["sma"] > 10]
    for row in rings:
        n_samples = ring_sample_count(row["sma"])
        assert row["usable_fraction_g"] == pytest.approx(row["n_valid_g"] / n_samples)
        assert row["usable_fraction_r"] == pytest.approx(row["n_valid_r"] / n_samples)
        assert row["usable_fraction_g"] < 0.6 < row["usable_fraction_r"]
