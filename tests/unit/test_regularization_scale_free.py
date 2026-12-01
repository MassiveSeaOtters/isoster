"""The regularizations must not depend on the image's flux units.

Multiplying an image (and its variance map, by the square) by a constant is a
change of units, not of data, so the fitted geometry must not move. Both
regularizations measure geometry changes against the ring's own harmonic
amplitude noise, which carries the image's units with it.
"""

import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from isoster import fit_image
from isoster.config import IsosterConfig
from isoster.multiband import IsosterConfigMB, fit_image_multiband

SIZE = 161
CENTER = 80.0
NOISE_SIGMA = 0.05
FLUX_SCALES = (1e-3, 1e3)
GEOMETRY_KEYS = ("x0", "y0", "eps", "pa")


def _exponential_galaxy(peak=100.0, noise_sigma=NOISE_SIGMA, seed=3):
    """Elliptical exponential galaxy (eps 0.3, pa 0.6 rad) with Gaussian pixel noise.

    With the default noise the rings beyond ~50 px are fainter than the pixel
    noise, so the outer regularization has real work to do there.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:SIZE, :SIZE] - CENTER
    pa = 0.6
    x_major = x * np.cos(pa) + y * np.sin(pa)
    x_minor = -x * np.sin(pa) + y * np.cos(pa)
    radius = np.hypot(x_major, x_minor / 0.7)
    return peak * np.exp(-radius / 10.0) + rng.normal(0.0, noise_sigma, (SIZE, SIZE))


def _geometry_table(result):
    """Per-ring (x0, y0, eps, pa) as an array, one row per isophote."""
    return np.array([[iso[key] for key in GEOMETRY_KEYS] for iso in result["isophotes"]])


def _fit_single_band(image, variance_map=None, **config_overrides):
    """Fit one image; the mock's variance map is passed only when asked for."""
    base = dict(x0=CENTER, y0=CENTER, sma0=8.0, eps=0.25, pa=0.5, minsma=1.0, maxsma=70.0, geometry_convergence=True)
    config = IsosterConfig(**{**base, **config_overrides})
    return fit_image(image, None, config, variance_map=variance_map)


def _assert_same_geometry_under_flux_scaling(fit):
    """``fit(scale)`` must return the same per-ring geometry for every flux scale."""
    reference = _geometry_table(fit(1.0))
    for scale in FLUX_SCALES:
        scaled = _geometry_table(fit(scale))
        assert scaled.shape == reference.shape, f"ring count changed under image x {scale:g}"
        np.testing.assert_allclose(scaled, reference, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("with_variance_map", [False, True])
def test_outer_regularization_is_independent_of_flux_scale(with_variance_map):
    image = _exponential_galaxy()
    variance = np.full(image.shape, NOISE_SIGMA**2) if with_variance_map else None

    def fit(scale):
        return _fit_single_band(
            image * scale,
            variance_map=None if variance is None else variance * scale**2,
            use_outer_center_regularization=True,
        )

    _assert_same_geometry_under_flux_scaling(fit)
    # Guard against a vacuous pass: the regularization must change this fit.
    free = _geometry_table(_fit_single_band(image, variance_map=variance))
    regularized = _geometry_table(fit(1.0))
    assert free.shape != regularized.shape or np.abs(free - regularized).max() > 1e-3


@pytest.mark.parametrize("with_variance_map", [False, True])
def test_central_regularization_is_independent_of_flux_scale(with_variance_map):
    # Noisy enough near the centre, and a penalty strong enough out to sma0,
    # that the penalty decides which iteration is kept.
    central_noise_sigma = 2.0
    image = _exponential_galaxy(noise_sigma=central_noise_sigma)
    variance = np.full(image.shape, central_noise_sigma**2) if with_variance_map else None
    central = dict(use_central_regularization=True, central_reg_strength=100.0, central_reg_sma_threshold=8.0)

    def fit(scale):
        return _fit_single_band(
            image * scale,
            variance_map=None if variance is None else variance * scale**2,
            **central,
        )

    _assert_same_geometry_under_flux_scaling(fit)
    free = _geometry_table(_fit_single_band(image, variance_map=variance))
    regularized = _geometry_table(fit(1.0))
    assert free.shape != regularized.shape or np.abs(free - regularized).max() > 1e-6


MULTIBAND_REGULARIZATIONS = {
    # name: (pixel noise of the mock, config options that switch the regularization on)
    "outer": (
        NOISE_SIGMA,
        dict(use_outer_center_regularization=True, outer_reg_weights={"center": 1.0, "eps": 1.0, "pa": 1.0}),
    ),
    "central": (
        2.0,
        dict(use_central_regularization=True, central_reg_strength=100.0, central_reg_sma_threshold=8.0),
    ),
}


@pytest.mark.parametrize("regularization", sorted(MULTIBAND_REGULARIZATIONS))
@pytest.mark.parametrize("with_variance_map", [False, True])
def test_multiband_regularization_is_independent_of_flux_scale(with_variance_map, regularization):
    noise_sigma, regularization_options = MULTIBAND_REGULARIZATIONS[regularization]
    images = [
        _exponential_galaxy(peak=100.0, noise_sigma=noise_sigma, seed=3),
        _exponential_galaxy(peak=40.0, noise_sigma=noise_sigma, seed=4),
    ]
    variances = [np.full(images[0].shape, noise_sigma**2)] * 2 if with_variance_map else None
    base = dict(
        bands=["g", "r"],
        reference_band="g",
        x0=CENTER,
        y0=CENTER,
        sma0=8.0,
        eps=0.25,
        pa=0.5,
        minsma=1.0,
        maxsma=70.0,
        geometry_convergence=True,
    )
    regularized_config = IsosterConfigMB(**base, **regularization_options)

    def fit(scale, config=regularized_config):
        return fit_image_multiband(
            [image * scale for image in images],
            None,
            config,
            variance_maps=None if variances is None else [variance * scale**2 for variance in variances],
        )

    _assert_same_geometry_under_flux_scaling(fit)
    free = _geometry_table(fit(1.0, IsosterConfigMB(**base)))
    regularized = _geometry_table(fit(1.0))
    assert free.shape != regularized.shape or np.abs(free - regularized).max() > 1e-6


def test_outer_damping_is_negligible_on_bright_rings():
    """Where the data fix the geometry far better than the tolerances, the
    regularized fit must be the free fit."""
    image = _exponential_galaxy(noise_sigma=1e-4)
    free = _fit_single_band(image, maxsma=40.0)
    regularized = _fit_single_band(image, maxsma=40.0, use_outer_center_regularization=True, outer_reg_strength=10.0)

    free_geometry = _geometry_table(free)
    regularized_geometry = _geometry_table(regularized)
    assert free_geometry.shape == regularized_geometry.shape
    # Every ring here is at least 180 times brighter than the pixel noise.
    assert min(iso["intens"] for iso in free["isophotes"]) > 180 * 1e-4
    # Tolerances are 0.05 (centre / sma, eps) and 0.1 rad: 1e-4 is far inside them.
    np.testing.assert_allclose(regularized_geometry, free_geometry, rtol=0.0, atol=1e-4)


@pytest.mark.parametrize("removed", [{"outer_reg_mode": "solver"}, {"outer_reg_ref_sma_factor": 2.0}])
@pytest.mark.parametrize("config_class", [IsosterConfig, IsosterConfigMB])
def test_removed_options_raise_a_clear_error(config_class, removed):
    required = {"bands": ["g", "r"], "reference_band": "g"} if config_class is IsosterConfigMB else {}
    with pytest.raises(ValidationError, match=f"`{next(iter(removed))}` was removed in 1.3.0"):
        config_class(**required, **removed)


def test_outer_regularization_defaults():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = IsosterConfig(use_outer_center_regularization=True, geometry_convergence=True)
    assert config.outer_reg_strength == 3.0
    assert config.outer_reg_tolerance == {"center": 0.05, "eps": 0.05, "pa": 0.1}
    assert config.outer_reg_weights == {"center": 1.0, "eps": 1.0, "pa": 1.0}
    assert config.outer_reg_sma_onset is None
