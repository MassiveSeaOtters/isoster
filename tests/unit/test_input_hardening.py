"""Single-band input and config hardening of 1.6.0 (pre-drafting review C5-C17, C20).

Each test fails on 1.5.3. What a fit accepts, what it rejects with a clear error,
and the rings it must not report as measured.
"""

import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from isoster import fitting
from isoster.cog import compute_cog
from isoster.config import IsosterConfig
from isoster.driver import fit_image
from isoster.fitting import compute_parameter_errors, extract_forced_photometry


def _galaxy(size=101, noise=0.02, seed=3):
    """Exponential galaxy (eps 0.3, pa 0.5) centred near (50, 50), with noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size].astype(float)
    dx, dy = x - 50.3, y - 49.6
    major = dx * np.cos(0.5) + dy * np.sin(0.5)
    minor = -dx * np.sin(0.5) + dy * np.cos(0.5)
    image = 50.0 * np.exp(-np.hypot(major, minor / 0.7) / 9.0)
    return image + rng.normal(scale=noise, size=image.shape)


def _config(**overrides):
    return IsosterConfig(**{"x0": 50.0, "y0": 50.0, "eps": 0.2, "pa": 0.4, "sma0": 6.0, "maxsma": 35.0, **overrides})


def _rings(image, mask=None, **overrides):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image(image, mask=mask, config=_config(**overrides))["isophotes"]


def _assert_same_rings(got, expected):
    assert len(got) == len(expected)
    for new, old in zip(got, expected):
        assert new.keys() == old.keys()
        for key in old:
            assert np.array_equal(np.asarray(new[key]), np.asarray(old[key]), equal_nan=True), (old["sma"], key)


# --- the image ------------------------------------------------------------


@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
def test_an_infinite_pixel_is_a_bad_pixel(interpolation):
    """±inf reads as NaN: same rings as a NaN pixel, and a finite tflux_e (C5).

    Under bilinear reads 1.5.3 summed the -inf into tflux_e from the first ring on.
    """
    image = _galaxy()
    with_nan = image.copy()
    with_nan[50, 70] = with_nan[50, 50] = np.nan
    with_inf = image.copy()
    with_inf[50, 70], with_inf[50, 50] = np.inf, -np.inf
    expected = _rings(with_nan, full_photometry=True, sampling_interpolation=interpolation)
    got = _rings(with_inf, full_photometry=True, sampling_interpolation=interpolation)
    _assert_same_rings(got, expected)
    assert np.isfinite([ring["tflux_e"] for ring in got if ring["sma"] > 2]).all()
    assert np.isinf(with_inf[50, 70]), "the caller's image was changed"


def _counts(dtype):
    """Integer counts on a sky of 300, so an off-image sample read as 0 shows."""
    return np.round((_galaxy() + 3.0) * 100.0).astype(dtype)


# Rings run off the image: 1.5.3 read the off-image samples of an integer image as 0.
OFF_THE_EDGE = dict(maxsma=70.0, sampling_interpolation="bilinear")


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint16])
def test_an_integer_image_is_fitted_as_float64(dtype):
    """Integer counts give the rings of the same values in float64 (C8)."""
    counts = _counts(dtype)
    _assert_same_rings(_rings(counts, **OFF_THE_EDGE), _rings(counts.astype(np.float64), **OFF_THE_EDGE))


def test_an_integer_image_is_fitted_as_float64_in_forced_mode():
    counts = _counts(np.int32)
    template = _rings(counts.astype(np.float64), **OFF_THE_EDGE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = fit_image(counts, config=_config(**OFF_THE_EDGE), template=template)["isophotes"]
        expected = fit_image(counts.astype(np.float64), config=_config(**OFF_THE_EDGE), template=template)["isophotes"]
    _assert_same_rings(got, expected)


def test_a_list_image_is_read_as_an_array():
    image = _galaxy(size=61)
    _assert_same_rings(_rings(image.tolist(), maxsma=20.0), _rings(image, maxsma=20.0))


@pytest.mark.parametrize("shape", [(2, 61, 61), (61,)])
def test_an_image_that_is_not_2d_is_refused(shape):
    with pytest.raises(ValueError, match="2-D"):
        fit_image(np.ones(shape), config=_config())


# --- the mask -------------------------------------------------------------


def test_a_mask_of_another_shape_is_refused():
    """Before 1.6.0 a wrong-shaped mask failed deep in the sampler, or not at all (C13)."""
    with pytest.raises(ValueError, match="mask shape"):
        fit_image(_galaxy(), mask=np.zeros((100, 101), dtype=bool), config=_config())


def test_a_masked_array_brings_its_mask():
    """The mask of a NumPy masked array is merged with ``mask`` (C13)."""
    image = _galaxy()
    own = np.zeros(image.shape, dtype=bool)
    own[40:46, 60:75] = True
    extra = np.zeros(image.shape, dtype=bool)
    extra[55:60, 30:40] = True
    expected = _rings(image, mask=own | extra)
    _assert_same_rings(_rings(np.ma.masked_array(image, mask=own | extra)), expected)
    _assert_same_rings(_rings(np.ma.masked_array(image, mask=extra), mask=own), expected)


def test_any_nonzero_float_mask_value_is_bad():
    """A float mask of 0.3 used to count as a good pixel (C20)."""
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    mask[40:46, 60:75] = True
    _assert_same_rings(_rings(image, mask=mask * 0.3), _rings(image, mask=mask))


# --- the configuration ----------------------------------------------------


@pytest.mark.parametrize("field", ["x0", "y0", "eps", "pa", "minsma", "maxsma"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_geometry_and_radii_are_refused(field, value):
    """maxsma=inf ran until the image edge stopped it; pa=nan was accepted (C16, C20)."""
    with pytest.raises(ValidationError):
        IsosterConfig(**{field: value})


def test_an_unknown_field_is_refused():
    """A misspelt option used to be dropped without a word (C14)."""
    with pytest.raises(ValidationError, match="maxsmaa"):
        IsosterConfig(maxsmaa=40.0)


def test_assignment_is_validated():
    config = IsosterConfig()
    with pytest.raises(ValidationError):
        config.eps = 1.5
    with pytest.raises(ValidationError):
        config.integrator = "mode"


def test_assignment_applies_the_constructor_coupling():
    """Turning on the outer regularization later couples geometry_convergence as at construction."""
    with pytest.warns(UserWarning, match="geometry_convergence"):
        expected = IsosterConfig(use_outer_center_regularization=True)
    config = IsosterConfig()
    assert config.geometry_convergence is False
    with pytest.warns(UserWarning, match="geometry_convergence"):
        config.use_outer_center_regularization = True
    assert config.geometry_convergence is expected.geometry_convergence is True


def test_duplicate_harmonic_orders_are_refused():
    with pytest.raises(ValidationError, match="duplicates"):
        IsosterConfig(harmonic_orders=[3, 4, 4])


@pytest.mark.parametrize(
    "update, match",
    [
        ({"maxsma": float("inf")}, "finite"),
        ({"minsma": 50.0}, "greater than minsma"),
        ({"harmonic_orders": [4, 4]}, "duplicates"),
        ({"sclip_hihg": 1.0}, "sclip_hihg"),
    ],
)
def test_a_config_changed_by_model_copy_is_validated_when_the_fit_starts(update, match):
    """model_copy(update=...) skips validation: maxsma=inf ran the growth loop to sma 1e8 (U7)."""
    config = _config().model_copy(update=update)
    with pytest.raises(ValidationError, match=match):
        fit_image(_galaxy(), config=config)


def test_validating_again_returns_an_equal_config_and_keeps_its_coupling():
    from isoster.config import revalidate_config

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config = _config(use_outer_center_regularization=True)
        assert revalidate_config(config) == config
        copied = _config().model_copy(update={"use_outer_center_regularization": True})
    assert copied.geometry_convergence is False
    assert revalidate_config(copied).geometry_convergence is True


# --- rings that are not measurements --------------------------------------


def test_a_ring_whose_harmonic_solve_failed_is_not_converged(monkeypatch):
    """A singular five-term solve returns zero harmonics, which looked converged (C14)."""
    monkeypatch.setattr(fitting, "ring_iteration", None)
    monkeypatch.setattr(
        fitting,
        "fit_first_and_second_harmonics",
        lambda angles, intens, variances=None: (np.array([np.mean(intens), 0.0, 0.0, 0.0, 0.0]), None),
    )
    start = {"x0": 50.0, "y0": 50.0, "eps": 0.2, "pa": 0.4}
    ring = fitting.fit_isophote(_galaxy(), None, 15.0, start, _config())
    assert ring["stop_code"] == 3


def test_forced_photometry_warns_once_that_adaptive_means_mean():
    """Forced mode has no median switch; integrator='adaptive' silently became 'mean' (C15)."""
    image = _galaxy()
    template = _rings(image)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit_image(image, config=_config(integrator="adaptive", lsb_sma_threshold=20.0), template=template)
    assert sum("adaptive" in str(w.message) for w in caught) == 1


def test_parameter_errors_do_not_depend_on_the_flux_unit():
    """The 1e-10 gradient floor zeroed the errors of an image in small flux units (C7)."""
    rng = np.random.default_rng(5)
    phi = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    intens = 10.0 + 0.3 * np.cos(2 * phi) + rng.normal(scale=0.1, size=phi.size)
    geometry = dict(x0=50.0, y0=50.0, sma=20.0, eps=0.3, pa=0.5)
    expected = compute_parameter_errors(phi, intens, gradient=-0.8, **geometry)
    scale = 1e-14
    got = compute_parameter_errors(phi, intens * scale, gradient=-0.8 * scale, **geometry)
    assert all(value > 0 for value in expected)
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_forced_photometry_of_too_few_samples_is_stop_code_3():
    """C15: the free-fit rule (six samples) holds in forced mode too."""
    image = _galaxy()
    mask = np.ones(image.shape, dtype=bool)
    mask[50, 68:72] = False  # four pixels on the ring
    result = extract_forced_photometry(image, mask, 50.0, 50.0, sma=20.0, eps=0.0, pa=0.0)
    assert result["stop_code"] == 3
    assert result["valid"] is False


def test_forced_photometry_of_one_sample_has_no_error_bar():
    """One sample has no scatter: its intens_err was 0.0, which reads as exact (C15)."""
    image = _galaxy()
    mask = np.ones(image.shape, dtype=bool)
    mask[50:52, 70:72] = False  # the 2 x 2 footprint of the sample at (70, 50)
    result = extract_forced_photometry(image, mask, 50.0, 50.0, sma=20.0, eps=0.0, pa=0.0)
    assert np.isfinite(result["intens"])
    assert np.isnan(result["intens_err"])


# --- curve of growth ------------------------------------------------------


def _profile(intens):
    return [
        {"sma": s, "eps": 0.2, "pa": 0.4, "x0": 50.0, "y0": 50.0, "intens": i}
        for s, i in zip([0.0, 2, 4, 6, 8, 10], intens)
    ]


def test_curve_of_growth_bridges_an_unmeasured_inner_ring():
    """One NaN ring made every later cog value NaN (C17)."""
    profile = _profile([np.nan, 9.0, np.nan, 5.0, 4.0, np.nan])
    cog = compute_cog(profile)
    assert np.isfinite(cog["cog"][:5]).all()
    assert np.isnan(cog["cog"][5]), "nothing beyond the last measured ring constrains it"
    assert cog["flag_cog_interpolated"].tolist() == [True, False, True, False, False, False]
    bridged = compute_cog(_profile([9.0, 9.0, 7.0, 5.0, 4.0, np.nan]))
    np.testing.assert_allclose(cog["cog"][:5], bridged["cog"][:5])


def test_curve_of_growth_without_gaps_is_unchanged():
    profile = _profile([10.0, 9.0, 7.0, 5.0, 4.0, 3.0])
    cog = compute_cog(profile)
    assert not cog["flag_cog_interpolated"].any()
    assert np.isfinite(cog["cog"]).all()
