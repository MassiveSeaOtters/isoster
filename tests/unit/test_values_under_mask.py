"""Pixel values under the mask enter no read (U7 fix 6, 1.6.0).

A masked pixel is read as a NaN pixel: the cubic spline is built with it replaced by the
nearest unmasked value, and a sample whose 2 x 2 bilinear footprint touches it is
dropped. Before, the cubic spline was built over the masked values (a saturated star
leaked into rings up to about 8 px away), the bilinear read blended them into samples
whose nearest pixel was unmasked, and a masked array's 1e20 fill made the fit fail.
Each test that compares fits fails on b0d815f.
"""

import warnings

import numpy as np
import pytest

from isoster import IsosterConfig, fit_image
from isoster._shared import _blank_masked_pixels, _fill_masked_variance
from isoster.multiband import IsosterConfigMB, fit_image_multiband
from isoster.multiband.sampling_mb import extract_isophote_data_multi_prepared, prepare_inputs
from isoster.sampling import _footprint_touches_mask, extract_isophote_data

SIZE = 151
CENTRE = (SIZE - 1) / 2.0
YY, XX = np.mgrid[:SIZE, :SIZE].astype(float)
STAR = np.hypot(XX - 105.0, YY - 90.0) < 7.0


def _galaxy(seed=9):
    dx, dy = XX - CENTRE, YY - CENTRE
    major = dx * np.cos(0.5) + dy * np.sin(0.5)
    minor = -dx * np.sin(0.5) + dy * np.cos(0.5)
    image = 100.0 * np.exp(-np.hypot(major, minor / 0.7) / 10.0)
    return image + np.random.default_rng(seed).normal(0.0, 1.0, image.shape)


def _rows(image, mask=None, variance_map=None, template=None, **settings):
    config = IsosterConfig(sma0=10.0, maxsma=60.0, eps=0.3, pa=0.5, **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image(image, mask, config, variance_map=variance_map, template=template)["isophotes"]


def _assert_same(got, expected, keys=("sma", "intens", "intens_err", "eps", "pa", "x0", "stop_code")):
    assert len(got) == len(expected) > 20
    for new, old in zip(got, expected):
        for key in keys:
            assert np.array_equal(new[key], old[key], equal_nan=True), (old["sma"], key, new[key], old[key])


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"sampling_interpolation": "bilinear"},
        {"use_eccentric_anomaly": True},
        {"integrator": "median", "nclip": 2},
    ],
)
@pytest.mark.parametrize("hidden", [65535.0, -999.0, 1e20])
def test_values_under_the_mask_do_not_change_a_fit(settings, hidden):
    """65535 under the mask moved a ring by 658 error bars (cubic); 1e20 made the fit fail."""
    image = _galaxy()
    reference = _rows(image, STAR, **settings)
    _assert_same(_rows(np.where(STAR, hidden, image), STAR, **settings), reference)


def test_a_masked_array_with_its_default_fill_is_fitted_like_nan_under_the_mask():
    image = _galaxy()
    reference = _rows(np.where(STAR, np.nan, image), STAR)
    _assert_same(_rows(np.ma.masked_array(np.where(STAR, 1e20, image), mask=STAR)), reference)


def test_forced_photometry_ignores_the_values_under_the_mask():
    image = _galaxy()
    template = _rows(image, STAR)
    reference = _rows(image, STAR, template=template)
    _assert_same(_rows(np.where(STAR, 65535.0, image), STAR, template=template), reference, keys=("sma", "intens"))


def test_variance_values_under_the_mask_do_not_enter_and_raise_no_warning():
    image = _galaxy()
    variance = np.full(image.shape, 1.0)
    reference = _rows(image, STAR, variance_map=variance)
    garbage = np.where(STAR, -5.0, variance)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = fit_image(image, STAR, IsosterConfig(sma0=10.0, maxsma=60.0, eps=0.3, pa=0.5), variance_map=garbage)
    assert not any("variance_map" in str(w.message) for w in caught)
    _assert_same(rows["isophotes"], reference)
    _assert_same(_rows(image, STAR, variance_map=np.where(STAR, 1e6, variance)), reference)


def test_multiband_values_under_a_band_mask_do_not_change_the_fit():
    image_g, image_r = _galaxy(1), 1.5 * _galaxy(2)
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g", sma0=10.0, maxsma=60.0, eps=0.3, pa=0.5)
    variances = [np.full(image_g.shape, 1.0), np.where(STAR, -1.0, 2.25)]

    def fit(g):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fit_image_multiband([g, image_r], [STAR, STAR], config, variance_maps=variances)["isophotes"]

    reference = fit(image_g)
    got = fit(np.where(STAR, 1e20, image_g))
    assert len(got) == len(reference) > 20
    for new, old in zip(got, reference):
        for key in ("intens_g", "intens_r", "eps", "x0", "stop_code"):
            assert np.array_equal(new[key], old[key], equal_nan=True), (old["sma"], key)


@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
def test_single_and_multi_band_reads_keep_the_same_samples_next_to_a_mask(interpolation):
    """One rule for both drivers: a sample whose 2 x 2 footprint touches the mask is dropped."""
    from isoster.multiband.sampling_mb import prepare_sampling_stack
    from isoster.sampling import mask_non_finite_pixels, prepare_sampling_image

    image = _blank_masked_pixels(_galaxy(), STAR)
    sampling_image, order = prepare_sampling_image(image, interpolation)
    mask = mask_non_finite_pixels(image, STAR, interpolation)
    stack, masks, _ = prepare_inputs([_galaxy()], STAR, None)
    sampling_stack, order_mb = prepare_sampling_stack(stack, interpolation)
    for sma in (20.0, 25.0, 31.0):
        single = extract_isophote_data(sampling_image, mask, CENTRE, CENTRE, sma, 0.3, 0.5, interpolation_order=order)
        multi = extract_isophote_data_multi_prepared(
            stack,
            masks,
            None,
            CENTRE,
            CENTRE,
            sma,
            0.3,
            0.5,
            sampling_stack=sampling_stack,
            interpolation_order=order_mb,
        )
        assert np.array_equal(single.angles, multi.angles)
        np.testing.assert_allclose(multi.intens[0], single.intens, rtol=1e-12)


def test_the_footprint_test_flags_every_sample_touching_a_masked_pixel():
    mask = np.zeros((6, 6), dtype=bool)
    mask[2, 3] = True
    x = np.array([2.9, 2.1, 3.6, 1.9, 5.0])
    y = np.array([1.2, 2.8, 2.0, 1.5, 5.0])
    # (2.9, 1.2): nearest pixel (3, 1) is good, footprint rows 1-2 x cols 2-3 holds (2, 3).
    assert _footprint_touches_mask(mask, x, y).tolist() == [True, True, True, False, False]


def test_without_a_mask_nothing_is_copied_or_changed():
    image = _galaxy()
    assert _blank_masked_pixels(image, None) is image
    assert _blank_masked_pixels(image, np.zeros(image.shape, bool)) is image
    variance = np.ones(image.shape)
    assert _fill_masked_variance(variance, None) is variance
    filled = _fill_masked_variance(np.where(STAR, -5.0, variance), STAR)
    assert np.array_equal(filled, variance)
