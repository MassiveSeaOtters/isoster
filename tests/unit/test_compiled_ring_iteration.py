"""The compiled ring iteration against the separate functions it replaces."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates, spline_filter

import isoster.fitting as fitting
from isoster import fit_image
from isoster.config import IsosterConfig
from isoster.numba_kernels import NUMBA_AVAILABLE, _interpolate_pixel, ring_iteration
from isoster.sampling import extract_isophote_data

pytestmark = pytest.mark.skipif(not NUMBA_AVAILABLE, reason="the compiled iteration needs numba")


def _galaxy(size=121, noise=0.02, seed=3):
    """Exponential galaxy (eps 0.3, pa 0.5) with a planted lopsided term and noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size].astype(float)
    dx, dy = x - 60.3, y - 59.6
    major = dx * np.cos(0.5) + dy * np.sin(0.5)
    minor = -dx * np.sin(0.5) + dy * np.cos(0.5)
    radius = np.hypot(major, minor / 0.7)
    image = 50.0 * np.exp(-radius / 9.0) * (1.0 + 0.03 * np.cos(3 * np.arctan2(minor, major)))
    return image + rng.normal(scale=noise, size=image.shape)


def test_interpolation_matches_scipy():
    rng = np.random.default_rng(0)
    pixels = rng.normal(size=(40, 37))
    y = np.concatenate([rng.uniform(0, 39, 500), [0.0, 39.0, 0.0, 39.0, 12.0, 38.999999, 1e-9]])
    x = np.concatenate([rng.uniform(0, 36, 500), [0.0, 36.0, 36.0, 0.0, 36.0, 35.999999, 1e-9]])
    scratch_y, scratch_x = np.empty(4), np.empty(4)
    with_hole = pixels.copy()
    with_hole[20, 20] = np.nan
    for array, order in ((with_hole, 1), (spline_filter(pixels, order=3), 3)):
        expected = map_coordinates(array, np.array([y, x]), order=order, mode="constant", cval=np.nan, prefilter=False)
        got = np.array([_interpolate_pixel(array, yi, xi, order, scratch_y, scratch_x) for yi, xi in zip(y, x)])
        assert np.isnan(expected).any() == (order == 1)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-13, equal_nan=True)


@pytest.mark.parametrize("order", [1, 3])
@pytest.mark.parametrize("use_variance", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("sma", [3.0, 20.0, 70.0])  # the 70 px ring leaves the image
def test_iteration_matches_separate_functions(order, use_variance, use_mask, sma):
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    variance = np.full(image.shape, 0.02**2) * (1.0 + np.linspace(0, 1, image.shape[1]))[None, :]

    def on_ring(angle):
        """Pixel under the ring (x0 60.1, y0 59.9, eps 0.25, pa 0.6) at the given polar angle."""
        radius = sma * 0.75 / np.hypot(0.75 * np.cos(angle), np.sin(angle))
        x = 60.1 + radius * np.cos(angle) * np.cos(0.6) - radius * np.sin(angle) * np.sin(0.6)
        y = 59.9 + radius * np.cos(angle) * np.sin(0.6) + radius * np.sin(angle) * np.cos(0.6)
        return int(round(y)), int(round(x))

    # One feature per rejection rule, each placed on the ring: a bright blob for the
    # clipping, a masked block, and a block without a usable variance.
    for angle, kind in ((0.8, "blob"), (2.9, "mask"), (4.6, "variance")):
        row, column = on_ring(angle)
        if not (2 <= row < image.shape[0] - 2 and 2 <= column < image.shape[1] - 2):
            continue
        block = (slice(row - 1, row + 2), slice(column - 1, column + 2))
        if kind == "blob":
            image[block] += 30.0
        elif kind == "mask":
            mask[block] = True
        else:
            variance[block] = np.nan
    sampled = spline_filter(image, order=3) if order == 3 else image
    geometry = dict(x0=60.1, y0=59.9, sma=sma, eps=0.25, pa=0.6)

    data = extract_isophote_data(
        sampled,
        mask if use_mask else None,
        **geometry,
        variance_map=variance if use_variance else None,
        variance_map_prepared=True,
        interpolation_order=order,
    )
    extras = [data.variances] if use_variance else None
    clipped = fitting.sigma_clip(data.angles, data.intens, 2.5, 2, extra_arrays=extras)
    angles, intens = clipped[0], clipped[1]
    variances = clipped[3] if use_variance else None
    coeffs, covariance = fitting.fit_first_and_second_harmonics(angles, intens, variances=variances)
    rms = np.std(intens - fitting.harmonic_function(angles, coeffs))

    got = ring_iteration(
        sampled, order, mask, use_mask, variance, use_variance, 60.1, 59.9, sma, 0.25, 0.6, 2.5, 2.5, 2
    )
    assert got[7]
    assert got[3] == data.angles.size
    if sma == 20.0:
        # Every rule the fixtures were built for removes samples on this ring.
        n_ring = int(2 * np.pi * sma)
        unmasked = extract_isophote_data(sampled, None, **geometry, interpolation_order=order).angles.size
        assert unmasked == n_ring
        assert got[1].size < got[3], "nothing was clipped"
        if use_mask and not use_variance:
            assert got[3] < n_ring, "the mask removed nothing"
        if use_variance and not use_mask:
            assert got[3] < n_ring, "the variance map removed nothing"
        if use_variance and use_mask:
            only_mask = extract_isophote_data(sampled, mask, **geometry, interpolation_order=order).angles.size
            assert got[3] < only_mask < n_ring
    np.testing.assert_array_equal(got[0], angles)
    np.testing.assert_allclose(got[1], intens, rtol=1e-11, atol=1e-12)
    if use_variance:
        np.testing.assert_allclose(got[2], variances, rtol=1e-12)
    np.testing.assert_allclose(got[5], covariance, rtol=1e-8, atol=1e-12 * np.abs(covariance).max())
    coefficient_errors = np.sqrt(np.diagonal(covariance)) * (1.0 if use_variance else rms)
    assert np.max(np.abs(got[4] - coeffs) / coefficient_errors) < 1e-8
    np.testing.assert_allclose(got[6], rms, rtol=1e-9)


def test_short_arc_is_handed_back():
    image = _galaxy()
    mask = np.ones(image.shape, dtype=bool)
    mask[60:, 75:] = False  # leaves well under a quarter of a 20 px ring
    got = ring_iteration(image, 1, mask, True, image, False, 60.0, 60.0, 20.0, 0.1, 0.3, 3.0, 3.0, 1)
    assert got[1].size == 0 and not got[7]
    assert got[3] >= 6


def _fit(image, monkeypatch=None, variance=None, mask=None, **overrides):
    if monkeypatch is not None:
        # Every ring read, not only the fitted ring's, goes through the separate functions.
        monkeypatch.setattr(fitting, "ring_iteration", None)
        monkeypatch.setattr(fitting, "read_clipped_ring_samples", None)
    config = IsosterConfig(x0=60.0, y0=60.0, eps=0.2, pa=0.4, sma0=8.0, maxsma=45.0, **overrides)
    return fit_image(image, mask=mask, config=config, variance_map=variance)["isophotes"]


@pytest.mark.parametrize("overrides", [{}, {"sampling_interpolation": "bilinear"}, {"nclip": 0}])
@pytest.mark.parametrize("use_variance", [False, True])
def test_fit_agrees_with_separate_functions(monkeypatch, overrides, use_variance):
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    mask[30:38, 80:90] = True
    variance = np.full(image.shape, 0.02**2) if use_variance else None
    compiled = _fit(image, variance=variance, mask=mask, **overrides)
    separate = _fit(image, monkeypatch, variance=variance, mask=mask, **overrides)
    assert [ring["stop_code"] for ring in compiled] == [ring["stop_code"] for ring in separate]
    assert [ring["niter"] for ring in compiled] == [ring["niter"] for ring in separate]
    n_checked = 0
    for new, old in zip(compiled, separate):
        if old["stop_code"] != 0:
            continue
        for key in ("intens", "x0", "y0", "eps", "pa", "a3", "b3", "a4", "b4"):
            error = old.get(key + "_err", 0.0)
            if error > 0:
                assert abs(new[key] - old[key]) < 1e-6 * error, (old["sma"], key)
                n_checked += 1
        np.testing.assert_allclose(new["rms"], old["rms"], rtol=1e-8)
        np.testing.assert_allclose(new["intens_err"], old["intens_err"], rtol=1e-8)
        np.testing.assert_allclose(new["eps_err"], old["eps_err"], rtol=1e-6)
    assert n_checked > 100


@pytest.mark.parametrize("case", ["big_endian_image", "float32_image", "eccentric_anomaly"])
def test_unsupported_inputs_use_separate_functions(monkeypatch, case):
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    mask[30:38, 80:90] = True
    overrides = {"sampling_interpolation": "bilinear"}
    if case == "big_endian_image":
        image = image.astype(">f8")
    elif case == "float32_image":
        image = image.astype(np.float32)
    elif case == "eccentric_anomaly":
        overrides = {"use_eccentric_anomaly": True}
    calls = []
    original = fitting.ring_iteration
    monkeypatch.setattr(fitting, "ring_iteration", lambda *args: calls.append(1) or original(*args))
    first = _fit(image, mask=mask, **overrides)
    assert not calls
    second = _fit(image, monkeypatch, mask=mask, **overrides)
    for new, old in zip(first, second):
        assert all(np.array_equal(new[key], old[key], equal_nan=True) for key in old)


@pytest.mark.parametrize("dtype", [np.uint8, np.int64, np.float64])
def test_a_numeric_mask_is_read_as_its_boolean(dtype):
    """Since 1.6.0 fit_image turns a numeric mask into ``mask != 0`` at entry.

    The fit is then the boolean-mask fit, compiled path included. Before, such a
    mask took the separate functions, whose rings differ in the last digits.
    """
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    mask[30:38, 80:90] = True
    expected = _fit(image, mask=mask, sampling_interpolation="bilinear")
    numeric = _fit(image, mask=mask.astype(dtype), sampling_interpolation="bilinear")
    for new, old in zip(numeric, expected):
        assert all(np.array_equal(new[key], old[key], equal_nan=True) for key in old)


def test_compiled_iteration_is_used_by_the_python_loop(monkeypatch):
    calls = []
    monkeypatch.setattr(fitting, "ring_loop", None)
    original = fitting.ring_iteration
    monkeypatch.setattr(fitting, "ring_iteration", lambda *args: calls.append(1) or original(*args))
    _fit(_galaxy())
    assert len(calls) > 100


def test_fit_isophote_hands_a_short_arc_to_the_separate_functions(monkeypatch):
    image = _galaxy()
    mask = np.ones(image.shape, dtype=bool)
    mask[60:, 75:] = False
    config = IsosterConfig(sma0=20.0)
    start = {"x0": 60.0, "y0": 60.0, "eps": 0.1, "pa": 0.3}
    compiled = fitting.fit_isophote(image, mask, 20.0, start, config)
    monkeypatch.setattr(fitting, "ring_iteration", None)
    separate = fitting.fit_isophote(image, mask, 20.0, start, config)
    assert compiled["niter"] >= 1
    assert all(np.array_equal(compiled[key], separate[key], equal_nan=True) for key in separate)


def test_fit_singular_to_rounding_is_handed_back():
    """A ring that only clips an image corner: the inverse of its normal matrix can come back
    with a negative diagonal, which must not pass for a usable fit (review, 2026-12-02)."""
    rng = np.random.default_rng(5)
    y, x = np.mgrid[:801, :801].astype(float)
    image = 100.0 * np.exp(-np.hypot(x - 300.0, y - 300.0) / 150.0) + rng.normal(scale=0.01, size=(801, 801))
    dummy_mask = np.zeros((1, 1), dtype=bool)
    n_short_arcs = 0
    for sma in np.arange(690.0, 708.0, 0.05):
        got = ring_iteration(image, 1, dummy_mask, False, image, False, 300.0, 300.0, sma, 0.0, 0.0, 3.0, 3.0, 0)
        if got[3] >= 6:
            n_short_arcs += 1
            assert not got[7] or np.all(np.diagonal(got[5]) > 0), sma
    assert n_short_arcs > 20


@pytest.mark.parametrize("case", ["order_0", "variance_shape"])
def test_direct_calls_outside_the_supported_inputs_use_separate_functions(monkeypatch, case):
    image = _galaxy()
    keywords = {}
    if case == "order_0":
        keywords["interpolation_order"] = 0
    else:
        keywords.update(variance_map=np.full((40, 40), 4e-4), variance_map_prepared=True, interpolation_order=1)
    calls = []
    original = fitting.ring_iteration
    monkeypatch.setattr(fitting, "ring_iteration", lambda *args: calls.append(1) or original(*args))
    start = {"x0": 60.0, "y0": 60.0, "eps": 0.2, "pa": 0.4}
    fitting.fit_isophote(image, None, 12.0, start, IsosterConfig(sma0=12.0), **keywords)
    assert not calls


def test_ellipticity_of_one_is_rejected_as_before():
    with pytest.raises(ValueError, match="eps"):
        fitting.fit_isophote(_galaxy(), None, 12.0, {"x0": 60.0, "y0": 60.0, "eps": 1.0, "pa": 0.4}, IsosterConfig())


def test_rms_keeps_its_type():
    assert all(isinstance(ring["rms"], np.float64) for ring in _fit(_galaxy()) if ring["sma"] > 0)
