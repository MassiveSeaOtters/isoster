"""The tuned compiled routines against the NumPy and SciPy code they stand in for.

Covers the comparison-ring read, the harmonic fit of one order, the spline filter, the
angle tables and the small matrix inverse. The compiled ring iteration has its own file,
``test_compiled_ring_iteration.py``.
"""

import warnings

import numpy as np
import pytest
from scipy.ndimage import map_coordinates, spline_filter

import isoster.fitting as fitting
import isoster.intensity_error as intensity_error
import isoster.numba_kernels as kernels
import isoster.ring_loop as ring_loop
import isoster.sampling as sampling
from isoster import fit_image
from isoster.config import IsosterConfig
from isoster.multiband.sampling_mb import prepare_sampling_stack
from isoster.numba_kernels import NUMBA_AVAILABLE
from isoster.sampling import extract_isophote_data, prepare_sampling_image

needs_numba = pytest.mark.skipif(not NUMBA_AVAILABLE, reason="the compiled routines need numba")

SIZE = 121
NOISE = 0.02


def _galaxy(seed=3):
    """Exponential galaxy (eps 0.3, pa 0.5) with a planted three-fold term and noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    dx, dy = x - 60.3, y - 59.6
    major = dx * np.cos(0.5) + dy * np.sin(0.5)
    minor = -dx * np.sin(0.5) + dy * np.cos(0.5)
    radius = np.hypot(major, minor / 0.7)
    image = 50.0 * np.exp(-radius / 9.0) * (1.0 + 0.03 * np.cos(3 * np.arctan2(minor, major)))
    return image + rng.normal(scale=NOISE, size=image.shape)


def _ring_position(angle, x0, y0, sma, eps, pa):
    """(row, column) of the pixel under an ellipse at the given polar angle."""
    radius = sma * (1.0 - eps) / np.hypot((1.0 - eps) * np.cos(angle), np.sin(angle))
    x = x0 + radius * np.cos(angle + pa)
    y = y0 + radius * np.sin(angle + pa)
    return int(round(y)), int(round(x))


def _disable_tuned_kernels(monkeypatch):
    """Send every step of a single-band fit through the NumPy and SciPy code."""
    for name in ("ring_iteration", "read_clipped_ring_samples", "harmonic_pair_fit"):
        monkeypatch.setattr(fitting, name, None)
    for name in ("cubic_spline_coefficients", "fill_non_finite"):
        monkeypatch.setattr(sampling, name, None)


# --- the comparison-ring read --------------------------------------------------------


@needs_numba
@pytest.mark.parametrize("order", [1, 3])
@pytest.mark.parametrize("use_variance", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize(
    "x0, y0, sma",
    [
        (60.1, 59.9, 3.0),  # small ring: 64 samples
        (60.1, 59.9, 25.0),  # well inside: read without edge handling
        (60.1, 59.9, 57.5),  # inside the image, closer to the edge than the margin
        (60.1, 59.9, 75.0),  # partly outside
        (4.2, 116.3, 12.0),  # around a corner
    ],
)
def test_ring_read_matches_separate_functions(order, use_variance, use_mask, x0, y0, sma):
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    variance = np.full(image.shape, NOISE**2) * (1.0 + np.linspace(0, 1, SIZE))[None, :]
    ellipse = dict(x0=x0, y0=y0, sma=sma, eps=0.25, pa=0.6)
    # One feature per rule, each on the ring: a blob to clip, masked pixels, no variance.
    # They sit at least 5 pixels apart, so that no rule hides another one's feature.
    planted = {}
    for angle in np.linspace(0.3, 6.5, 200):
        row, column = _ring_position(angle, **ellipse)
        spacing = min(5.0, sma)
        if not (2 <= row < SIZE - 2 and 2 <= column < SIZE - 2) or any(
            np.hypot(row - r, column - c) < spacing for r, c in planted.values()
        ):
            continue
        kind = ("blob", "mask", "variance")[len(planted)]
        planted[kind] = (row, column)
        if kind == "blob":
            image[row, column] += 300.0
        elif kind == "mask":
            mask[row, column] = True
        else:
            variance[row, column] = np.nan
            break
    assert set(planted) == {"blob", "mask", "variance"}
    sampled = spline_filter(image, order=3) if order == 3 else image

    data = extract_isophote_data(
        sampled,
        mask if use_mask else None,
        **ellipse,
        variance_map=variance if use_variance else None,
        variance_map_prepared=True,
        interpolation_order=order,
    )
    extras = [data.variances] if use_variance else None
    clipped = fitting.sigma_clip(data.angles, data.intens, 2.5, 2, 2.0, 3.0, extra_arrays=extras)
    assert clipped[1].size < data.intens.size, "nothing was clipped"
    everything = extract_isophote_data(sampled, None, **ellipse, interpolation_order=order)
    if use_mask or use_variance:
        assert data.intens.size < everything.intens.size, "no sample was dropped"

    intens, variances = kernels.read_clipped_ring_samples(
        sampled, order, mask, use_mask, variance, use_variance, x0, y0, sma, 0.25, 0.6, 2.0, 3.0, 2
    )
    np.testing.assert_allclose(intens, clipped[1], rtol=1e-11, atol=1e-11)
    if use_variance:
        np.testing.assert_allclose(variances, clipped[3], rtol=1e-12)
    else:
        assert variances.size == 0


@needs_numba
@pytest.mark.parametrize("order", [1, 3])
def test_ring_read_is_right_on_both_sides_of_the_edge_margin(order):
    """Rings a hair inside and outside the margin take different code; both must equal SciPy."""
    rng = np.random.default_rng(1)
    pixels = rng.normal(size=(50, 61))
    margin = kernels._INTERIOR_MARGIN
    for sma in (15.0, 21.4):
        for shift in (-1.0, -1e-9, 0.0, 1e-9, 1.0, margin, margin + 1.0):
            for x0, y0 in (
                (margin + sma - shift, 24.5),
                (60.0 - margin - sma + shift, 24.5),
                (30.0, margin + sma - shift),
                (30.0, 49.0 - margin - sma + shift),
            ):
                n_samples = sampling.ring_sample_count(sma)
                angle = 2.0 * np.pi * np.arange(n_samples) / n_samples
                positions = np.array([y0 + sma * np.sin(angle), x0 + sma * np.cos(angle)])
                expected = map_coordinates(
                    pixels, positions, order=order, mode="constant", cval=np.nan, prefilter=False
                )
                got, _ = kernels.read_clipped_ring_samples(
                    pixels, order, pixels > 9, False, pixels, False, x0, y0, sma, 0.0, 0.0, 3.0, 3.0, 0
                )
                np.testing.assert_allclose(got, expected[np.isfinite(expected)], rtol=1e-10, atol=1e-11)


@needs_numba
def test_ring_read_drops_a_nan_pixel_away_from_the_edge():
    image = _galaxy()
    row, column = _ring_position(1.0, 60.0, 60.0, 20.0, 0.2, 0.4)
    image[row, column] = np.nan
    expected = extract_isophote_data(image, None, 60.0, 60.0, 20.0, 0.2, 0.4).intens
    got, _ = kernels.read_clipped_ring_samples(
        image, 1, np.zeros((1, 1), bool), False, image, False, 60.0, 60.0, 20.0, 0.2, 0.4, 3.0, 3.0, 0
    )
    assert got.size == expected.size < sampling.ring_sample_count(20.0)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


@needs_numba
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("sma", [20.0, 75.0])  # read without and with edge handling
@pytest.mark.parametrize("where", ["image", "variance"])
def test_no_value_that_is_not_finite_gets_through(bad_value, sma, where):
    """The kernels are compiled with sums reordered, which must not remove their finite tests."""
    image = _galaxy()
    variance = np.full(image.shape, NOISE**2)
    (image if where == "image" else variance)[58:63, :] = bad_value
    no_mask = np.zeros((1, 1), bool)
    ring = (1, no_mask, False, variance, True, 60.0, 60.0, sma, 0.2, 0.4, 3.0, 3.0, 0)
    expected = extract_isophote_data(
        image, None, 60.0, 60.0, sma, 0.2, 0.4, variance_map=variance, variance_map_prepared=True
    )
    assert 6 < expected.intens.size < sampling.ring_sample_count(sma)
    for intens, variances in (
        kernels.read_clipped_ring_samples(image, *ring),
        kernels.ring_iteration(image, *ring)[1:3],
    ):
        assert np.isfinite(intens).all() and np.isfinite(variances).all()
        np.testing.assert_allclose(intens, expected.intens, rtol=1e-11, atol=1e-12)


@needs_numba
@pytest.mark.parametrize("center", [(np.nan, 60.0), (60.0, np.nan), (400.0, 60.0)])
def test_ring_read_without_a_usable_sample_is_empty(center):
    image = _galaxy()
    got, _ = kernels.read_clipped_ring_samples(
        image, 3, np.zeros((1, 1), bool), False, image, False, *center, 20.0, 0.2, 0.4, 3.0, 3.0, 1
    )
    assert got.size == 0


@needs_numba
@pytest.mark.parametrize("case", ["plain", "eccentric_anomaly", "float32", "integer_mask", "unprepared_variance"])
def test_only_supported_rings_use_the_compiled_read(monkeypatch, case):
    """The other inputs keep the separate functions, and the ring comes out the same."""
    image = _galaxy()
    keywords = dict(use_eccentric_anomaly=False, variance_map=None, variance_map_prepared=True)
    mask = np.zeros(image.shape, dtype=bool)
    mask[60:64, 70:80] = True
    if case == "eccentric_anomaly":
        keywords["use_eccentric_anomaly"] = True
    elif case == "float32":
        image = image.astype(np.float32)
    elif case == "integer_mask":
        mask = mask.astype(np.int32)
    elif case == "unprepared_variance":
        variance = np.full(image.shape, NOISE**2)
        variance[50:55, 40:80] = 0.0
        keywords.update(variance_map=variance, variance_map_prepared=False)

    def read():
        return fitting._read_clipped_ring(
            image, mask, 60.0, 60.0, 15.0, 0.2, 0.4, clip=(3.0, 1, None, None), interpolation_order=1, **keywords
        )

    calls = []
    original = fitting.read_clipped_ring_samples
    monkeypatch.setattr(fitting, "read_clipped_ring_samples", lambda *args: calls.append(1) or original(*args))
    first, _ = read()
    assert bool(calls) == (case == "plain")
    monkeypatch.setattr(fitting, "read_clipped_ring_samples", None)
    second, _ = read()
    np.testing.assert_allclose(first, second, rtol=1e-12 if case == "plain" else 0.0)


# --- the harmonic fit of one order ---------------------------------------------------


def _harmonic_samples(n_samples=200, seed=5, first=0.0, last=2.0 * np.pi):
    rng = np.random.default_rng(seed)
    phi = np.linspace(first, last, n_samples, endpoint=False)
    intens = 10.0 + 0.4 * np.sin(3 * phi) - 0.2 * np.cos(4 * phi) + rng.normal(scale=0.1, size=n_samples)
    return phi, intens, rng.uniform(0.005, 0.02, n_samples)


@needs_numba
@pytest.mark.parametrize("order", [3, 4, 7])
@pytest.mark.parametrize("use_variance", [False, True])
@pytest.mark.parametrize("last", [2.0 * np.pi, 1.2 * np.pi])  # a full ring, and part of one
def test_harmonic_fit_matches_the_design_matrix_solve(monkeypatch, order, use_variance, last):
    phi, intens, variances = _harmonic_samples(last=last)
    variances = variances if use_variance else None
    assert fitting._fit_harmonic_pair(phi, intens, order, variances) is not None
    compiled = fitting.compute_deviations(phi, intens, 12.0, -0.5, order, variances=variances, return_status=True)
    monkeypatch.setattr(fitting, "harmonic_pair_fit", None)
    reference = fitting.compute_deviations(phi, intens, 12.0, -0.5, order, variances=variances, return_status=True)
    assert compiled[4] == reference[4] == fitting.DEVIATIONS_MEASURED
    for value, expected, error in ((0, 0, 2), (1, 1, 3)):
        assert abs(compiled[value] - reference[expected]) < 1e-10 * reference[error]
    np.testing.assert_allclose(compiled[2:4], reference[2:4], rtol=1e-10)


@pytest.mark.parametrize("case", ["three_samples", "short_arc", "nan_sample", "repeated_angle"])
@pytest.mark.parametrize("use_variance", [False, True])
def test_harmonic_fits_that_cannot_be_trusted_use_the_reference(monkeypatch, case, use_variance):
    phi, intens, variances = _harmonic_samples()
    if case == "three_samples":
        phi, intens, variances = phi[:3].copy(), intens[:3].copy(), variances[:3].copy()
    elif case == "short_arc":
        phi, intens, variances = _harmonic_samples(first=1.0, last=1.02)
    elif case == "nan_sample":
        intens[4] = np.nan
    else:
        phi = np.full(phi.size, 0.7)
    variances = variances if use_variance else None
    assert fitting._fit_harmonic_pair(phi, intens, 3, variances) is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = fitting.compute_deviations(phi, intens, 12.0, -0.5, 3, variances=variances, return_status=True)
        monkeypatch.setattr(fitting, "harmonic_pair_fit", None)
        second = fitting.compute_deviations(phi, intens, 12.0, -0.5, 3, variances=variances, return_status=True)
    assert first[4] == second[4]
    np.testing.assert_array_equal(first[:4], second[:4])


@needs_numba
@pytest.mark.parametrize("use_variance", [False, True])
def test_harmonic_fit_does_not_depend_on_the_memory_layout(use_variance):
    phi, intens, variances = _harmonic_samples()
    strided = np.stack([phi, intens, variances], axis=1)  # each column is a strided view
    assert not strided[:, 1].flags.c_contiguous
    first = fitting._fit_harmonic_pair(phi, intens, 3, variances if use_variance else None)
    second = fitting._fit_harmonic_pair(strided[:, 0], strided[:, 1], 3, strided[:, 2] if use_variance else None)
    assert first is not None and first == second


def test_harmonic_fit_leaves_other_arrays_to_the_reference():
    phi, intens, variances = _harmonic_samples()
    assert fitting._fit_harmonic_pair(phi, intens.astype(np.float32), 3, None) is None
    assert fitting._fit_harmonic_pair(phi, intens[:-1], 3, None) is None
    assert fitting._fit_harmonic_pair(phi, intens, 3, variances[:-1]) is None


# --- the spline filter ---------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (2, 3), (3, 2), (7, 65), (64, 8), (65, 9), (130, 71)])
def test_spline_coefficients_match_scipy(shape):
    image = np.random.default_rng(2).normal(loc=5.0, size=shape)
    before = image.copy()
    got = sampling.spline_coefficients(image)
    np.testing.assert_allclose(got, spline_filter(image, order=3), rtol=0, atol=1e-13 * np.abs(got).max())
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("fraction", [0.002, 0.05, 0.4, 0.9, 0.995])
def test_filled_pixels_are_those_scipy_picks(monkeypatch, fraction):
    """Same source pixel for every hole, ties included, on images with holes of all sizes."""
    rng = np.random.default_rng(int(1000 * fraction))
    n_holes = 0
    for height, width in [(1, 40), (40, 1), (2, 3), (37, 61), (61, 37)] * 4:
        image = rng.random((height, width))
        image[rng.random(image.shape) < fraction] = rng.choice([np.nan, np.inf, -np.inf])
        image[height // 3 : height // 2, width // 4 : width // 2] = np.nan
        compiled = sampling.fill_non_finite_pixels(image)
        with monkeypatch.context() as patch:
            patch.setattr(sampling, "fill_non_finite", None)
            np.testing.assert_array_equal(compiled, sampling.fill_non_finite_pixels(image))
        n_holes += np.count_nonzero(~np.isfinite(image))
        assert np.isfinite(compiled).all() or not np.isfinite(image).any()
    assert n_holes > 10


@pytest.mark.parametrize("layout", ["fortran", "strided", "big_endian", "float32"])
def test_filling_accepts_every_layout(layout):
    image = _galaxy()
    image[20:24, 30:37] = np.nan
    expected = sampling.fill_non_finite_pixels(image)
    if layout == "fortran":
        other = np.asfortranarray(image)
    elif layout == "strided":
        other = np.repeat(image, 2, axis=1)[:, ::2]
    elif layout == "big_endian":
        other = image.astype(">f8")
    else:
        other, expected = image.astype(np.float32), expected.astype(np.float32)
    np.testing.assert_array_equal(sampling.fill_non_finite_pixels(other), expected)


@pytest.mark.parametrize("layout", ["fortran", "strided", "big_endian", "float32", "integer"])
def test_sampling_image_accepts_every_layout(layout):
    image = np.round(np.random.default_rng(4).normal(scale=50.0, size=(40, 52)))
    given = {
        "fortran": np.asfortranarray(image),
        "strided": np.repeat(image, 2, axis=1)[:, ::2],
        "big_endian": image.astype(">f8"),
        "float32": image.astype(np.float32),
        "integer": image.astype(np.int32),
    }[layout]
    coefficients, order = prepare_sampling_image(given, "cubic")
    assert order == 3 and coefficients.dtype == np.float64 and coefficients.dtype.isnative
    np.testing.assert_allclose(coefficients, spline_filter(image, order=3), rtol=0, atol=1e-11)


def test_multiband_and_single_band_coefficients_are_the_same_numbers():
    stack = np.random.default_rng(6).normal(size=(3, 45, 70))
    coefficients, _ = prepare_sampling_stack(stack, "cubic")
    for band, expected in zip(stack, coefficients):
        np.testing.assert_array_equal(prepare_sampling_image(band, "cubic")[0], expected)


# --- the angle tables and the matrix inverse -----------------------------------------


@needs_numba
def test_angle_table_is_kept_read_only_and_limited_in_number():
    angles, sines, cosines = kernels._ring_angle_table(97)
    np.testing.assert_array_equal(angles, 2.0 * np.pi * np.arange(97) / 97)
    np.testing.assert_allclose(sines, np.sin(angles), atol=1e-15)
    np.testing.assert_allclose(cosines, np.cos(angles), atol=1e-15)
    assert kernels._ring_angle_table(97)[0] is angles
    with pytest.raises(ValueError):
        sines[0] = 1.0
    assert kernels._ring_angle_table.cache_info().maxsize == kernels._ANGLE_TABLES_KEPT


@needs_numba
def test_returned_angles_do_not_share_the_table():
    """The fit keeps and may change the angles it gets; the kept table must not follow."""
    image = _galaxy()
    ring = (image, 1, np.zeros((1, 1), bool), False, image, False, 60.0, 60.0, 20.0, 0.2, 0.4, 3.0, 3.0, 0)
    angles = kernels.ring_iteration(*ring)[0]
    before = angles.copy()
    angles += 1.0
    np.testing.assert_array_equal(kernels.ring_iteration(*ring)[0], before)


def test_matrix_inverse_matches_lapack_and_flags_bad_matrices():
    design = np.random.default_rng(7).normal(size=(40, 5)) * np.array([1.0, 1e3, 1e-3, 5.0, 1.0])
    matrix = design.T @ design
    inverse, usable = kernels._invert_normal_matrix(matrix)
    assert usable
    scale = np.sqrt(np.outer(np.diagonal(inverse), np.diagonal(inverse)))
    assert np.max(np.abs(inverse - np.linalg.inv(matrix)) / scale) < 1e-12
    singular = np.ones((3, 3))
    nearly_singular = singular + np.diag([0.0, 1e-7, 1e-7])
    not_finite = np.diag([1.0, np.nan, 1.0])
    for bad in (singular, nearly_singular, -np.eye(3), not_finite, np.zeros((3, 3))):
        assert not kernels._invert_normal_matrix(bad)[1]


# --- whole fits ----------------------------------------------------------------------


@needs_numba
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"sampling_interpolation": "bilinear"},
        {"integrator": "median"},
        {"use_eccentric_anomaly": True},
        {"simultaneous_harmonics": True, "isofit_mode": "original"},
        {"linear_growth": True, "astep": 2.0},
        {"sclip_low": 2.0, "sclip_high": 2.5, "nclip": 3},
    ],
    ids=lambda value: "-".join(value) or "default",
)
@pytest.mark.parametrize("use_variance", [False, True])
def test_fit_agrees_with_the_numpy_and_scipy_code(monkeypatch, overrides, use_variance):
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    mask[30:38, 80:90] = True
    variance = np.full(image.shape, NOISE**2) if use_variance else None
    config = IsosterConfig(x0=60.0, y0=60.0, eps=0.2, pa=0.4, sma0=8.0, maxsma=45.0, **overrides)

    def fit():
        return fit_image(image, mask=mask, config=config, variance_map=variance)["isophotes"]

    tuned = fit()
    _disable_tuned_kernels(monkeypatch)
    reference = fit()
    assert [ring["stop_code"] for ring in tuned] == [ring["stop_code"] for ring in reference]
    assert [ring["niter"] for ring in tuned] == [ring["niter"] for ring in reference]
    n_checked = 0
    for new, old in zip(tuned, reference):
        assert set(new) == set(old)
        if old["stop_code"] != 0:
            continue
        for key in ("intens", "x0", "y0", "eps", "pa", "a3", "b3", "a4", "b4"):
            error = old.get(key + "_err", 0.0)
            if error > 0:
                assert abs(new[key] - old[key]) < 1e-6 * error, (old["sma"], key)
                n_checked += 1
        for key in ("rms", "intens_err", "eps_err", "a3_err", "b4_err"):
            if old["sma"] > 0:
                np.testing.assert_allclose(new[key], old[key], rtol=1e-6, err_msg=key)
    assert n_checked > 60


@needs_numba
def test_every_tuned_routine_is_used_by_default(monkeypatch):
    calls = {}

    def count(module, name):
        original = getattr(module, name)

        def counted(*args):
            calls[name] = calls.get(name, 0) + 1
            return original(*args)

        monkeypatch.setattr(module, name, counted)

    for name in ("ring_loop", "read_clipped_ring_samples", "harmonic_pair_fit"):
        count(fitting, name)
    for name in ("cubic_spline_coefficients", "fill_non_finite"):
        count(sampling, name)
    count(intensity_error, "ring_intensity_error")

    def refuse(*args, **kwargs):
        raise AssertionError("a default fit read a ring through the separate functions")

    monkeypatch.setattr(fitting, "extract_isophote_data", refuse)
    config = IsosterConfig(x0=60.0, y0=60.0, eps=0.2, pa=0.4, sma0=8.0, maxsma=40.0)
    fit_image(_galaxy(), config=config)
    assert calls["cubic_spline_coefficients"] == 1
    assert min(calls.values()) >= 1 and len(calls) == 6


@needs_numba
def test_warmup_runs_every_tuned_routine(monkeypatch):
    """Benchmarks call it before timing; it once kept an old argument list and raised TypeError."""
    names = {
        "ring_iteration": kernels,
        "read_clipped_ring_samples": kernels,
        "harmonic_pair_fit": kernels,
        "cubic_spline_coefficients": kernels,
        "fill_non_finite": kernels,
        "ring_intensity_error": kernels,
        "ring_loop": ring_loop,
    }
    called = set()
    for name, module in names.items():
        original = getattr(module, name)
        monkeypatch.setattr(
            module, name, lambda *args, name=name, original=original: called.add(name) or original(*args)
        )
    kernels.warmup_numba()
    assert called == set(names)


def test_fit_runs_without_the_compiled_routines(monkeypatch):
    """What an installation without numba does."""
    _disable_tuned_kernels(monkeypatch)
    config = IsosterConfig(x0=60.0, y0=60.0, eps=0.2, pa=0.4, sma0=8.0, maxsma=40.0)
    rings = fit_image(_galaxy(), config=config)["isophotes"]
    assert sum(ring["stop_code"] == 0 for ring in rings) > 15
