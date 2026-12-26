"""``intens_err_with_geometry``: the ring average's error with shared pixels and the geometry refit (1.6.0).

Follows the test plan of the research note (``outputs/research_intens_err/note-intensity-error.md``,
section 9): the interpolation kernel against ``map_coordinates``; the compiled kernel against
the NumPy reference on awkward rings; exact special cases; the geometry derivatives against
finite differences; scaling; noise-draw calibration at fixed geometry and (slow) on full fits;
the median; the columns in the fit's output.
"""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates, spline_filter1d

import isoster.intensity_error as intensity_error_module
import isoster.numba_kernels as numba_kernels
from isoster import IsosterConfig, fit_image
from isoster.driver import fit_central_pixel
from isoster.fitting import extract_forced_photometry
from isoster.intensity_error import (
    _axis_taps,
    geometry_derivatives,
    intensity_error_numpy,
    intensity_error_with_geometry,
    ring_sample_positions,
    sample_covariance_matrix,
)
from isoster.numba_kernels import (
    _compiled_intensity_error,
    _mean_intensity_error_numba,
    _ring_covariance_sums,
    _ring_intensity_error_numba,
)
from isoster.sampling import extract_isophote_data, prepare_sampling_image, ring_sample_count


def exact_axis_kernel(coordinates, order, length):
    """The read's exact weights along one axis, (n, length): the read of each unit impulse.

    The read is separable, so the 2-D weight of pixel (p, q) for sample i is
    ``exact_y[i, p] * exact_x[i, q]``.
    """
    impulses = np.eye(length)
    if order == 3:
        impulses = spline_filter1d(impulses, order=3, axis=1, mode="mirror")
    return np.column_stack(
        [
            map_coordinates(row, [coordinates], order=order, mode="constant", cval=np.nan, prefilter=False)
            for row in impulses
        ]
    )


def truncated_axis_kernel(coordinates, order, length):
    """The kernel's weights along one axis as a dense (n, length) matrix (mirrored taps summed)."""
    indices, weights = _axis_taps(coordinates, order, length)
    dense = np.zeros((coordinates.size, length))
    np.add.at(dense, (np.repeat(np.arange(coordinates.size), indices.shape[1]), indices.ravel()), weights.ravel())
    return dense


@pytest.mark.parametrize("order", [1, 3], ids=["bilinear", "cubic"])
def test_kernel_reproduces_the_read_including_mirrored_edges(order):
    rng = np.random.default_rng(1)
    shape = (40, 50)
    # A ring crossing the low x edge (mirrored taps) and points within 2 px of every edge.
    x, y, _, _ = ring_sample_positions(2.0 * np.pi * np.arange(160) / 160, 6.3, 20.2, 15.0, 0.3, 0.4)
    inside = (x >= 0) & (x <= 49) & (y >= 0) & (y <= 39)
    x = np.concatenate([x[inside], rng.uniform(0, 2, 30), rng.uniform(47, 49, 30), rng.uniform(0, 49, 60)])
    y = np.concatenate([y[inside], rng.uniform(0, 39, 60), rng.uniform(0, 2, 30), rng.uniform(37, 39, 30)])
    exact_y, exact_x = exact_axis_kernel(y, order, shape[0]), exact_axis_kernel(x, order, shape[1])
    kernel_y, kernel_x = truncated_axis_kernel(y, order, shape[0]), truncated_axis_kernel(x, order, shape[1])
    # sample_covariance_matrix assembles G = K K^T from those axis weights, mirrors included.
    covariance = sample_covariance_matrix(x, y, shape, order).toarray()
    np.testing.assert_allclose(covariance, (kernel_y @ kernel_y.T) * (kernel_x @ kernel_x.T), atol=1e-12)
    if order == 1:
        np.testing.assert_allclose(kernel_y, exact_y, atol=1e-12)
        np.testing.assert_allclose(kernel_x, exact_x, atol=1e-12)
        return
    # Cubic: at its 4 taps the kernel is the cardinal spline exactly (samples far from an
    # edge, where the mirror images are negligible) ...
    far = (x > 12) & (x < 37) & (y > 12) & (y < 27)
    on_taps = kernel_x[far] != 0.0
    np.testing.assert_allclose(kernel_x[far][on_taps], exact_x[far][on_taps], atol=1e-9)
    # ... and the truncation (the spline decays by 0.27 per pixel) leaves out weights of at
    # most 0.07, which changes the variance of the ring's mean by about 1 %.
    assert np.max(np.abs(kernel_x - exact_x)) < 0.08
    exact_covariance = (exact_y @ exact_y.T) * (exact_x @ exact_x.T)
    ring = slice(0, int(inside.sum()))
    weights = np.full(int(inside.sum()), 1.0 / inside.sum())
    truncated_variance = weights @ covariance[ring, ring] @ weights
    assert 0.97 < truncated_variance / (weights @ exact_covariance[ring, ring] @ weights) < 1.01
    assert 0.99 < np.trace(covariance) / np.trace(exact_covariance) < 1.005


def ring_case(name, order, use_map, seed=3):
    """Samples of one awkward ring: (shape, geometry, angles, intens, variances, variance_map)."""
    rng = np.random.default_rng(seed)
    shape = (81, 81)
    geometry = {"x0": 40.3, "y0": 39.6, "sma": 25.0, "eps": 0.3, "pa": 0.5}
    if name == "small":
        geometry["sma"] = 3.0
    elif name == "thin":
        geometry.update(sma=38.0, eps=0.92)
    elif name == "edge":
        geometry.update(x0=6.2, y0=40.1, sma=12.0, eps=0.2)
    elif name == "large":
        shape = (141, 141)
        geometry.update(x0=70.4, y0=69.8, sma=60.0, eps=0.4)
    n = ring_sample_count(geometry["sma"])
    angles = 2.0 * np.pi * np.arange(n) / n
    if name == "masked":
        angles = angles[(angles < 1.0) | (angles > 2.6)]
    elif name == "wrap":
        angles = angles[(angles < np.pi / 3) | (angles > 5 * np.pi / 3)]
    x, y, _, _ = ring_sample_positions(
        angles, geometry["x0"], geometry["y0"], geometry["sma"], geometry["eps"], geometry["pa"]
    )
    inside = (x >= 0) & (x <= shape[1] - 1) & (y >= 0) & (y <= shape[0] - 1)
    angles, x, y = angles[inside], x[inside], y[inside]
    intens = 10.0 + 0.5 * np.cos(2.0 * angles) + rng.normal(0.0, 1.0, angles.size)
    variances = variance_map = None
    if use_map:
        variance_map = rng.uniform(0.5, 2.0, shape)
        # Unusable pixels in the outer taps count with the ring's mean sampled variance.
        variance_map[int(y[3]) + 1, int(x[3]) + 1] = np.nan
        variance_map[int(y[7]), int(x[7]) - 1] = 0.0
        variances = map_coordinates(np.nan_to_num(variance_map, nan=1.0), [y, x], order=1)
        variances = np.where(variances > 0, variances, 1.0)
    return shape, geometry, angles, intens, variances, variance_map


def run_kernel(
    shape,
    order,
    geometry,
    angles,
    intens,
    variances,
    variance_map,
    median,
    free=(True, True, True),
    extra_orders=(),
    eccentric=False,
    kernel=_ring_intensity_error_numba,
):
    """The compiled kernel's own function (pure Python under NUMBA_DISABLE_JIT).

    ``kernel=_compiled_intensity_error`` is what a fit calls: the shorter routine for the
    mean and the five-term fit, this general one for the rest.
    """
    use_variance = variances is not None
    return kernel(
        shape[0], shape[1], order, geometry["x0"], geometry["y0"], geometry["sma"], geometry["eps"], geometry["pa"],
        angles, intens, variances if use_variance else np.zeros(1), use_variance,
        variance_map if use_variance else np.zeros((1, 1)), eccentric, np.asarray(extra_orders, dtype=np.int64),
        median, free[0], free[1], free[2], 0.0,
    )  # fmt: skip


@pytest.mark.parametrize("median", [False, True], ids=["mean", "median"])
@pytest.mark.parametrize("use_map", [False, True], ids=["no_map", "map"])
@pytest.mark.parametrize("order", [1, 3], ids=["bilinear", "cubic"])
@pytest.mark.parametrize("name", ["complete", "masked", "small", "thin", "edge", "wrap", "large"])
@pytest.mark.parametrize("kernel", [_ring_intensity_error_numba, _compiled_intensity_error], ids=["general", "chosen"])
def test_compiled_kernel_equals_reference(name, order, use_map, median, kernel):
    # Small rings take the kernel's pixel-buffer path for the mean, large ones and the
    # median the pair path; the NumPy reference builds the sparse K S K^T.
    shape, geometry, angles, intens, variances, variance_map = ring_case(name, order, use_map)
    compiled = run_kernel(shape, order, geometry, angles, intens, variances, variance_map, median, kernel=kernel)
    reference = intensity_error_numpy(
        shape,
        order,
        **geometry,
        angles=angles,
        intens=intens,
        variances=variances,
        variance_map=variance_map,
        median=median,
    )
    np.testing.assert_allclose(compiled, reference, rtol=1e-9)
    assert reference[1] > reference[0] > 0.0


def test_infinite_and_zero_variances_count_as_unusable():
    # The mean's routine may reorder sums, where np.isfinite would let an infinity through.
    shape, geometry, angles, intens, variances, variance_map = ring_case("complete", 3, True)
    x, y, _, _ = ring_sample_positions(angles, **geometry)
    for i, value in ((3, np.inf), (40, 0.0), (80, -1.0)):
        variance_map[int(y[i]) + 2, int(x[i])] = value
    expected = run_kernel(shape, 3, geometry, angles, intens, variances, variance_map, False)
    chosen = run_kernel(
        shape, 3, geometry, angles, intens, variances, variance_map, False, kernel=_compiled_intensity_error
    )
    assert np.all(np.isfinite(expected))
    np.testing.assert_allclose(chosen, expected, rtol=1e-9)


def test_nearly_degenerate_fit_takes_the_general_routine(monkeypatch):
    # A short arc: the shorter routine declines it and the answer is the general one's.
    shape, geometry, angles, intens, _, _ = ring_case("complete", 1, False)
    arc = angles < 0.6
    returned = []

    def recorded(*args):
        returned.append(_mean_intensity_error_numba(*args))
        return returned[-1]

    monkeypatch.setattr(numba_kernels, "_mean_intensity_error_numba", recorded)
    got = run_kernel(shape, 1, geometry, angles[arc], intens[arc], None, None, False, kernel=_compiled_intensity_error)
    assert len(returned) == 1 and not returned[0][2]
    general = run_kernel(shape, 1, geometry, angles[arc], intens[arc], None, None, False)
    np.testing.assert_array_equal(got, general)


@pytest.mark.parametrize(
    "free, extra_orders, eccentric",
    [
        ((True, False, True), (), False),
        ((False, True, True), (3, 4), False),
        ((True, True, True), (), True),
        ((False, False, False), (), False),
    ],
    ids=["eps_fixed", "isofit_design", "eccentric_anomaly", "all_fixed"],
)
@pytest.mark.parametrize("name", ["complete", "small"])
@pytest.mark.parametrize("kernel", [_ring_intensity_error_numba, _compiled_intensity_error], ids=["general", "chosen"])
def test_compiled_kernel_equals_reference_for_fit_options(name, free, extra_orders, eccentric, kernel):
    shape, geometry, angles, intens, variances, variance_map = ring_case(name, 3, False)
    compiled = run_kernel(
        shape, 3, geometry, angles, intens, None, None, False, free, extra_orders, eccentric, kernel=kernel
    )
    reference = intensity_error_numpy(
        shape, 3, **geometry, angles=angles, intens=intens, use_eccentric_anomaly=eccentric, extra_orders=extra_orders,
        free_center=free[0], free_eps=free[1], free_pa=free[2],
    )  # fmt: skip
    np.testing.assert_allclose(compiled, reference, rtol=1e-9)
    if not any(free):
        assert reference[1] == reference[0]  # nothing refitted: no geometry term


@pytest.mark.parametrize("order", [1, 3])
def test_samples_at_distinct_pixel_centres_are_independent(order):
    # At a pixel centre both reads return that pixel (the cardinal spline is 1 there and 0
    # at the other integers; a B-spline without the prefilter would give 2/3).
    x = np.array([3.0, 7.0, 12.0, 20.0, 5.0, 9.0, 14.0, 22.0])
    y = np.array([4.0, 4.0, 4.0, 4.0, 10.0, 15.0, 3.0, 18.0])
    covariance = sample_covariance_matrix(x, y, (25, 25), order).toarray()
    np.testing.assert_allclose(covariance, np.eye(8), atol=1e-12)
    variance_map = np.arange(625.0).reshape(25, 25) + 1.0
    mapped = sample_covariance_matrix(x, y, (25, 25), order, variance_map, fallback_variance=1.0).toarray()
    np.testing.assert_allclose(mapped, np.diag(variance_map[y.astype(int), x.astype(int)]), atol=1e-9)
    # The compiled sums: w^T G w = sum w^2, and the median's arcsin sum is N pi/2 with
    # unit densities, so the median's variance is exactly pi/2 times the mean's.
    weights = np.full(8, 1.0 / 8)
    design = np.ones((8, 1))
    sums_mean = _ring_covariance_sums(x, y, order, 25, 25, design, weights, False, np.zeros((1, 1)), 0.0, False)
    sums_median = _ring_covariance_sums(x, y, order, 25, 25, design, weights, False, np.zeros((1, 1)), 0.0, True)
    assert sums_mean[2] == pytest.approx(1.0 / 8, rel=1e-12)
    variance_median = sums_median[4] / (8**2 * sums_median[5] ** 2)
    assert variance_median == pytest.approx(np.pi / 2 * sums_mean[2], rel=1e-12)


def test_two_samples_at_one_point_are_fully_correlated():
    x = np.array([10.3, 10.3, 15.7])
    y = np.array([8.6, 8.6, 12.2])
    covariance = sample_covariance_matrix(x, y, (30, 30), 3).toarray()
    assert covariance[0, 1] == pytest.approx(covariance[0, 0], rel=1e-12)
    assert covariance[0, 1] == pytest.approx(covariance[1, 1], rel=1e-12)
    assert covariance[0, 2] == 0.0


def elliptical_radius(x, y, x0, y0, eps, pa):
    major = (x - x0) * np.cos(pa) + (y - y0) * np.sin(pa)
    minor = -(x - x0) * np.sin(pa) + (y - y0) * np.cos(pa)
    return np.hypot(major, minor / (1.0 - eps))


@pytest.mark.parametrize("eccentric", [False, True], ids=["polar", "eccentric_anomaly"])
def test_geometry_derivatives_match_finite_differences(eccentric):
    # D: how far each sample, read on the perturbed ellipse, sits off the original one.
    geometry = np.array([50.3, 49.1, 0.35, 0.7])  # x0, y0, eps, pa
    sma = 20.0
    angles = np.linspace(0.0, 2.0 * np.pi, 97)[:-1]
    _, _, major, minor = ring_sample_positions(
        angles, *geometry[:2], sma, *geometry[2:], use_eccentric_anomaly=eccentric
    )
    analytic = geometry_derivatives(major, minor, sma, geometry[2], geometry[3])
    step = 1e-6
    for k in range(4):
        shifted = geometry.copy()
        shifted[k] += step
        x, y, _, _ = ring_sample_positions(angles, *shifted[:2], sma, *shifted[2:], use_eccentric_anomaly=eccentric)
        numeric = (elliptical_radius(x, y, *geometry) - sma) / step
        np.testing.assert_allclose(analytic[:, k], numeric, atol=1e-5 * np.max(np.abs(numeric)) + 1e-8)


def read_ring(image, geometry, order, variance_map=None):
    sampling_image, read_order = prepare_sampling_image(image, "bilinear" if order == 1 else "cubic")
    data = extract_isophote_data(
        sampling_image, None, geometry["x0"], geometry["y0"], geometry["sma"], geometry["eps"], geometry["pa"],
        variance_map=variance_map, interpolation_order=read_order,
    )  # fmt: skip
    return data.angles, data.intens, data.variances


@pytest.mark.parametrize("order", [1, 3])
def test_error_scales_with_the_image_and_the_map(order):
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:81, :81]
    image = 200.0 * np.exp(-np.hypot(xx - 40.0, (yy - 40.0) / 0.7) / 10.0) + rng.normal(0.0, 1.0, (81, 81))
    geometry = {"x0": 40.2, "y0": 39.8, "sma": 15.0, "eps": 0.3, "pa": 0.4}
    angles, intens, _ = read_ring(image, geometry, order)
    base = np.array(intensity_error_with_geometry(image.shape, order, geometry, angles, intens))
    scaled = np.array(intensity_error_with_geometry(image.shape, order, geometry, angles, 3.0 * intens))
    shifted = np.array(intensity_error_with_geometry(image.shape, order, geometry, angles, intens + 50.0))
    np.testing.assert_allclose(scaled, 3.0 * base, rtol=1e-10)
    np.testing.assert_allclose(shifted, base, rtol=1e-8)
    variance_map = rng.uniform(0.5, 2.0, image.shape)
    angles, intens, variances = read_ring(image, geometry, order, variance_map)
    mapped = np.array(
        intensity_error_with_geometry(image.shape, order, geometry, angles, intens, variances, variance_map)
    )
    mapped_scaled = np.array(
        intensity_error_with_geometry(image.shape, order, geometry, angles, intens, 4.0 * variances, 4.0 * variance_map)
    )
    np.testing.assert_allclose(mapped_scaled, 2.0 * mapped, rtol=1e-10)


def fixed_geometry_ratio(order, sma, realisations, use_map=False, integrator="mean", seed=11):
    """Reported over actual scatter of forced photometry on a flat image with white noise."""
    size = int(2 * sma) + 21
    geometry = dict(x0=size / 2 - 0.3, y0=size / 2 + 0.2, sma=sma, eps=0.35, pa=0.6)
    variance_map = np.ones((size, size)) if use_map else None
    rng = np.random.default_rng(seed)
    values, variances = [], []
    for _ in range(realisations):
        image = 100.0 + rng.normal(0.0, 1.0, (size, size))
        sampling_image, read_order = prepare_sampling_image(image, "bilinear" if order == 1 else "cubic")
        row = extract_forced_photometry(
            image, None, **geometry, integrator=integrator, variance_map=variance_map, sampling_image=sampling_image,
            interpolation_order=read_order,
        )  # fmt: skip
        values.append(row["intens"])
        variances.append(row["intens_err_with_geometry"] ** 2)
    return np.sqrt(np.mean(variances)) / np.std(values, ddof=1)


@pytest.mark.parametrize("order", [1, 3], ids=["bilinear", "cubic"])
@pytest.mark.parametrize("sma", [3.0, 12.0, 50.0])
def test_fixed_geometry_error_matches_noise_draws(order, sma):
    # rms/sqrt(N) reads about 0.3-0.8 here (shared pixels); this fails if the kernel's
    # smoothing, the trace correction, the pair search or the wrap-around is lost.
    ratio = fixed_geometry_ratio(order, sma, 300)
    assert 0.85 < ratio < 1.15, ratio


def test_fixed_geometry_error_with_a_map_matches_noise_draws():
    ratio = fixed_geometry_ratio(3, 12.0, 300, use_map=True)
    assert 0.85 < ratio < 1.15, ratio


def test_median_error_matches_noise_draws_and_sits_between_the_limits():
    # The median of correlated samples: its variance over the mean's, R, lies strictly
    # between 1 and pi/2 (pi/2 holds only for independent samples).
    ratio = fixed_geometry_ratio(3, 12.0, 400, use_map=True, integrator="median")
    assert 0.9 < ratio < 1.1, ratio
    shape, geometry, angles, intens, _, _ = ring_case("complete", 3, False)
    variances, variance_map = np.ones(angles.size), np.ones(shape)
    arguments = dict(
        angles=angles,
        intens=intens,
        variances=variances,
        variance_map=variance_map,
        free_center=False,
        free_eps=False,
        free_pa=False,
    )
    mean = intensity_error_numpy(shape, 3, **geometry, **arguments)[0]
    median = intensity_error_numpy(shape, 3, **geometry, median=True, **arguments)[0]
    assert 1.05 < median / mean < np.pi / 2 - 0.05


def sersic_mock(seed, x0=100.0, y0=100.0):
    """The reviewer's mock: Sersic n = 1.5, r_e = 15, I_e = 100, eps 0.4, PA 0.6, noise 0.5."""
    yy, xx = np.mgrid[:201, :201]
    dx, dy = xx - x0, yy - y0
    major = dx * np.cos(0.6) + dy * np.sin(0.6)
    minor = -dx * np.sin(0.6) + dy * np.cos(0.6)
    radius = np.hypot(major, minor / 0.6)
    image = 100.0 * np.exp(-2.6741 * ((radius / 15.0) ** (1 / 1.5) - 1.0))
    return image + np.random.default_rng(seed).normal(0.0, 0.5, image.shape)


@pytest.mark.slow
@pytest.mark.parametrize("mask_name", ["complete", "quarter"])
def test_full_fit_error_matches_noise_draws(mask_name):
    # At fixed sma the refitted ellipse moves with the noise; without the geometry term
    # the quarter-masked rings read about 0.24 (research note, Table 1).
    yy, xx = np.mgrid[:201, :201]
    mask = (xx > 100) & (yy > 100) if mask_name == "quarter" else None
    config = IsosterConfig(sma0=10.0, maxsma=60.0, x0=100.0, y0=100.0)
    by_sma = {}
    for seed in range(100):
        for row in fit_image(sersic_mock(seed), mask=mask, config=config)["isophotes"]:
            if 15.0 < row["sma"] < 60.0 and row["stop_code"] in (0, 2):
                by_sma.setdefault(round(row["sma"], 6), []).append((row["intens"], row["intens_err_with_geometry"]))
    ratios = [
        np.median([error for _, error in rows]) / np.std([value for value, _ in rows], ddof=1)
        for rows in by_sma.values()
        if len(rows) >= 75
    ]
    assert len(ratios) >= 8
    assert 0.85 < np.median(ratios) < 1.3, ratios


def test_columns_in_free_fits_forced_photometry_and_the_centre():
    image = sersic_mock(1)
    config = IsosterConfig(sma0=10.0, maxsma=60.0, x0=100.0, y0=100.0, debug=True)
    isophotes = fit_image(image, config=config)["isophotes"]
    rings = [row for row in isophotes if row["sma"] > 0 and row["stop_code"] in (0, 2)]
    assert len(rings) > 20
    for row in rings:
        assert np.isfinite(row["intens_err_with_geometry"]) and np.isfinite(row["intens_err_fixed_geometry"])
        assert row["intens_err_with_geometry"] >= row["intens_err_fixed_geometry"] > 0.0
    # The centre: no ring, no noise estimate without a map; the pixel's own error with one.
    assert np.isnan(isophotes[0]["intens_err_with_geometry"])
    central = fit_central_pixel(image, None, 100.0, 100.0, config=config, variance_map=np.full(image.shape, 0.25))
    assert central["intens_err_with_geometry"] == pytest.approx(0.5)
    # Forced photometry fits nothing: only the fixed-geometry part.
    forced = fit_image(image, config=IsosterConfig(debug=True), template=isophotes)["isophotes"]
    for row in forced:
        if row["sma"] > 0:
            assert row["intens_err_with_geometry"] == row["intens_err_fixed_geometry"] > 0.0
    # Without debug the fixed-geometry part is not stored.
    plain = fit_image(image, config=IsosterConfig(sma0=10.0, maxsma=30.0, x0=100.0, y0=100.0))["isophotes"]
    assert all("intens_err_fixed_geometry" not in row and "intens_err_with_geometry" in row for row in plain)


def test_fixed_geometry_fit_reports_the_fixed_part():
    image = sersic_mock(2)
    config = IsosterConfig(
        sma0=10.0,
        maxsma=40.0,
        x0=100.0,
        y0=100.0,
        eps=0.4,
        pa=0.6,
        fix_center=True,
        fix_eps=True,
        fix_pa=True,
        debug=True,
    )
    for row in fit_image(image, config=config)["isophotes"][1:]:
        assert row["intens_err_with_geometry"] == row["intens_err_fixed_geometry"]


def test_too_few_samples_give_nan():
    shape, geometry, angles, intens, _, _ = ring_case("complete", 1, False)
    assert np.all(np.isnan(intensity_error_with_geometry(shape, 1, geometry, angles[:5], intens[:5])))
    assert np.all(np.isnan(intensity_error_with_geometry(shape, 1, geometry, angles[:5], intens[:5], compiled=False)))


def test_compiled_and_fallback_fits_agree(monkeypatch):
    if intensity_error_module.ring_intensity_error is None:
        pytest.skip("numba not available: the fit already uses the NumPy reference")
    image = sersic_mock(3)
    yy, xx = np.mgrid[:201, :201]
    variance_map = np.full(image.shape, 0.25)
    for integrator, mask, use_map in (("mean", None, False), ("median", (xx > 100) & (yy > 100), True)):
        config = IsosterConfig(sma0=10.0, maxsma=50.0, x0=100.0, y0=100.0, integrator=integrator, debug=True)
        arguments = dict(mask=mask, config=config, variance_map=variance_map if use_map else None)
        compiled = fit_image(image, **arguments)["isophotes"]
        monkeypatch.setattr(intensity_error_module, "ring_intensity_error", None)
        fallback = fit_image(image, **arguments)["isophotes"]
        monkeypatch.undo()
        for name in ("intens_err_with_geometry", "intens_err_fixed_geometry"):
            np.testing.assert_allclose(
                [row[name] for row in compiled], [row[name] for row in fallback], rtol=1e-9, equal_nan=True
            )
