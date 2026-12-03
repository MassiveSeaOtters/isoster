"""The 1.5.1 speed changes of the multi-band fit leave its results where they were.

- The compiled ring read (``numba_kernels_mb.read_ring_stack``) returns, bit for
  bit, the arrays of the separate calls it replaces.
- The output row is built once per ring, from the best iteration.
- The compiled iteration (``numba_kernels_mb.joint_ring_iteration``) agrees with
  the separate functions to rounding, and only the settings it supports use it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from isoster.multiband import IsosterConfigMB, driver_mb, fit_image_multiband, fitting_mb, sampling_mb
from isoster.multiband.numba_kernels_mb import NUMBA_AVAILABLE
from isoster.multiband.sampling_mb import extract_isophote_data_multi_prepared, prepare_inputs, prepare_sampling_stack

needs_numba = pytest.mark.skipif(not NUMBA_AVAILABLE, reason="the compiled paths need numba")

SHAPE = (201, 221)
GEOMETRY = dict(x0=110.0, y0=100.0, eps=0.3, pa=0.6, sma0=12.0, minsma=2.0, maxsma=80.0)


def _sersic(scale, seed, n=2.0, effective_radius=18.0, eps=0.3, pa=0.6, noise=0.5):
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
    dx, dy = x - GEOMETRY["x0"], y - GEOMETRY["y0"]
    along = dx * np.cos(pa) + dy * np.sin(pa)
    across = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.sqrt(along**2 + (across / (1.0 - eps)) ** 2)
    bn = 2.0 * n - 1.0 / 3.0
    image = gaussian_filter(scale * 500.0 * np.exp(-bn * ((radius / effective_radius) ** (1.0 / n) - 1.0)), 1.2)
    return image + np.random.default_rng(seed).normal(0.0, noise, SHAPE)


@pytest.fixture(scope="module")
def bands():
    """Two noisy bands with holes: a mask, NaN pixels in one band, bad variances in the other."""
    random = np.random.default_rng(11)
    images = [_sersic(1.0, 1), _sersic(1.6, 2)]
    variances = [np.full(SHAPE, 0.25) * random.uniform(0.8, 1.2, SHAPE) for _ in images]
    mask = np.zeros(SHAPE, dtype=bool)
    mask[60:75, 120:140] = True
    mask[random.uniform(size=SHAPE) > 0.995] = True
    images[0][130:134, 80:90] = np.nan
    images[0][:, 131] = np.nan  # a dead column: every ring beyond 21 px crosses it
    variances[1][90:96, 150:153] = np.nan
    variances[1][78, :] = np.nan  # a row without a usable variance
    variances[1][40, 100] = -1.0
    return images, mask, variances


def _fields(data):
    return dict(
        angles=data.angles,
        phi=data.phi,
        intens=data.intens,
        radii=data.radii,
        variances=data.variances,
        n_samples=data.n_samples,
        valid_count=data.valid_count,
        n_valid_per_band=data.n_valid_per_band,
    )


def _assert_same_ring(a, b):
    a, b = _fields(a), _fields(b)
    for key in a:
        if a[key] is None or b[key] is None:
            assert a[key] is None and b[key] is None, key
        else:
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), key


@needs_numba
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
@pytest.mark.parametrize("use_variance", [True, False])
@pytest.mark.parametrize("use_mask", [True, False])
@pytest.mark.parametrize("use_eccentric_anomaly", [False, True])
def test_compiled_read_returns_the_arrays_of_the_separate_calls(
    bands, monkeypatch, interpolation, use_variance, use_mask, use_eccentric_anomaly
):
    images, mask, variances = bands
    image_stack, masks_resolved, var_stack = prepare_inputs(
        images, mask if use_mask else None, variances if use_variance else None
    )
    sampling_stack, order = prepare_sampling_stack(image_stack, interpolation)
    if use_variance:
        # Zero and negative variances that were not marked NaN beforehand: the read drops them itself.
        var_stack[0, 100:104, 140:146] = -1.0
        var_stack[1, 120:123, 125:131] = 0.0
        var_stack[1, 117:120, 139:144] = np.inf
    # Small, crossing the mask and the holes, and partly off the image.
    rings = [(110.0, 100.0, 1.5, 0.1, 0.2), (112.3, 98.7, 35.0, 0.3, 0.6), (140.0, 60.0, 90.0, 0.55, 2.1)]

    def read(x0, y0, sma, eps, pa):
        return extract_isophote_data_multi_prepared(
            image_stack,
            masks_resolved,
            var_stack,
            x0,
            y0,
            sma,
            eps,
            pa,
            use_eccentric_anomaly=use_eccentric_anomaly,
            sampling_stack=sampling_stack,
            interpolation_order=order,
        )

    compiled = [read(*ring) for ring in rings]
    monkeypatch.setattr(sampling_mb, "read_ring_stack", None)
    separate = [read(*ring) for ring in rings]
    for a, b in zip(compiled, separate):
        _assert_same_ring(a, b)
    assert compiled[1].valid_count < compiled[1].n_samples  # the dead column is on this ring
    assert 0 < compiled[2].valid_count < compiled[2].n_samples  # and this one leaves the image


@needs_numba
def test_compiled_read_takes_per_band_masks_and_not_loose_validity(bands, monkeypatch):
    """Per-band masks are read by the compiled call (a sample is dropped when any band's mask flags it); loose validity is not."""
    images, mask, variances = bands
    calls = []
    original = sampling_mb.read_ring_stack

    def counting(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(sampling_mb, "read_ring_stack", counting)

    def read(masks, loose=False):
        image_stack, masks_resolved, var_stack = prepare_inputs(images, masks, variances)
        return extract_isophote_data_multi_prepared(
            image_stack, masks_resolved, var_stack, 112.3, 98.7, 35.0, 0.3, 0.6, loose_validity=loose
        )

    shared = read(mask)
    assert len(calls) == 1
    per_band = read([mask, mask.copy()])
    assert len(calls) == 2
    _assert_same_ring(shared, per_band)
    # Different masks per band, one band without a mask, and a mask of another dtype.
    other = np.zeros(SHAPE, dtype=bool)
    other[95:125, 135:150] = True
    for masks in ([mask, other], [None, other], [mask | other, None]):
        calls.clear()
        compiled = read(masks)
        assert len(calls) == 1
        monkeypatch.setattr(sampling_mb, "read_ring_stack", None)
        separate = read(masks)
        monkeypatch.setattr(sampling_mb, "read_ring_stack", counting)
        _assert_same_ring(compiled, separate)
    assert read([mask, other]).valid_count < min(read(mask).valid_count, read(other).valid_count)
    calls.clear()
    read(mask, loose=True)
    image_stack, masks_resolved, var_stack = prepare_inputs(images, mask, variances)
    extract_isophote_data_multi_prepared(
        image_stack, [m.astype(np.float32) for m in masks_resolved], var_stack, 112.3, 98.7, 35.0, 0.3, 0.6
    )
    assert not calls


@pytest.mark.parametrize("per_band_masks", [False, True])
def test_fit_is_the_same_with_and_without_the_compiled_read(bands, monkeypatch, per_band_masks):
    """Bit for bit: the compiled read and the compiled ring statistics of the two gradients.

    The compiled iteration is switched off in both fits; it agrees to rounding only.
    """
    images, mask, variances = bands
    if per_band_masks:
        other = np.zeros(SHAPE, dtype=bool)
        other[95:125, 135:150] = True
        mask = [mask, other]
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", None)
    config = IsosterConfigMB(bands=["g", "r"], reference_band="r", debug=True, **GEOMETRY)

    def fit():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fit_image_multiband(images, masks=mask, variance_maps=variances, config=config)["isophotes"]

    compiled = fit()
    monkeypatch.setattr(sampling_mb, "read_ring_stack", None)
    separate = fit()
    assert len(compiled) == len(separate) > 20
    for a, b in zip(compiled, separate):
        assert a.keys() == b.keys()
        for key in a:
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)


def test_output_row_is_built_once_per_ring(bands, monkeypatch):
    images, mask, variances = bands
    built = []
    original = fitting_mb._best_iteration_row

    def counting(**inputs):
        built.append(inputs["sma"])
        return original(**inputs)

    monkeypatch.setattr(fitting_mb, "_best_iteration_row", counting)
    config = IsosterConfigMB(bands=["g", "r"], reference_band="r", **GEOMETRY)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        isophotes = fit_image_multiband(images, masks=mask, variance_maps=variances, config=config)["isophotes"]
    assert sum(int(iso["niter"]) for iso in isophotes) > 3 * len(isophotes)  # several iterations per ring
    assert len(built) == len(set(built)) <= len(isophotes)


# ---------------------------------------------------------------------------
# The compiled iteration (numba_kernels_mb.joint_ring_iteration)
# ---------------------------------------------------------------------------


def _separate_iteration(stacks, ring, weights, scale, use_eccentric_anomaly, clip=(3.0, 1, None, None)):
    """The four steps the compiled iteration replaces, with the separate functions."""
    image_stack, masks_resolved, var_stack, sampling_stack, order = stacks
    data = extract_isophote_data_multi_prepared(
        image_stack,
        masks_resolved,
        var_stack,
        *ring,
        use_eccentric_anomaly=use_eccentric_anomaly,
        sampling_stack=sampling_stack,
        interpolation_order=order,
    )
    angles, _, intens, variances, _ = fitting_mb._per_band_sigma_clip(
        data.angles, data.phi, data.intens, data.variances, *clip
    )
    if len(angles) < 6 + len(weights):
        return angles, intens, variances, data.valid_count, None, None, np.nan, np.nan
    coeffs, covariance, _ = fitting_mb.fit_first_and_second_harmonics_joint(
        angles, intens, weights, variances, per_band_gradients=scale
    )
    band_scale = None if scale is None else np.where(np.isfinite(scale), scale, 0.0)
    residuals = intens - fitting_mb.evaluate_joint_model(angles, coeffs, len(weights), band_scale=band_scale)
    weighted = np.nan
    if variances is not None:
        fit_weights = weights[:, None] / variances
        weighted = float(np.sqrt(np.sum(fit_weights * residuals**2) / np.sum(fit_weights)))
    return angles, intens, variances, data.valid_count, coeffs, covariance, float(np.std(residuals)), weighted


def _compiled_iteration(stacks, ring, weights, scale, use_eccentric_anomaly, clip=(3.0, 3.0, 1)):
    from isoster.multiband.numba_kernels_mb import joint_ring_iteration

    image_stack, masks_resolved, var_stack, sampling_stack, order = stacks
    mask = masks_resolved[0]
    return joint_ring_iteration(
        sampling_stack if order == 3 else image_stack,
        image_stack,
        order,
        (mask if mask is not None else image_stack[0],),
        int(mask is not None),
        var_stack if var_stack is not None else image_stack,
        var_stack is not None,
        *ring,
        use_eccentric_anomaly,
        *clip,
        weights,
        np.ones(len(weights)) if scale is None else np.where(np.isfinite(scale), scale, 0.0),
    )


@needs_numba
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
@pytest.mark.parametrize("use_variance", [True, False])
@pytest.mark.parametrize("use_eccentric_anomaly", [False, True])
@pytest.mark.parametrize(
    "weights, scale",
    [
        ((1.0, 1.0), None),  # amplitudes, equal weights
        ((1.0, 1.0), (-3.0, -5.5)),  # geometry steps: each band scaled by its gradient
        ((0.3, 2.0), (-3.0, np.nan)),  # unequal weights; a band without a gradient
    ],
)
def test_compiled_iteration_agrees_with_the_separate_functions(
    bands, interpolation, use_variance, use_eccentric_anomaly, weights, scale
):
    images, mask, variances = bands
    image_stack, masks_resolved, var_stack = prepare_inputs(images, mask, variances if use_variance else None)
    stacks = (image_stack, masks_resolved, var_stack, *prepare_sampling_stack(image_stack, interpolation))
    weights = np.array(weights)
    scale = None if scale is None else np.array(scale)
    for ring in [(110.0, 100.0, 4.0, 0.1, 0.2), (112.3, 98.7, 35.0, 0.3, 0.6), (140.0, 60.0, 90.0, 0.55, 2.1)]:
        old = _separate_iteration(stacks, ring, weights, scale, use_eccentric_anomaly)
        new = _compiled_iteration(stacks, ring, weights, scale, use_eccentric_anomaly)
        # Same samples, bit for bit, before and after clipping.
        assert new[3] == old[3]
        assert np.array_equal(new[0], old[0])
        assert np.array_equal(new[1], old[1])
        if use_variance:
            assert np.array_equal(new[2], old[2])
        else:
            assert old[2] is None and new[2].shape == (2, 0)
        # Same fit, to rounding.
        errors = np.sqrt(np.diagonal(old[5]))
        if not use_variance:
            errors = errors * old[6]  # (A^T A)^-1 is not yet a covariance without a variance map
        assert np.max(np.abs(new[4] - old[4]) / errors) < 1e-8
        diagonal = np.sqrt(np.diagonal(old[5]))
        assert np.all(np.abs(new[5] - old[5]) <= 1e-8 * np.outer(diagonal, diagonal))
        assert new[6] == pytest.approx(old[6], rel=1e-10)
        if use_variance:
            assert new[7] == pytest.approx(old[7], rel=1e-10)
        else:
            assert np.isnan(new[7])


@needs_numba
def test_compiled_iteration_clips_each_band_and_keeps_the_common_samples(bands):
    """Heavy-tailed noise puts many samples near every limit, so each part of the rule decides something."""
    images, mask, variances = bands
    random = np.random.default_rng(5)
    noisy = [image + 20.0 * random.standard_t(2, SHAPE) for image in images]
    image_stack, masks_resolved, var_stack = prepare_inputs(noisy, mask, variances)
    stacks = (image_stack, masks_resolved, var_stack, *prepare_sampling_stack(image_stack, "cubic"))
    ring = (112.3, 98.7, 35.0, 0.0, 0.0)
    kept = {}
    for low, high, passes in [(3.0, 3.0, 1), (1.2, 2.5, 1), (2.5, 1.2, 1), (2.0, 2.0, 1), (2.0, 2.0, 4), (9.0, 9.0, 0)]:
        old = _separate_iteration(stacks, ring, np.ones(2), None, False, clip=(7.0, passes, low, high))
        new = _compiled_iteration(stacks, ring, np.ones(2), None, False, clip=(low, high, passes))
        assert np.array_equal(new[0], old[0]), (low, high, passes)
        kept[(low, high, passes)] = set(new[0])
        n_valid = new[3]
    assert len(kept[(9.0, 9.0, 0)]) == n_valid  # no clipping
    assert kept[(1.2, 2.5, 1)] != kept[(2.5, 1.2, 1)]  # the two limits are not interchangeable
    assert len(kept[(2.0, 2.0, 4)]) < len(kept[(2.0, 2.0, 1)]) < n_valid  # later passes clip more
    # A sample is dropped as soon as one band drops it.
    for band in range(2):
        alone = _compiled_iteration(
            (
                image_stack[band : band + 1],
                masks_resolved[:1],
                var_stack[band : band + 1],
                stacks[3][band : band + 1],
                3,
            ),
            ring,
            np.ones(1),
            None,
            False,
            clip=(2.0, 2.0, 1),
        )
        assert kept[(2.0, 2.0, 1)] < set(alone[0])


@needs_numba
def test_compiled_iteration_does_not_fit_a_ring_with_too_few_samples(bands):
    images, _, variances = bands
    mask = np.ones(SHAPE, dtype=bool)
    mask[96:101, 112:125] = False  # leaves 7 of the 64 samples of this ring: one short of 6 + 2 bands
    image_stack, masks_resolved, var_stack = prepare_inputs(images, mask, variances)
    stacks = (image_stack, masks_resolved, var_stack, *prepare_sampling_stack(image_stack, "cubic"))
    angles, intens, _, n_valid, coeffs, covariance, rms, weighted_rms = _compiled_iteration(
        stacks, (110.0, 100.0, 9.0, 0.2, 0.3), np.ones(2), None, False, clip=(3.0, 3.0, 0)
    )
    assert len(angles) == n_valid == 7 and intens.shape == (2, 7)
    assert not coeffs.any() and not covariance.any() and np.isnan(rms) and np.isnan(weighted_rms)


def _fit(images, mask, variances, **overrides):
    settings = dict(bands=["g", "r"], reference_band="r", debug=True, **GEOMETRY)
    settings.update(overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image_multiband(images, masks=mask, variance_maps=variances, config=IsosterConfigMB(**settings))[
            "isophotes"
        ]


def _count_compiled_iterations(monkeypatch):
    calls = []
    original = fitting_mb.joint_ring_iteration

    def counting(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", counting)
    return calls


@needs_numba
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"sampling_interpolation": "bilinear"},
        {"use_eccentric_anomaly": True},
        {"geometry_parameterized_solve": False},
        {"band_weights": {"g": 0.4, "r": 1.7}},
        {"nclip": 3, "sclip_low": 2.5, "sclip_high": 2.0},
        {"multiband_higher_harmonics": "shared"},
        {"use_outer_center_regularization": True},
        {"no_variance": True},
        {"per_band_masks": True},
        {"linear_growth": True, "astep": 3.0},
        {"use_lazy_gradient": False},
    ],
    ids=lambda overrides: ",".join(overrides) or "default",
)
def test_fit_with_the_compiled_iteration_agrees_with_the_separate_functions(bands, monkeypatch, overrides):
    images, mask, variances = bands
    overrides = dict(overrides)
    if overrides.pop("no_variance", False):
        variances = None
    if overrides.pop("per_band_masks", False):
        other = np.zeros(SHAPE, dtype=bool)
        other[95:125, 135:150] = True
        mask = [mask, other]
    calls = _count_compiled_iterations(monkeypatch)
    compiled = _fit(images, mask, variances, **overrides)
    assert len(calls) == sum(int(iso["niter"]) for iso in compiled if iso["sma"] > 0)
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", None)
    separate = _fit(images, mask, variances, **overrides)
    assert len(compiled) == len(separate) > 20
    _assert_same_fit(compiled, separate)


def _assert_same_fit(compiled, separate):
    """Same stop codes and counts; values within 1e-6 of their error (1e-7 relative without one)."""
    for a, b in zip(compiled, separate):
        assert a.keys() == b.keys()
        assert (a["stop_code"], a["niter"], a["ndata"], a["nflag"]) == (
            b["stop_code"],
            b["niter"],
            b["ndata"],
            b["nflag"],
        ), a["sma"]
        for key in a:
            value, reference = np.asarray(a[key], dtype=float), np.asarray(b[key], dtype=float)
            name, _, band = key.rpartition("_")  # a3_g -> a3_err_g, intens_g -> intens_err_g
            error = b.get(f"{key}_err", b.get(f"{name}_err_{band}", 0.0))
            tolerance = 1e-6 * error if error and np.isfinite(error) else 1e-7 * abs(reference)
            assert np.isnan(value) == np.isnan(reference), (a["sma"], key)
            if not np.isnan(reference):
                assert abs(value - reference) <= tolerance + 1e-300, (a["sma"], key, value, reference)


@needs_numba
@pytest.mark.parametrize(
    "overrides",
    [
        {"loose_validity": True},
        {"harmonic_combination": "ref"},
        {"multiband_higher_harmonics": "simultaneous_in_loop"},
        {"fit_per_band_intens_jointly": False},
    ],
    ids=lambda overrides: ",".join(overrides),
)
def test_other_settings_keep_the_separate_functions(bands, monkeypatch, overrides):
    images, mask, variances = bands
    calls = _count_compiled_iterations(monkeypatch)
    isophotes = _fit(images, mask, variances, **overrides)
    assert len(isophotes) > 20 and not calls


@needs_numba
def test_singular_compiled_fit_falls_back_to_the_separate_functions(bands, monkeypatch):
    images, mask, variances = bands

    def singular(*args):
        raise np.linalg.LinAlgError("Matrix is singular to machine precision.")

    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", singular)
    fallback = _fit(images, mask, variances)
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", None)
    separate = _fit(images, mask, variances)
    assert len(fallback) == len(separate)
    for a, b in zip(fallback, separate):
        for key in a:
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)


@needs_numba
@pytest.mark.parametrize("damage", ["band without a gradient", "pooled gradient not finite"])
def test_compiled_iteration_follows_the_separate_functions_on_a_failed_gradient(bands, monkeypatch, damage):
    """Two corners of the geometry-step solve that a clean fit never reaches.

    A band whose gradient is not finite gets no weight in the shared terms, and when
    the pooled gradient is not finite the solution is not converted back to
    amplitudes, in which case the scatter is the one the separate code computes.
    The gradient function is made to fail on the second iteration of every ring.
    """
    images, mask, variances = bands
    original = fitting_mb.compute_joint_gradient
    calls_per_ring = {}

    def failing(image_stack, masks_resolved, var_stack, geometry, *args, **kwargs):
        gradient, error, per_band, per_band_errors = original(
            image_stack, masks_resolved, var_stack, geometry, *args, **kwargs
        )
        call = calls_per_ring[geometry["sma"]] = calls_per_ring.get(geometry["sma"], 0) + 1
        if damage == "band without a gradient" and call == 1 and per_band:
            per_band = [float("nan"), *per_band[1:]]
        if damage == "pooled gradient not finite" and call == 2:
            gradient, error = float("nan"), None
        return gradient, error, per_band, per_band_errors

    monkeypatch.setattr(fitting_mb, "compute_joint_gradient", failing)
    settings = dict(use_lazy_gradient=False, maxit=2, minit=1)
    calls = _count_compiled_iterations(monkeypatch)
    compiled = _fit(images, mask, variances, **settings)
    assert calls
    calls_per_ring.clear()
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", None)
    separate = _fit(images, mask, variances, **settings)
    assert len(compiled) == len(separate) > 20
    _assert_same_fit(compiled, separate)


@pytest.mark.parametrize("compiled", [True, False])
def test_output_row_is_that_of_the_best_iteration(bands, monkeypatch, compiled):
    """The row built when the ring ends carries the geometry of the iteration with the smallest harmonic.

    The geometry of every iteration is taken from its ring read and its largest
    geometry harmonic from the model evaluation (separate path) or from the
    arguments recorded for the row (compiled path).
    """
    if compiled and not NUMBA_AVAILABLE:
        pytest.skip("the compiled paths need numba")
    images, mask, variances = bands
    if not compiled:
        monkeypatch.setattr(fitting_mb, "joint_ring_iteration", None)
    state = {"ring_sma": None, "geometry": None, "iterations": []}
    checked = []

    sampler = fitting_mb.extract_isophote_data_multi_prepared
    kernel = fitting_mb.joint_ring_iteration
    evaluate = fitting_mb.evaluate_joint_model
    record_row = fitting_mb._best_iteration_row
    ring_fit = driver_mb.fit_isophote_mb

    def watching_sampler(image_stack, masks_resolved, var_stack, x0, y0, sma, eps, pa, **kwargs):
        if sma == state["ring_sma"]:
            state["geometry"] = (x0, y0, eps, pa)
        return sampler(image_stack, masks_resolved, var_stack, x0, y0, sma, eps, pa, **kwargs)

    def watching_kernel(*args):
        state["geometry"] = args[7:9] + args[10:12]  # x0, y0, eps, pa
        return kernel(*args)

    def watching_evaluate(angles, coeffs, n_bands, **kwargs):
        state["iterations"].append((float(np.max(np.abs(coeffs[n_bands : n_bands + 4]))), state["geometry"]))
        return evaluate(angles, coeffs, n_bands, **kwargs)

    def watching_row(**inputs):
        # On the compiled path the model is evaluated here only; the amplitudes of
        # the earlier iterations are not visible, so check the geometry handed over.
        geometry = (inputs["x0"], inputs["y0"], inputs["eps"], inputs["pa"])
        state["row_geometry"] = geometry
        return record_row(**inputs)

    def watching_ring_fit(images_, masks_, sma, *args, **kwargs):
        state.update(ring_sma=sma, geometry=None, iterations=[], row_geometry=None)
        row = ring_fit(images_, masks_, sma, *args, **kwargs)
        reported = (row["x0"], row["y0"], row["eps"], row["pa"])
        if state["row_geometry"] is not None:
            assert reported == state["row_geometry"]
        if not compiled and state["iterations"] and row["stop_code"] in (0, 2) and row["niter"] > 1:
            amplitudes = [amplitude for amplitude, _ in state["iterations"]]
            best = state["iterations"][int(np.argmin(amplitudes))][1]
            assert reported == best, (sma, amplitudes)
            checked.append(int(np.argmin(amplitudes)) != len(amplitudes) - 1)
        return row

    monkeypatch.setattr(fitting_mb, "extract_isophote_data_multi_prepared", watching_sampler)
    if compiled:
        monkeypatch.setattr(fitting_mb, "joint_ring_iteration", watching_kernel)
    monkeypatch.setattr(fitting_mb, "evaluate_joint_model", watching_evaluate)
    monkeypatch.setattr(fitting_mb, "_best_iteration_row", watching_row)
    monkeypatch.setattr(driver_mb, "fit_isophote_mb", watching_ring_fit)
    # Noisy enough that on several rings the harmonic of the last iteration is not the smallest.
    images = [_sersic(1.0, 1, noise=20.0), _sersic(1.6, 2, noise=20.0)]
    variances = [np.full(SHAPE, 400.0)] * 2
    isophotes = _fit(images, mask, variances)
    assert len(isophotes) > 20
    if not compiled:
        assert len(checked) > 20 and sum(checked) >= 3  # on some rings the best iteration is not the last
