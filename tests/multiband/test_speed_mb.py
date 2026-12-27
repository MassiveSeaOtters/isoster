"""The 1.5.1 speed changes of the multi-band fit leave its results where they were.

- The compiled ring read (``numba_kernels_mb.read_ring_stack``) returns, bit for
  bit, the arrays of the separate calls it replaces.
- The output row is built once per ring, from the best iteration.
- The compiled iteration (``numba_kernels_mb.joint_ring_iteration``) agrees with
  the separate functions to rounding, and only the settings it supports use it.
- The compiled error step (``numba_kernels_mb.joint_error_covariance``, 1.6.0) agrees
  with its NumPy form to rounding (the variance-map shortcut bit for bit), runs once
  per ring, and moves only the error columns of a fit.
"""

from __future__ import annotations

import sys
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
    images[1][random.uniform(size=SHAPE) > 0.997] = np.nan  # isolated dead pixels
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


@pytest.mark.parametrize("loose_validity", [False, True])
def test_a_direct_read_keeps_no_sample_whose_nearest_pixel_is_masked(loose_validity):
    """``extract_isophote_data_multi`` does not blank masked pixels, as the fit does since 1.6.0.

    On that path the read's own mask test is what drops a masked sample, so it must look
    at the nearest pixel (not the truncated one) and at each band's own mask.
    """
    from isoster.multiband.sampling_mb import extract_isophote_data_multi
    from isoster.numba_kernels import compute_ellipse_coords

    yy, xx = np.mgrid[:80, :80]
    mask = (xx + 2 * yy) % 5 == 0  # dense, so the nearest and the truncated pixel often differ
    rng = np.random.default_rng(3)
    images = [rng.normal(100.0, 1.0, mask.shape) for _ in range(2)]
    for sma in (12.0, 21.0, 30.0):
        data = extract_isophote_data_multi(
            images, [mask, None], 40.0, 40.0, sma, 0.3, 0.5, loose_validity=loose_validity
        )
        x, y, _, phi = compute_ellipse_coords(data.n_samples, sma, 0.3, 0.5, 40.0, 40.0, False)
        kept_phi = data.phi_per_band[0] if loose_validity else data.phi
        kept = np.isin(phi, kept_phi)
        assert 0 < kept.sum() < data.n_samples
        assert not mask[(y[kept] + 0.5).astype(int), (x[kept] + 0.5).astype(int)].any()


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
@pytest.mark.parametrize(
    "settings",
    [{}, {"no_variance": True}, {"nclip": 3, "sclip_low": 1.5, "sclip_high": 2.5}],
    ids=["default", "no_variance", "asymmetric_clip"],
)
def test_fit_is_the_same_with_and_without_the_compiled_read(bands, monkeypatch, per_band_masks, settings):
    """Bit for bit: the compiled read and the compiled ring statistics of the two gradients.

    The compiled iteration is switched off in both fits; it agrees to rounding only.
    """
    images, mask, variances = bands
    if per_band_masks:
        other = np.zeros(SHAPE, dtype=bool)
        other[95:125, 135:150] = True
        mask = [mask, other]
    settings = dict(settings)
    if settings.pop("no_variance", False):
        variances = None
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", None)
    # The compiled harmonics agree to rounding only; they are compared in their own test.
    monkeypatch.setattr(fitting_mb, "harmonic_deviations", None)
    config = IsosterConfigMB(bands=["g", "r"], reference_band="r", debug=True, **GEOMETRY, **settings)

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
    # Leaves 7 of the 64 samples of this ring, one short of 6 + 2 bands (1.6.0: a sample
    # whose 2 x 2 neighbours touch the mask is dropped, so the window is a row wider).
    mask[95:101, 112:125] = False
    image_stack, masks_resolved, var_stack = prepare_inputs(images, mask, variances)
    stacks = (image_stack, masks_resolved, var_stack, *prepare_sampling_stack(image_stack, "cubic"))
    angles, intens, _, n_valid, coeffs, covariance, rms, weighted_rms, band_rms = _compiled_iteration(
        stacks, (110.0, 100.0, 9.0, 0.2, 0.3), np.ones(2), None, False, clip=(3.0, 3.0, 0)
    )
    assert len(angles) == n_valid == 7 and intens.shape == (2, 7)
    assert not coeffs.any() and not covariance.any() and np.isnan(rms) and np.isnan(weighted_rms)
    assert np.isnan(band_rms).all()


def _fit(images, mask, variances, **overrides):
    settings = dict(bands=["g", "r"], reference_band="r", debug=True, **GEOMETRY)
    settings.update(overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image_multiband(images, masks=mask, variance_maps=variances, config=IsosterConfigMB(**settings))[
            "isophotes"
        ]


def _count_compiled_iterations(monkeypatch):
    """Count the calls of the compiled iteration, with the loop around it run in Python."""
    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)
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

    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)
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
        if "pooling_weights" not in kwargs:
            # The seed of iteration 0 (1.6.0), measured before any solve: left intact,
            # so the calls counted below are those of the iterations, as before.
            return gradient, error, per_band, per_band_errors
        call = calls_per_ring[geometry["sma"]] = calls_per_ring.get(geometry["sma"], 0) + 1
        if damage == "band without a gradient" and call == 1 and per_band:
            per_band = [float("nan"), *per_band[1:]]
        if damage == "pooled gradient not finite" and call == 2:
            gradient, error = float("nan"), None
        return gradient, error, per_band, per_band_errors

    monkeypatch.setattr(fitting_mb, "compute_joint_gradient", failing)
    settings = dict(use_lazy_gradient=False, maxit=2, minit=1)
    calls = _count_compiled_iterations(monkeypatch)
    counted = fitting_mb.joint_ring_iteration
    raised = []

    def recording(*args):
        try:
            return counted(*args)
        except np.linalg.LinAlgError:
            raised.append(1)
            raise

    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", recording)
    compiled = _fit(images, mask, variances, **settings)
    # A NaN gradient handed to the compiled call makes it singular, and the separate
    # functions would then give the same rows: only the absence of a raise shows
    # that the band got zero weight in the compiled solve.
    assert calls and not raised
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
    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)  # its calls cannot be watched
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
    # (Noise 20 gave at least 3 such rings until iteration 0 was solved in geometry steps
    # (1.6.0), 2 since; noise 30 gives 6 of 38.)
    images = [_sersic(1.0, 1, noise=30.0), _sersic(1.6, 2, noise=30.0)]
    variances = [np.full(SHAPE, 900.0)] * 2
    isophotes = _fit(images, mask, variances)
    assert len(isophotes) > 20
    if not compiled:
        assert len(checked) > 20 and sum(checked) >= 3  # on some rings the best iteration is not the last


# ---------------------------------------------------------------------------
# 1.5.2: sums in NumPy's order, compiled gradient rings, harmonics, loose read
# ---------------------------------------------------------------------------


@needs_numba
def test_pairwise_sum_is_numpy_sum_to_the_last_bit():
    from isoster.multiband.numba_kernels_mb import _mean_and_variance, _pairwise_sum

    random = np.random.default_rng(3)
    sizes = [*range(1, 300), 511, 512, 513, 1000, 1024, 2047, 5000]
    if tuple(int(part) for part in np.__version__.split(".")[:2]) >= (2, 3):
        sizes.append(40001)  # older NumPy adds more than 8192 numbers in blocks of 8192
    for n in sizes:
        for _ in range(4):
            values = random.normal(3.0, 1.0, n) * 10.0 ** random.uniform(-8, 8)
            assert _pairwise_sum(values, 0, n) == np.add.reduce(values), n
            if n > 20:
                assert _pairwise_sum(values, 7, n - 11) == np.add.reduce(values[7 : n - 4]), n
            mean, variance = _mean_and_variance(values, n, np.empty(n))
            assert mean == np.mean(values) and variance == np.var(values), n


@needs_numba
def test_compiled_clipping_matches_on_a_band_that_is_constant_to_rounding(bands):
    """On a plateau the clipping limits sit within rounding of the samples; only equal sums give equal samples."""
    images, mask, variances = bands
    random = np.random.default_rng(8)
    n_different_counts = set()
    for trial in range(40):
        flat = [np.full(SHAPE, 37.25) * (1.0 + 1e-16 * random.integers(-3, 4, SHAPE)), images[1]]
        image_stack, masks_resolved, var_stack = prepare_inputs(flat, mask, variances)
        stacks = (image_stack, masks_resolved, var_stack, *prepare_sampling_stack(image_stack, "bilinear"))
        ring = (110.0 + trial * 0.37, 100.0, 20.0 + trial, 0.2, 0.3)
        old = _separate_iteration(stacks, ring, np.ones(2), None, False, clip=(3.0, 3, None, None))
        new = _compiled_iteration(stacks, ring, np.ones(2), None, False, clip=(3.0, 3.0, 3))
        assert np.array_equal(new[0], old[0]), trial
        n_different_counts.add(new[3] - len(new[0]))
    assert len(n_different_counts) > 1  # the clipping did drop samples on some of these rings


@needs_numba
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
@pytest.mark.parametrize("use_variance", [True, False])
@pytest.mark.parametrize("clip", [(3.0, 0, None, None), (3.0, 1, None, None), (9.0, 3, 1.5, 2.5)])
def test_ring_statistics_are_those_of_the_separate_calls(bands, interpolation, use_variance, clip):
    from isoster._shared import _ring_statistic_and_variance
    from isoster.multiband.numba_kernels_mb import ring_statistics
    from isoster.multiband.sampling_mb import compiled_read_arguments

    images, mask, variances = bands
    other = np.zeros(SHAPE, dtype=bool)
    other[95:125, 135:150] = True
    image_stack, masks_resolved, var_stack = prepare_inputs(images, [mask, other], variances if use_variance else None)
    sampling_stack, order = prepare_sampling_stack(image_stack, interpolation)
    arguments = compiled_read_arguments(image_stack, masks_resolved, var_stack, sampling_stack, order)
    assert arguments[4] == 2  # two distinct masks
    sclip, nclip, low, high = clip
    for ring in [(110.0, 100.0, 4.0, 0.1, 0.2), (112.3, 98.7, 35.0, 0.3, 0.6), (140.0, 60.0, 90.0, 0.55, 2.1)]:
        data = extract_isophote_data_multi_prepared(
            image_stack, masks_resolved, var_stack, *ring, sampling_stack=sampling_stack, interpolation_order=order
        )
        _, _, intens, kept_variances, _ = fitting_mb._per_band_sigma_clip(
            data.angles, data.phi, data.intens, data.variances, sclip, nclip, low, high
        )
        count, means, mean_variances, scatters = ring_statistics(
            *arguments, *ring, False, sclip if low is None else low, sclip if high is None else high, nclip
        )
        assert count == intens.shape[1] > 0
        for band in range(2):
            expected = _ring_statistic_and_variance(
                intens[band], kept_variances[band] if use_variance else None, "mean"
            )
            variance = mean_variances[band] if use_variance else scatters[band] ** 2 / count
            assert (means[band], variance) == expected
            assert scatters[band] == np.std(intens[band])
    # Two samples left: no clipping pass runs on fewer than three, however tight the limits.
    few_mask = np.ones(SHAPE, dtype=bool)
    few_mask[98:101, 112:125] = False  # 1.6.0: samples touching the mask are dropped
    few_stack, few_masks, few_var = prepare_inputs(images, few_mask, variances if use_variance else None)
    few_arguments = compiled_read_arguments(
        few_stack, few_masks, few_var, *prepare_sampling_stack(few_stack, interpolation)
    )
    assert ring_statistics(*few_arguments, 110.0, 100.0, 9.0, 0.2, 0.3, False, 0.5, 0.5, 3)[0] == 2
    empty = ring_statistics(*arguments, -500.0, -500.0, 30.0, 0.2, 0.3, False, 3.0, 3.0, 1)
    assert empty[0] == 0 and np.isnan(empty[1]).all()


@needs_numba
@pytest.mark.parametrize("settings", [{}, {"integrator": "median", "fit_per_band_intens_jointly": False}])
def test_gradients_use_the_compiled_ring_means_only_with_the_mean(bands, monkeypatch, settings):
    images, mask, variances = bands
    calls = []
    original = fitting_mb.ring_statistics

    def counting(*args):
        # Which gradient called, and its nclip: both clip as the fit does (1.6.0).
        calls.append((sys._getframe(1).f_code.co_name, args[-1]))
        return original(*args)

    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)  # it measures its gradients itself
    monkeypatch.setattr(fitting_mb, "ring_statistics", counting)
    isophotes = _fit(images, mask, variances, **settings)
    assert len(isophotes) > 20
    if settings:
        assert not calls
    else:
        callers = {caller for caller, _ in calls}
        assert callers == {"_compiled_ring_means", "compute_harmonic_gradient_mb"}  # both gradients
        assert {nclip for _, nclip in calls} == {1}


@needs_numba
@pytest.mark.parametrize("use_variance", [True, False])
def test_compiled_harmonics_agree_with_compute_deviations(bands, use_variance):
    from isoster.fitting import compute_deviations
    from isoster.multiband.numba_kernels_mb import harmonic_deviations

    images, mask, variances = bands
    image_stack, masks_resolved, var_stack = prepare_inputs(images, mask, variances if use_variance else None)
    sampling_stack, order = prepare_sampling_stack(image_stack, "cubic")
    orders = np.array([3, 4, 6])
    gradients = np.array([-2.5, 0.0])
    for ring in [(110.0, 100.0, 4.0, 0.1, 0.2), (112.3, 98.7, 35.0, 0.3, 0.6)]:
        data = extract_isophote_data_multi_prepared(
            image_stack, masks_resolved, var_stack, *ring, sampling_stack=sampling_stack, interpolation_order=order
        )
        values, usable = harmonic_deviations(
            data.angles,
            data.intens,
            data.variances if use_variance else data.intens,
            use_variance,
            orders,
            ring[2],
            gradients,
        )
        assert usable.all()
        assert not values[1].any()  # a zero gradient stores zeros
        for index, harmonic_order in enumerate(orders):
            expected = compute_deviations(
                data.angles,
                data.intens[0],
                ring[2],
                gradients[0],
                int(harmonic_order),
                variances=data.variances[0] if use_variance else None,
            )
            assert expected[2] > 0 and expected[3] > 0
            assert abs(values[0, index, 0] - expected[0]) < 1e-7 * expected[2]
            assert abs(values[0, index, 1] - expected[1]) < 1e-7 * expected[3]
            assert values[0, index, 2] == pytest.approx(expected[2], rel=1e-7)
            assert values[0, index, 3] == pytest.approx(expected[3], rel=1e-7)


@needs_numba
def test_compiled_harmonics_leave_a_short_arc_and_a_tiny_ring_to_the_separate_function():
    from isoster.multiband.numba_kernels_mb import harmonic_deviations

    random = np.random.default_rng(2)
    orders = np.array([3, 4])
    # Without a variance map, an arc of 3 degrees makes the three terms nearly degenerate.
    arc = np.linspace(0.0, np.radians(3.0), 40)
    intens = 10.0 + random.normal(0.0, 0.1, (2, 40))
    _, usable = harmonic_deviations(arc, intens, intens, False, orders, 10.0, np.array([-1.0, -1.0]))
    assert not usable.any()
    full = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    _, usable = harmonic_deviations(full, intens, intens, False, orders, 10.0, np.array([-1.0, -1.0]))
    assert usable.all()
    _, usable = harmonic_deviations(full[:3], intens[:, :3], intens[:, :3], False, orders, 10.0, np.array([-1.0, -1.0]))
    assert not usable.any()


def test_fit_harmonics_are_the_same_with_and_without_the_compiled_harmonics(bands, monkeypatch):
    """Whole fits, with and without variance maps: only the harmonics can differ, and only at rounding."""
    images, mask, variances = bands
    for maps in (variances, None):
        compiled = _fit(images, mask, maps)
        monkeypatch.setattr(fitting_mb, "harmonic_deviations", None)
        separate = _fit(images, mask, maps)
        monkeypatch.undo()
        n_harmonics = 0
        for a, b in zip(compiled, separate):
            for key in a:
                if key[0] in "ab" and key[1].isdigit():
                    if "_err_" in key:
                        assert a[key] == pytest.approx(b[key], rel=1e-7, abs=0.0), (a["sma"], key)
                    else:
                        name, _, band = key.rpartition("_")
                        assert abs(a[key] - b[key]) <= 1e-7 * b[f"{name}_err_{band}"], (a["sma"], key)
                        n_harmonics += b[key] != 0.0
                else:
                    assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)
        assert n_harmonics > 100


@needs_numba
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
@pytest.mark.parametrize("use_variance", [True, False])
def test_compiled_loose_read_returns_the_arrays_of_the_separate_calls(bands, monkeypatch, interpolation, use_variance):
    images, mask, variances = bands
    other = np.zeros(SHAPE, dtype=bool)
    other[95:125, 135:150] = True
    calls = []
    original = sampling_mb.read_ring_stack_loose

    def counting(*args):
        calls.append(1)
        return original(*args)

    for masks in (mask, [mask, other], [None, other], None):
        image_stack, masks_resolved, var_stack = prepare_inputs(images, masks, variances if use_variance else None)
        sampling_stack, order = prepare_sampling_stack(image_stack, interpolation)
        if use_variance:
            var_stack[0, 100:104, 140:146] = 0.0
            var_stack[1, 117:120, 139:144] = np.inf
        for ring in [(110.0, 100.0, 1.5, 0.1, 0.2), (112.3, 98.7, 35.0, 0.3, 0.6), (140.0, 60.0, 90.0, 0.55, 2.1)]:

            def read():
                return extract_isophote_data_multi_prepared(
                    image_stack,
                    masks_resolved,
                    var_stack,
                    *ring,
                    loose_validity=True,
                    sampling_stack=sampling_stack,
                    interpolation_order=order,
                )

            monkeypatch.setattr(sampling_mb, "read_ring_stack_loose", counting)
            calls.clear()
            compiled = read()
            assert len(calls) == 1
            monkeypatch.setattr(sampling_mb, "read_ring_stack_loose", None)
            separate = read()
            _assert_same_ring(compiled, separate)
            for name in ("intens_per_band", "phi_per_band", "variances_per_band"):
                a, b = getattr(compiled, name), getattr(separate, name)
                assert (a is None) == (b is None), name
                if a is not None:
                    assert all(np.array_equal(x, y) for x, y in zip(a, b)), name
        if masks is not None and not isinstance(masks, np.ndarray):
            assert len(set(compiled.n_valid_per_band)) > 1  # the bands keep different samples


def test_loose_fit_is_the_same_with_and_without_the_compiled_read(bands, monkeypatch):
    images, mask, variances = bands
    other = np.zeros(SHAPE, dtype=bool)
    other[95:125, 135:150] = True
    # The exact parts only: the compiled loose iteration (1.5.3) agrees to rounding.
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration_loose", None)
    compiled = _fit(images, [mask, other], variances, loose_validity=True)
    monkeypatch.setattr(sampling_mb, "read_ring_stack_loose", None)
    separate = _fit(images, [mask, other], variances, loose_validity=True)
    assert len(compiled) == len(separate) > 20
    for a, b in zip(compiled, separate):
        for key in a:
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)


@needs_numba
def test_a_harmonic_fit_flagged_by_the_compiled_call_is_redone_by_the_separate_function(bands, monkeypatch):
    images, mask, variances = bands
    original = fitting_mb.harmonic_deviations

    def flagging(*args):
        values, usable = original(*args)
        return np.full_like(values, 123.0), np.zeros_like(usable)

    monkeypatch.setattr(fitting_mb, "harmonic_deviations", flagging)
    flagged = _fit(images, mask, variances)
    monkeypatch.setattr(fitting_mb, "harmonic_deviations", None)
    separate = _fit(images, mask, variances)
    for a, b in zip(flagged, separate):
        for key in a:
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)


@needs_numba
@pytest.mark.parametrize("loose", [False, True])
def test_masks_the_compiled_routines_cannot_take_use_the_separate_calls(bands, loose):
    """Read-only, float32 and non-contiguous masks: one numba type per tuple, so these fall back and agree."""
    images, mask, variances = bands
    other = np.zeros(SHAPE, dtype=bool)
    other[95:125, 135:150] = True
    image_stack, masks_resolved, var_stack = prepare_inputs(images, [mask, other], variances)

    def read(masks):
        return extract_isophote_data_multi_prepared(
            image_stack, masks, var_stack, 112.3, 98.7, 35.0, 0.3, 0.6, loose_validity=loose
        )

    reference = read(masks_resolved)
    read_only = masks_resolved[0].copy()
    read_only.setflags(write=False)
    wide = np.zeros((SHAPE[0], 2 * SHAPE[1]))
    wide[:, ::2] = masks_resolved[1]
    for masks in (
        [read_only, masks_resolved[1]],
        [masks_resolved[0].astype(np.float32), masks_resolved[1]],
        [masks_resolved[0], wide[:, ::2]],
    ):
        _assert_same_ring(read(masks), reference)
    # The compiled loose iteration and ring means refuse them too (the fit then uses the separate calls).
    assert sampling_mb.compiled_loose_read_arguments(image_stack, [read_only, None], var_stack, None, 1) is None
    # A read-only mask next to a band without one (the placeholder must not clash with it).
    alone = read([read_only, None])
    _assert_same_ring(alone, read([masks_resolved[0], None]))
    isophotes = _fit(images, [read_only, masks_resolved[1] > 0.5], variances, loose_validity=loose)
    assert len(isophotes) > 20


@needs_numba
def test_ring_means_of_the_gradient_are_bit_for_bit_those_of_the_separate_calls_without_variance_maps(bands):
    """Without a variance map the variance of a ring mean is ``std**2 / n``, squared as NumPy squares a scalar.

    That square differs from ``std * std`` in the last bit on a fraction of the
    rings, so the comparison runs over many rings and checks that some of them are
    of that kind.
    """
    from isoster._shared import _ring_statistic_and_variance
    from isoster.multiband.sampling_mb import compiled_read_arguments

    images, mask, _ = bands
    image_stack, masks_resolved, var_stack = prepare_inputs(images, mask, None)
    sampling_stack, order = prepare_sampling_stack(image_stack, "cubic")
    arguments = compiled_read_arguments(image_stack, masks_resolved, var_stack, sampling_stack, order)
    random = np.random.default_rng(4)
    n_last_bit = 0
    for _ in range(6000):
        ring = (
            110.0 + random.uniform(-3, 3),
            100.0 + random.uniform(-3, 3),
            random.uniform(3.0, 70.0),
            random.uniform(0.0, 0.5),
            random.uniform(0.0, np.pi),
        )
        data = extract_isophote_data_multi_prepared(
            image_stack, masks_resolved, var_stack, *ring, sampling_stack=sampling_stack, interpolation_order=order
        )
        compiled = fitting_mb._compiled_ring_means(arguments, *ring, False, False)
        for band in range(2):
            mean, variance = _ring_statistic_and_variance(data.intens[band], None, "mean")
            assert compiled[band] == (mean, variance, data.valid_count)
            scatter = np.std(data.intens[band])
            n_last_bit += float(scatter**2 / data.valid_count) != float(scatter * scatter / data.valid_count)
    assert n_last_bit >= 1


# ---------------------------------------------------------------------------
# 1.5.3: compiled samples, ring means and iteration under loose validity
# ---------------------------------------------------------------------------

LOOSE_RINGS = [
    (110.0, 100.0, 1.5, 0.1, 0.2),
    (112.3, 98.7, 35.0, 0.3, 0.6),
    (140.0, 60.0, 90.0, 0.55, 2.1),  # partly off the image
    (142.0, 110.0, 5.0, 0.2, 0.3),  # inside the second mask: no sample in band r when it applies
]
LOOSE_CLIPS = [(3.0, 0, None, None), (3.0, 1, None, None), (9.0, 3, 1.5, 2.5)]


def _second_mask():
    other = np.zeros(SHAPE, dtype=bool)
    other[95:125, 135:150] = True
    return other


def _wedge_mask(min_radius):
    """Everything beyond ``min_radius`` except a wedge of +-0.6 rad: under 20 % of each ring is left."""
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
    dx, dy = x - GEOMETRY["x0"], y - GEOMETRY["y0"]
    return (np.hypot(dx, dy) > min_radius) & (np.abs(np.arctan2(dy, dx)) > 0.6)


def _loose_inputs(images, masks, variances, interpolation):
    from isoster.multiband.sampling_mb import compiled_loose_read_arguments

    image_stack, masks_resolved, var_stack = prepare_inputs(images, masks, variances)
    sampling_stack, order = prepare_sampling_stack(image_stack, interpolation)
    arguments = compiled_loose_read_arguments(image_stack, masks_resolved, var_stack, sampling_stack, order)
    return (image_stack, masks_resolved, var_stack, sampling_stack, order), arguments


def _separate_loose_samples(stacks, ring, use_eccentric_anomaly, clip):
    image_stack, masks_resolved, var_stack, sampling_stack, order = stacks
    data = extract_isophote_data_multi_prepared(
        image_stack,
        masks_resolved,
        var_stack,
        *ring,
        use_eccentric_anomaly=use_eccentric_anomaly,
        loose_validity=True,
        sampling_stack=sampling_stack,
        interpolation_order=order,
    )
    return data, fitting_mb._per_band_sigma_clip_loose(
        data.phi_per_band, data.intens_per_band, data.variances_per_band, *clip
    )


@needs_numba
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
@pytest.mark.parametrize("use_variance", [True, False])
@pytest.mark.parametrize("use_eccentric_anomaly", [False, True])
def test_loose_ring_samples_are_those_of_the_separate_calls(bands, interpolation, use_variance, use_eccentric_anomaly):
    from isoster.multiband.numba_kernels_mb import loose_ring_samples

    images, mask, variances = bands
    random = np.random.default_rng(21)
    heavy = [image + random.standard_t(2, SHAPE) for image in images]  # outliers for the clipping to remove
    n_clipped_total = n_different_counts = n_empty_bands = 0
    for masks in (mask, [mask, _second_mask()], [None, _second_mask()], None):
        stacks, arguments = _loose_inputs(heavy, masks, variances if use_variance else None, interpolation)
        for sclip, nclip, low, high in LOOSE_CLIPS:
            for ring in LOOSE_RINGS:
                data, (phi_pb, intens_pb, vars_pb, n_clipped) = _separate_loose_samples(
                    stacks, ring, use_eccentric_anomaly, (sclip, nclip, low, high)
                )
                angles, intens, kept_variances, n_valid, n_kept, n_samples = loose_ring_samples(
                    *arguments,
                    *ring,
                    use_eccentric_anomaly,
                    sclip if low is None else low,
                    sclip if high is None else high,
                    nclip,
                )
                assert n_samples == data.n_samples
                assert np.array_equal(n_valid, data.n_valid_per_band)
                assert kept_variances.shape[1] == (n_samples if use_variance else 0)
                for band in range(2):
                    count = n_kept[band]
                    assert np.array_equal(angles[band, :count], phi_pb[band]), (ring, band)
                    assert np.array_equal(intens[band, :count], intens_pb[band]), (ring, band)
                    if use_variance:
                        assert np.array_equal(kept_variances[band, :count], vars_pb[band]), (ring, band)
                n_clipped_total += n_clipped
                n_different_counts += n_kept[0] != n_kept[1]
                n_empty_bands += int(np.sum(n_kept == 0))
    # The clipping decided something, the bands kept different samples, and some band had none.
    assert n_clipped_total > 0 and n_different_counts > 0 and n_empty_bands > 0


@needs_numba
def test_loose_ring_samples_match_on_a_band_that_is_constant_to_rounding(bands):
    from isoster.multiband.numba_kernels_mb import loose_ring_samples

    images, mask, variances = bands
    random = np.random.default_rng(8)
    n_different = set()
    for trial in range(40):
        flat = [np.full(SHAPE, 37.25) * (1.0 + 1e-16 * random.integers(-3, 4, SHAPE)), images[1]]
        stacks, arguments = _loose_inputs(flat, mask, variances, "bilinear")
        ring = (110.0 + trial * 0.37, 100.0, 20.0 + trial, 0.2, 0.3)
        data, (phi_pb, intens_pb, _, _) = _separate_loose_samples(stacks, ring, False, (3.0, 3, None, None))
        angles, intens, _, n_valid, n_kept, _ = loose_ring_samples(*arguments, *ring, False, 3.0, 3.0, 3)
        assert np.array_equal(intens[0, : n_kept[0]], intens_pb[0]), trial
        assert np.array_equal(angles[0, : n_kept[0]], phi_pb[0]), trial
        n_different.add(int(n_valid[0] - n_kept[0]))
    assert len(n_different) > 1  # the clipping did drop samples of the flat band on some rings


@needs_numba
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
@pytest.mark.parametrize("use_variance", [True, False])
@pytest.mark.parametrize("clip", LOOSE_CLIPS)
def test_loose_ring_statistics_are_those_of_the_separate_calls(bands, interpolation, use_variance, clip):
    from isoster._shared import _ring_statistic_and_variance
    from isoster.multiband.numba_kernels_mb import ring_statistics_loose

    images, mask, variances = bands
    stacks, arguments = _loose_inputs(
        images, [mask, _second_mask()], variances if use_variance else None, interpolation
    )
    sclip, nclip, low, high = clip
    for ring in LOOSE_RINGS:
        _, (_, intens_pb, vars_pb, _) = _separate_loose_samples(stacks, ring, False, clip)
        counts, means, mean_variances, scatters = ring_statistics_loose(
            *arguments, *ring, False, sclip if low is None else low, sclip if high is None else high, nclip
        )
        for band in range(2):
            assert counts[band] == intens_pb[band].size
            if counts[band] == 0:
                assert np.isnan(means[band]) and np.isnan(scatters[band])
                continue
            expected = _ring_statistic_and_variance(intens_pb[band], vars_pb[band] if use_variance else None, "mean")
            variance = mean_variances[band] if use_variance else scatters[band] ** 2 / counts[band]
            assert (means[band], variance) == expected, (ring, band)
            assert scatters[band] == np.std(intens_pb[band])
    empty = ring_statistics_loose(*arguments, -500.0, -500.0, 30.0, 0.2, 0.3, False, 3.0, 3.0, 1)
    assert not empty[0].any() and np.isnan(empty[1]).all()


@needs_numba
def test_loose_ring_means_of_the_gradient_are_bit_for_bit_those_of_the_separate_calls(bands):
    """Unclipped ring means per band, without variance maps (the last-bit square), over many rings."""
    from isoster._shared import _ring_statistic_and_variance

    images, mask, _ = bands
    stacks, arguments = _loose_inputs(images, [mask, _second_mask()], None, "cubic")
    random = np.random.default_rng(5)
    n_last_bit = n_empty_bands = 0
    for _ in range(3000):
        ring = (
            110.0 + random.uniform(-3, 3),
            100.0 + random.uniform(-3, 3),
            random.uniform(3.0, 70.0),
            random.uniform(0.0, 0.5),
            random.uniform(0.0, np.pi),
        )
        data, _ = _separate_loose_samples(stacks, ring, False, (3.0, 0, None, None))
        compiled = fitting_mb._compiled_ring_means(arguments, *ring, False, False, loose=True)
        for band in range(2):
            intens = data.intens_per_band[band]
            mean, variance = _ring_statistic_and_variance(intens, None, "mean")
            assert np.array_equal(compiled[band], (mean, variance, intens.size), equal_nan=True)
            n_empty_bands += intens.size == 0
            if intens.size:
                scatter = np.std(intens)
                n_last_bit += float(scatter**2 / intens.size) != float(scatter * scatter / intens.size)
    assert n_last_bit >= 1
    empty = fitting_mb._compiled_ring_means(arguments, -500.0, -500.0, 30.0, 0.2, 0.3, False, False, loose=True)
    assert empty is None


def _loose_scenario(bands, scenario):
    """Images, masks, variances and settings of one loose-validity fit."""
    images, mask, variances = bands
    settings = {"loose_validity": True}
    masks = [mask, _second_mask()]
    if scenario == "no variance map":
        variances = None
    elif scenario == "one mask":
        masks = mask
    elif scenario == "per_band_count":
        settings["loose_validity_band_normalization"] = "per_band_count"
    elif scenario == "a band dropped on the outer rings":
        images = [*images, _sersic(0.7, 3)]
        variances = [*variances, np.full(SHAPE, 0.25)]
        masks = [mask, _second_mask(), _wedge_mask(40.0)]
        settings.update(bands=["g", "r", "i"])
    elif scenario == "rings left by all but one band":
        masks = [mask, _wedge_mask(40.0)]
    elif scenario != "default":
        settings.update(scenario)
    return images, masks, variances, settings


LOOSE_SCENARIOS = [
    "default",
    "no variance map",
    "one mask",
    "per_band_count",
    "a band dropped on the outer rings",
    "rings left by all but one band",
    {"use_eccentric_anomaly": True},
    {"sampling_interpolation": "bilinear"},
    {"nclip": 3, "sclip_low": 2.5, "sclip_high": 2.0},
    {"band_weights": {"g": 0.4, "r": 1.7}},
    {"geometry_parameterized_solve": False},
    {"use_lazy_gradient": False},
    {"use_outer_center_regularization": True},
    {"harmonic_combination": "ref"},
    {"multiband_higher_harmonics": "simultaneous_in_loop"},
    {"fit_per_band_intens_jointly": False},
]


def _scenario_id(scenario):
    return scenario if isinstance(scenario, str) else ",".join(scenario)


@needs_numba
@pytest.mark.parametrize("scenario", LOOSE_SCENARIOS, ids=_scenario_id)
def test_loose_fit_is_the_same_with_and_without_the_compiled_samples_and_ring_means(bands, monkeypatch, scenario):
    images, masks, variances, settings = _loose_scenario(bands, scenario)
    # The exact parts only: the compiled loose iteration agrees to rounding (tested below).
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration_loose", None)
    calls = []
    original = fitting_mb.loose_ring_samples

    def counting(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(fitting_mb, "loose_ring_samples", counting)
    compiled = _fit(images, masks, variances, **settings)
    assert calls
    monkeypatch.setattr(fitting_mb, "loose_ring_samples", None)
    monkeypatch.setattr(fitting_mb, "ring_statistics_loose", None)
    separate = _fit(images, masks, variances, **settings)
    assert len(compiled) == len(separate) > 10
    for a, b in zip(compiled, separate):
        assert a.keys() == b.keys()
        for key in a:
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)
    if scenario == "a band dropped on the outer rings":
        dropped = [iso for iso in compiled if np.isnan(iso["intens_i"]) and iso["stop_code"] == 0]
        assert len(dropped) >= 3  # the band was dropped and the other two still fitted the ring
    if scenario == "rings left by all but one band":
        assert any(iso["stop_code"] == 3 for iso in compiled)


def _three_band_inputs(bands, use_variance, interpolation="cubic"):
    """Three bands; the third is masked beyond 40 px except for a wedge, so it is dropped on the outer rings."""
    images, mask, variances = bands
    images = [*images, _sersic(0.7, 3)]
    variances = [*variances, np.full(SHAPE, 0.25)] if use_variance else None
    return _loose_inputs(images, [mask, _second_mask(), _wedge_mask(40.0)], variances, interpolation)


def _separate_loose_iteration(stacks, ring, weights, scale, normalize, clip=(3.0, 1, None, None), limits=(6, 0.2)):
    """What the separate loose-validity code computes on one ring: kept bands, coefficients, covariance, scatters."""
    data, (phi_pb, intens_pb, vars_pb, _) = _separate_loose_samples(stacks, ring, False, clip)
    n_attempted = max(int(data.n_samples), 1)
    kept = np.array([(p.size >= limits[0]) and (p.size / n_attempted >= limits[1]) for p in phi_pb])
    places = np.flatnonzero(kept)
    n_bands = len(phi_pb)
    if places.size < 2 or sum(p.size for p in phi_pb) < 6 + n_bands:
        return kept, None
    coeffs_sub, cov_sub, _ = fitting_mb.fit_first_and_second_harmonics_joint_loose(
        [phi_pb[b] for b in places],
        [intens_pb[b] for b in places],
        weights[places],
        [vars_pb[b] for b in places] if vars_pb is not None else None,
        normalize=normalize,
        per_band_gradients=None if scale is None else scale[places],
    )
    index = np.concatenate([places, n_bands + np.arange(4)])
    coeffs = np.full(n_bands + 4, np.nan)
    coeffs[index] = coeffs_sub
    covariance = np.zeros((n_bands + 4, n_bands + 4))
    covariance[np.ix_(index, index)] = cov_sub
    factors = np.ones(n_bands) if scale is None else np.where(np.isfinite(scale), scale, 0.0)
    residuals, weights_all = [], []
    for b in places:
        p = phi_pb[b]
        shared = coeffs[n_bands] * np.sin(p) + coeffs[n_bands + 1] * np.cos(p)
        shared += coeffs[n_bands + 2] * np.sin(2 * p) + coeffs[n_bands + 3] * np.cos(2 * p)
        residuals.append(intens_pb[b] - (coeffs[b] + factors[b] * shared))
        w_b = weights[b] / p.size if normalize else weights[b]
        weights_all.append(w_b / vars_pb[b] if vars_pb is not None else np.full(p.size, w_b))
    residuals, weights_all = np.concatenate(residuals), np.concatenate(weights_all)
    rms = np.std(residuals)
    weighted_rms = np.sqrt(np.sum(weights_all * residuals**2) / np.sum(weights_all))
    return kept, (coeffs, covariance, rms, weighted_rms)


@needs_numba
@pytest.mark.parametrize("use_variance", [True, False])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("geometry_steps", [False, True])
def test_compiled_loose_iteration_agrees_with_the_separate_functions(bands, use_variance, normalize, geometry_steps):
    from isoster.multiband.numba_kernels_mb import joint_ring_iteration_loose

    stacks, arguments = _three_band_inputs(bands, use_variance)
    weights = np.array([0.6, 1.0, 1.9])
    scale = np.array([-3.0, np.nan, -0.8]) if geometry_steps else None  # a band without a finite gradient
    kernel_scale = np.ones(3) if scale is None else np.where(np.isfinite(scale), scale, 0.0)
    rings = [*LOOSE_RINGS, (110.0, 100.0, 60.0, 0.3, 0.6)]  # the last one drops the third band
    n_dropped = n_solved = 0
    for ring in rings:
        kept, expected = _separate_loose_iteration(stacks, ring, weights, scale, normalize)
        out = joint_ring_iteration_loose(
            *arguments, *ring, False, 3.0, 3.0, 1, 6, 0.2, weights, kernel_scale, normalize
        )
        kept_bands, coeffs, covariance, rms, weighted_rms = out[6:]
        assert np.array_equal(kept_bands, kept), ring
        n_dropped += int(np.sum(~kept))
        if expected is None:
            assert np.isnan(coeffs).all() and not covariance.any() and np.isnan(rms) and np.isnan(weighted_rms)
            continue
        n_solved += 1
        reference, reference_covariance, reference_rms, reference_weighted_rms = expected
        assert np.array_equal(np.isnan(coeffs), np.isnan(reference))
        errors = np.sqrt(np.diag(reference_covariance))
        solved = ~np.isnan(reference)
        assert np.all(np.abs(coeffs[solved] - reference[solved]) <= 1e-9 * errors[solved]), ring
        scale_matrix = np.outer(errors, errors)
        assert np.all(np.abs(covariance - reference_covariance) <= 1e-9 * scale_matrix), ring
        assert rms == pytest.approx(reference_rms, rel=1e-9)
        assert weighted_rms == pytest.approx(reference_weighted_rms, rel=1e-9)
    assert n_solved >= 4 and n_dropped >= 2  # bands were dropped on some rings that were still solved


def _count_compiled_loose_iterations(monkeypatch):
    calls = []
    original = fitting_mb.joint_ring_iteration_loose

    def counting(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(fitting_mb, "joint_ring_iteration_loose", counting)
    return calls


IN_SCOPE_LOOSE_SCENARIOS = [
    s
    for s in LOOSE_SCENARIOS
    if not isinstance(s, dict)
    or not s.keys() & {"harmonic_combination", "multiband_higher_harmonics", "fit_per_band_intens_jointly"}
]


@needs_numba
@pytest.mark.parametrize("scenario", IN_SCOPE_LOOSE_SCENARIOS, ids=_scenario_id)
def test_loose_fit_with_the_compiled_iteration_agrees_with_the_separate_functions(bands, monkeypatch, scenario):
    images, masks, variances, settings = _loose_scenario(bands, scenario)
    calls = _count_compiled_loose_iterations(monkeypatch)
    compiled = _fit(images, masks, variances, **settings)
    assert len(calls) == sum(int(iso["niter"]) for iso in compiled if iso["sma"] > 0)  # every iteration
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration_loose", None)
    monkeypatch.setattr(fitting_mb, "loose_ring_samples", None)
    monkeypatch.setattr(fitting_mb, "ring_statistics_loose", None)
    separate = _fit(images, masks, variances, **settings)
    assert len(compiled) == len(separate) > 10
    _assert_same_fit(compiled, separate)


@needs_numba
@pytest.mark.parametrize(
    "overrides",
    [
        {"harmonic_combination": "ref"},
        {"multiband_higher_harmonics": "simultaneous_in_loop"},
        {"fit_per_band_intens_jointly": False},
    ],
    ids=lambda overrides: ",".join(overrides),
)
def test_other_loose_settings_keep_the_separate_solve(bands, monkeypatch, overrides):
    images, mask, variances = bands
    calls = _count_compiled_loose_iterations(monkeypatch)
    isophotes = _fit(images, [mask, _second_mask()], variances, loose_validity=True, **overrides)
    assert len(isophotes) > 20 and not calls


@needs_numba
def test_singular_compiled_loose_fit_falls_back_to_the_separate_functions(bands, monkeypatch):
    images, mask, variances = bands
    masks = [mask, _second_mask()]

    def singular(*args):
        raise np.linalg.LinAlgError("Matrix is singular to machine precision.")

    monkeypatch.setattr(fitting_mb, "joint_ring_iteration_loose", singular)
    fallback = _fit(images, masks, variances, loose_validity=True)
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration_loose", None)
    separate = _fit(images, masks, variances, loose_validity=True)
    assert len(fallback) == len(separate) > 20
    for a, b in zip(fallback, separate):
        for key in a:
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)


@needs_numba
@pytest.mark.parametrize("damage", ["band without a gradient", "pooled gradient not finite"])
def test_compiled_loose_iteration_follows_the_separate_functions_on_a_failed_gradient(bands, monkeypatch, damage):
    """As for shared validity: a band without a finite gradient, and a solve that is not converted back."""
    images, mask, variances = bands
    original = fitting_mb.compute_joint_gradient
    calls_per_ring = {}

    def failing(image_stack, masks_resolved, var_stack, geometry, *args, **kwargs):
        gradient, error, per_band, per_band_errors = original(
            image_stack, masks_resolved, var_stack, geometry, *args, **kwargs
        )
        if "pooling_weights" not in kwargs:
            # The seed of iteration 0 (1.6.0), measured before any solve: left intact,
            # so the calls counted below are those of the iterations, as before.
            return gradient, error, per_band, per_band_errors
        call = calls_per_ring[geometry["sma"]] = calls_per_ring.get(geometry["sma"], 0) + 1
        if damage == "band without a gradient" and call == 1 and per_band:
            per_band = [float("nan"), *per_band[1:]]
        if damage == "pooled gradient not finite" and call == 2:
            gradient, error = float("nan"), None
        return gradient, error, per_band, per_band_errors

    monkeypatch.setattr(fitting_mb, "compute_joint_gradient", failing)
    settings = dict(use_lazy_gradient=False, maxit=2, minit=1, loose_validity=True)
    masks = [mask, _second_mask()]
    calls = _count_compiled_loose_iterations(monkeypatch)
    compiled = _fit(images, masks, variances, **settings)
    assert calls
    calls_per_ring.clear()
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration_loose", None)
    separate = _fit(images, masks, variances, **settings)
    assert len(compiled) == len(separate) > 20
    _assert_same_fit(compiled, separate)


def _assert_only_harmonics_differ(compiled, separate):
    """Harmonic columns within 1e-7 of their error (errors 1e-7 relative); every other column identical."""
    n_harmonics = 0
    for a, b in zip(compiled, separate):
        assert a.keys() == b.keys()
        for key in a:
            if key[0] in "ab" and key[1].isdigit():
                if np.isnan(b[key]):
                    assert np.isnan(a[key]), (a["sma"], key)
                elif "_err_" in key:
                    assert a[key] == pytest.approx(b[key], rel=1e-7, abs=0.0), (a["sma"], key)
                else:
                    name, _, band = key.rpartition("_")
                    assert abs(a[key] - b[key]) <= 1e-7 * b[f"{name}_err_{band}"], (a["sma"], key)
                    n_harmonics += b[key] != 0.0
            else:
                assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)
    return n_harmonics


@needs_numba
@pytest.mark.parametrize("use_variance", [True, False])
@pytest.mark.parametrize("arcs", [False, True], ids=["masks", "partial arcs and spread variances"])
def test_loose_fit_harmonics_are_the_same_with_and_without_the_compiled_harmonics(
    bands, monkeypatch, use_variance, arcs
):
    """Per-band sample sets: one compiled harmonic call per band; only the harmonics may move, at rounding."""
    images, mask, variances = bands
    images = [*images, _sersic(0.7, 3)]
    masks = [mask, _second_mask(), _wedge_mask(40.0)]  # band i is dropped beyond 40 px
    variances = [*variances, np.full(SHAPE, 0.25)]
    if arcs:
        # Band r keeps only +-1 rad (a third of each ring) beyond 25 px, and its variance
        # changes by four decades around the ring.
        y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
        angle = np.arctan2(y - GEOMETRY["y0"], x - GEOMETRY["x0"])
        masks[1] = (np.hypot(x - GEOMETRY["x0"], y - GEOMETRY["y0"]) > 25.0) & (np.abs(angle) > 1.0)
        variances[1] = 0.25 * 10.0 ** (2.0 * np.cos(angle))
    calls = []
    original = fitting_mb.harmonic_deviations

    def counting(*args):
        calls.append(args[1].shape[0])  # bands per call
        return original(*args)

    monkeypatch.setattr(fitting_mb, "harmonic_deviations", counting)
    settings = dict(bands=["g", "r", "i"], loose_validity=True)
    compiled = _fit(images, masks, variances if use_variance else None, **settings)
    assert calls and set(calls) == {1}  # one band per call
    monkeypatch.setattr(fitting_mb, "harmonic_deviations", None)
    separate = _fit(images, masks, variances if use_variance else None, **settings)
    assert len(compiled) == len(separate) > 20
    assert _assert_only_harmonics_differ(compiled, separate) > 100
    assert any(np.isnan(iso["a4_i"]) and iso["stop_code"] == 0 for iso in compiled)  # a dropped band stays NaN


@needs_numba
def test_per_band_harmonics_hand_short_arcs_tiny_rings_and_dropped_bands_to_the_separate_function(monkeypatch):
    random = np.random.default_rng(6)
    full = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    arc = np.linspace(0.0, np.radians(3.0), 40)  # nearly degenerate without a variance map: flagged
    angles = [full, arc, full[:3], full, np.empty(0)]
    intens = [10.0 + np.cos(4 * a) + random.normal(0.0, 0.1, a.size) for a in angles]
    gradients = [-1.5, -2.0, -1.0, -0.7, -1.0]
    bands = ["a", "b", "c", "d", "e"]

    def harmonics(compiled_call):
        monkeypatch.setattr(fitting_mb, "harmonic_deviations", compiled_call)
        geom = {}
        fitting_mb._attach_per_band_harmonics(
            geom, bands, angles, intens, None, 10.0, gradients, harmonic_orders=(3, 4), dropped_band_indices={3}
        )
        return geom

    calls = []
    original = fitting_mb.harmonic_deviations

    def counting(*args):
        calls.append(args[0].size)
        return original(*args)

    compiled = harmonics(counting)
    separate = harmonics(None)
    assert sorted(calls) == [3, 40, 120]  # bands a, b, c; the dropped and the empty band are not fitted
    assert compiled.keys() == separate.keys()
    assert not any(key.endswith("_d") for key in compiled)  # the dropped band keeps the caller's marker
    for key in compiled:
        if key.endswith(("_b", "_c", "_e")):
            # Flagged by the compiled call (short arc, 3 samples) or empty: the separate function's values.
            assert compiled[key] == separate[key], key
        elif "_err_" in key:
            assert compiled[key] == pytest.approx(separate[key], rel=1e-7, abs=0.0), key
        else:
            name, _, band = key.rpartition("_")
            assert abs(compiled[key] - separate[key]) <= 1e-7 * separate[f"{name}_err_{band}"], key


# ---------------------------------------------------------------------------
# The compiled error step (numba_kernels_mb.joint_error_covariance)
# ---------------------------------------------------------------------------


def _error_step_inputs(bands, layout, use_variance, weights, coupled, orders, scale):
    """A real ring, its joint solve, and the arguments of the error step for that solve.

    ``rectangular``: two bands on shared angles (shared validity). ``jagged``: three
    bands with their own samples (loose validity); band 1 has none and band 2 keeps
    the first 60 % of the ring (a partial arc), so the solve holds bands 0 and 2,
    whose ``(A^T W A)^-1`` is written at their places of the full layout.
    """
    images, mask, variances = bands
    image_stack, masks_resolved, var_stack = prepare_inputs(images, mask, variances)
    data = extract_isophote_data_multi_prepared(image_stack, masks_resolved, var_stack, 112.3, 98.7, 35.0, 0.3, 0.6)
    angles, intens, ring_variances = data.angles, data.intens, data.variances
    weights = np.array(weights)
    gradients = None if scale is None else np.array(scale)
    if layout == "rectangular":
        solve_variances = ring_variances if use_variance else None
        if orders:
            _, bread, _ = fitting_mb.fit_simultaneous_joint(
                angles,
                intens,
                weights,
                orders,
                solve_variances,
                fit_per_band_intens_jointly=coupled,
                per_band_gradients=gradients,
            )
        else:
            _, bread, _ = fitting_mb.fit_first_and_second_harmonics_joint(
                angles,
                intens,
                weights,
                solve_variances,
                fit_per_band_intens_jointly=coupled,
                per_band_gradients=gradients,
            )
        return bread, (angles, intens, solve_variances), weights, dict(n_bands=2, band_scale=gradients)

    # Jagged: bands 0 and 2 of three; band 2 is band r of the ring, on a partial arc.
    arc = int(0.6 * angles.size)
    solve = [(angles, intens[0], ring_variances[0]), (angles[:arc], 1.3 * intens[1][:arc], ring_variances[1][:arc])]
    weights = np.array([weights[0], 0.8, weights[1]])
    solve_weights = weights[[0, 2]]
    solve_gradients = None if gradients is None else gradients
    phi_list, intens_list = [s[0] for s in solve], [s[1] for s in solve]
    vars_list = [s[2] for s in solve] if use_variance else None
    kwargs = dict(fit_per_band_intens_jointly=coupled, per_band_gradients=solve_gradients)
    if orders:
        _, bread_solve, _ = fitting_mb.fit_simultaneous_joint_loose(
            phi_list, intens_list, solve_weights, orders, vars_list, **kwargs
        )
    else:
        _, bread_solve, _ = fitting_mb.fit_first_and_second_harmonics_joint_loose(
            phi_list, intens_list, solve_weights, vars_list, **kwargs
        )
    n_shared = 4 + 2 * len(orders or [])
    bread = np.zeros((3 + n_shared, 3 + n_shared))
    places = np.array([0, 2, *range(3, 3 + n_shared)])
    bread[np.ix_(places, places)] = bread_solve
    empty = np.empty(0)
    samples = (
        [phi_list[0], empty, phi_list[1]],
        [intens_list[0], empty, intens_list[1]],
        None if vars_list is None else [vars_list[0], empty, vars_list[1]],
    )
    band_scale = None if gradients is None else np.array([gradients[0], 1.0, gradients[1]])
    return bread, samples, weights, dict(n_bands=3, band_indices=[0, 1, 2], band_scale=band_scale)


@pytest.mark.parametrize("layout", ["rectangular", "jagged"])
@pytest.mark.parametrize("use_variance", [True, False])
@pytest.mark.parametrize("weights", [(1.0, 1.0), (0.3, 2.0)], ids=["equal weights", "unequal weights"])
@pytest.mark.parametrize("coupled", [True, False], ids=["intercepts in the solve", "intercepts apart"])
@pytest.mark.parametrize("orders", [None, [3, 4]], ids=["orders 1-2", "orders 1-4"])
def test_compiled_error_step_agrees_with_the_numpy_form(
    bands, monkeypatch, layout, use_variance, weights, coupled, orders
):
    """Every setting of the error step, on a real ring and its solve: equal to rounding.

    Runs the compiled function with numba and its Python source without it, so the
    arithmetic is checked either way. The variance-map shortcut (equal weights, no
    count normalization) is the same multiplication in both and must be bit for bit.
    """
    from isoster.multiband import numba_kernels_mb

    monkeypatch.setattr(fitting_mb, "joint_error_covariance", numba_kernels_mb._joint_error_covariance_numba)
    n_settings = 0
    for scale in (None, (-3.0, -5.5)):
        bread, samples, band_weights, keywords = _error_step_inputs(
            bands, layout, use_variance, weights, coupled, orders, scale
        )
        for normalize in [False, True] if layout == "jagged" else [False]:
            # One floor for every band, or one per band (1.7.0, per-band sigma_bg).
            for floor in (None, 0.04, 1e4, np.geomspace(0.04, 1e4, keywords["n_bands"])):
                for recount in (False, True):
                    settings = dict(
                        keywords,
                        coupled=coupled,
                        harmonic_orders=orders,
                        normalize=normalize,
                        floor=floor,
                        intercept_rms_convention=recount,
                    )
                    compiled = fitting_mb._joint_coefficient_covariance(bread, *samples, band_weights, **settings)
                    numpy_form = fitting_mb._joint_coefficient_covariance_numpy(
                        bread, *samples, band_weights, **settings
                    )
                    assert compiled.shape == numpy_form.shape == bread.shape
                    if use_variance and not normalize and weights[0] == weights[1]:
                        assert np.array_equal(compiled, numpy_form)  # the shortcut: w (A^T W A)^-1
                    else:
                        diagonal = np.sqrt(np.abs(np.diagonal(numpy_form)))
                        assert np.all(np.abs(compiled - numpy_form) <= 1e-10 * np.outer(diagonal, diagonal)), settings
                        assert np.all(compiled[numpy_form == 0.0] == 0.0)  # entries outside the solve
                    assert np.diagonal(numpy_form)[-1] > 0.0
                    n_settings += 1
    assert n_settings == (32 if layout == "jagged" else 16)


def test_compiled_error_step_with_too_few_samples_for_an_own_fit():
    """Fewer samples than own-fit terms: no noise estimate, so the floor (or zero), as in the NumPy form."""
    from isoster.multiband import numba_kernels_mb

    angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    intens = np.vstack([np.linspace(100.0, 101.0, 5), np.linspace(70.0, 71.0, 5)])
    for floor in (None, 16.0):
        settings = dict(n_bands=2, harmonic_orders=[3, 4], floor=floor, intercept_rms_convention=True)
        numpy_form = fitting_mb._joint_coefficient_covariance_numpy(
            np.eye(10), angles, intens, None, np.ones(2), **settings
        )
        compiled = numba_kernels_mb._joint_error_covariance_numba(
            np.eye(10),
            angles.reshape(1, 5),
            intens,
            np.empty((0, 0)),
            np.full(2, 5, dtype=np.int64),
            np.arange(2, dtype=np.int64),
            np.ones(2),
            np.ones(2),
            np.array([3, 4], dtype=np.int64),
            False,
            True,
            False,
            np.full(2, np.nan if floor is None else floor),
            True,
        )
        diagonal = np.sqrt(np.abs(np.diagonal(numpy_form)))
        assert np.all(np.abs(compiled - numpy_form) <= 1e-12 * np.outer(diagonal, diagonal))
        assert compiled.any() == (floor is not None)


def test_variance_map_default_returns_the_shortcut_without_the_compiled_call(monkeypatch):
    """Variance maps, equal weights, every band in the solve: ``w (A^T W A)^-1`` at once, bit for bit."""
    random = np.random.default_rng(8)
    angles = np.linspace(0.0, 2.0 * np.pi, 90, endpoint=False)
    intens = 50.0 + random.normal(0.0, 1.0, (2, 90))
    variances = random.uniform(0.5, 2.0, (2, 90))
    bread = np.eye(6) + 0.1

    def not_expected(*args):
        raise AssertionError("the shortcut needs no compiled call")

    monkeypatch.setattr(fitting_mb, "joint_error_covariance", not_expected)
    rectangular = (angles, intens, variances)
    jagged = ([angles, angles[:70]], [intens[0], intens[1][:70]], [variances[0], variances[1][:70]])
    for samples, band_indices in ((rectangular, None), (jagged, None), (jagged, np.arange(2))):
        settings = dict(n_bands=2, band_indices=band_indices, intercept_rms_convention=True)
        covariance = fitting_mb._joint_coefficient_covariance(bread, *samples, np.full(2, 0.7), **settings)
        numpy_form = fitting_mb._joint_coefficient_covariance_numpy(bread, *samples, np.full(2, 0.7), **settings)
        assert np.array_equal(covariance, numpy_form)
        assert np.array_equal(covariance, bread * 0.7)


def test_singular_own_fit_falls_back_to_the_numpy_form(monkeypatch):
    random = np.random.default_rng(4)
    angles = np.linspace(0.0, 2.0 * np.pi, 80, endpoint=False)
    intens = 50.0 + random.normal(0.0, 1.0, (2, 80))
    bread = np.eye(6) + 0.1

    def singular(*args):
        raise np.linalg.LinAlgError("Matrix is singular to machine precision.")

    monkeypatch.setattr(fitting_mb, "joint_error_covariance", singular)
    fallback = fitting_mb._joint_coefficient_covariance(bread, angles, intens, None, np.ones(2), n_bands=2)
    numpy_form = fitting_mb._joint_coefficient_covariance_numpy(bread, angles, intens, None, np.ones(2), n_bands=2)
    assert np.array_equal(fallback, numpy_form)


def _error_key(key):
    """An error column: ``x0_err``, ``intens_err_g``, ``a3_err_g`` (``grad_error`` comes from the gradient)."""
    return key.endswith("_err") or "_err_" in key


@needs_numba
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"no_variance": True},
        {"band_weights": {"g": 0.4, "r": 1.7}},
        {"band_weights": {"g": 0.4, "r": 1.7}, "no_variance": True},
        {"loose_validity": True},
        {"loose_validity": True, "no_variance": True},
        {"loose_validity": True, "loose_validity_band_normalization": "per_band_count", "no_variance": True},
        {"multiband_higher_harmonics": "simultaneous_in_loop", "no_variance": True},
        {"multiband_higher_harmonics": "simultaneous_original"},
        {"fit_per_band_intens_jointly": False, "no_variance": True},
        {"geometry_parameterized_solve": False, "sigma_bg": 0.3, "no_variance": True},
    ],
    ids=lambda overrides: ",".join(f"{key}={value}" for key, value in overrides.items()) or "default",
)
def test_fit_is_the_same_with_and_without_the_compiled_error_step(bands, monkeypatch, overrides):
    """Only the error columns may move, and only at rounding; geometry and intensities are bit for bit.

    Variance maps with equal band weights take the shortcut ``w (A^T W A)^-1`` before
    the compiled call, so there nothing may move at all.
    """
    images, mask, variances = bands
    overrides = dict(overrides)
    if overrides.pop("no_variance", False):
        variances = None
    shortcut = (
        variances is not None
        and "band_weights" not in overrides
        and overrides.get("loose_validity_band_normalization") != "per_band_count"
    )
    calls = []
    original = fitting_mb.joint_error_covariance

    def counting(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(fitting_mb, "joint_error_covariance", counting)
    compiled = _fit(images, mask, variances, **overrides)
    assert bool(calls) != shortcut
    monkeypatch.setattr(fitting_mb, "joint_error_covariance", None)
    separate = _fit(images, mask, variances, **overrides)
    assert len(compiled) == len(separate) > 20
    n_errors = 0
    for a, b in zip(compiled, separate):
        assert a.keys() == b.keys()
        for key in a:
            if _error_key(key) and np.isfinite(b[key]) and b[key] != 0.0 and not shortcut:
                assert a[key] == pytest.approx(b[key], rel=1e-9, abs=0.0), (a["sma"], key)
                n_errors += 1
            else:
                assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]), equal_nan=True), (a["sma"], key)
    assert shortcut or n_errors > 100


@needs_numba
@pytest.mark.parametrize(
    "overrides",
    [{"use_outer_center_regularization": True}, {"use_central_regularization": True, "no_variance": True}],
    ids=["outer regularization", "central regularization"],
)
def test_regularized_fit_agrees_with_and_without_the_compiled_error_step(bands, monkeypatch, overrides):
    """The regularizations read the error step at every iteration, so the geometry can move, at rounding."""
    images, mask, variances = bands
    overrides = dict(overrides)
    if overrides.pop("no_variance", False):
        variances = None
    compiled = _fit(images, mask, variances, **overrides)
    monkeypatch.setattr(fitting_mb, "joint_error_covariance", None)
    separate = _fit(images, mask, variances, **overrides)
    assert len(compiled) == len(separate) > 20
    _assert_same_fit(compiled, separate)


@needs_numba
@pytest.mark.parametrize("loose", [False, True])
def test_error_step_runs_once_per_ring(bands, monkeypatch, loose):
    """For the reported iteration only: once per ring, not once per iteration."""
    images, mask, _ = bands
    calls = []
    original = fitting_mb.joint_error_covariance

    def counting(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(fitting_mb, "joint_error_covariance", counting)
    isophotes = _fit(images, mask, None, loose_validity=loose)
    rings = [iso for iso in isophotes if iso["sma"] > 0]
    assert sum(int(iso["niter"]) for iso in rings) > 3 * len(rings)  # several iterations per ring
    assert 0 < len(calls) <= len(rings)
