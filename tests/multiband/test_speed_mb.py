"""The 1.5.1 speed changes of the multi-band fit leave its results where they were.

- The compiled ring read (``numba_kernels_mb.read_ring_stack``) returns, bit for
  bit, the arrays of the separate calls it replaces.
- The output row is built once per ring, from the best iteration.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from isoster.multiband import IsosterConfigMB, fit_image_multiband, fitting_mb, sampling_mb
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
def test_compiled_read_is_used_only_for_one_shared_mask(bands, monkeypatch):
    """Per-band masks and loose validity keep the separate calls and still agree."""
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
    read(mask, loose=True)
    assert len(calls) == 1
    _assert_same_ring(shared, per_band)


def test_fit_is_the_same_with_and_without_the_compiled_read(bands, monkeypatch):
    images, mask, variances = bands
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
