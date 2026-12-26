"""Multi-band harmonics since 1.5.0: centred gradient, reported ellipse, noise rule.

Three properties of the stored ``a_n_<b>``, ``b_n_<b>``:

- each band is normalized by a centred gradient measured on the reported ellipse
  (``compute_harmonic_gradient_mb``), not by the fit's one-sided gradient;
- they are measured on the samples of the reported (best) iteration, not on those
  of the last iteration;
- they are zero on rings whose pooled gradient fails the fit's own ``maxgerr``
  test and, in ``independent`` mode, in a band whose own gradient fails it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from benchmarks.utils.sersic_model import create_sersic_image_with_harmonics, integrated_harmonic_truth
from isoster.fitting import compute_deviations, compute_harmonic_gradient
from isoster.multiband import IsosterConfigMB, fit_image_multiband, fitting_mb
from isoster.multiband.fitting_mb import _per_band_sigma_clip, compute_harmonic_gradient_mb
from isoster.multiband.sampling_mb import (
    extract_isophote_data_multi_prepared,
    prepare_inputs,
    prepare_sampling_stack,
    ring_sampling_stack,
)

SHAPE = (401, 401)
EFFECTIVE_RADIUS = 40.0
ELLIPTICITY = 0.3
POSITION_ANGLE = 0.5
PLANTED_B4 = 0.02
HARMONIC_KEYS = ("a3", "b3", "a4", "b4")


@pytest.fixture(scope="module")
def planted_mock():
    """Noiseless de Vaucouleurs image with a planted b4, and its description."""
    return create_sersic_image_with_harmonics(
        4, EFFECTIVE_RADIUS, 1000.0, ELLIPTICITY, POSITION_ANGLE, SHAPE, {(4, "cos"): PLANTED_B4}
    )


def _config(**overrides):
    settings = dict(
        bands=["g", "r"],
        reference_band="g",
        x0=SHAPE[1] / 2.0,
        y0=SHAPE[0] / 2.0,
        eps=ELLIPTICITY,
        pa=POSITION_ANGLE,
        sma0=20.0,
        minsma=3.0,
        maxsma=150.0,
        use_eccentric_anomaly=False,
        debug=True,
    )
    settings.update(overrides)
    return IsosterConfigMB(**settings)


def _noisy_bands(image, sigma_g, sigma_r, seed=3):
    rng = np.random.default_rng(seed)
    return [image + rng.normal(0.0, sigma_g, SHAPE), 0.5 * image + rng.normal(0.0, sigma_r, SHAPE)]


def _fit(images, **overrides):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image_multiband(images, config=_config(**overrides))


def _has_harmonics(iso, band):
    return any(iso[f"{key}_{band}"] != 0.0 for key in HARMONIC_KEYS)


def _relative_gradient_error(gradient, error):
    if gradient is None or error is None or not np.isfinite(gradient) or not np.isfinite(error) or gradient >= 0:
        return np.inf
    return abs(error / gradient)


def test_centred_gradient_equals_single_band_function(planted_mock):
    """Per band, the multi-band gradient is the single-band ``compute_harmonic_gradient``."""
    image = planted_mock[0]
    config = _config()
    image_stack, masks_resolved, var_stack = prepare_inputs([image, 0.5 * image], None, None)
    geometry = dict(x0=200.3, y0=199.6, sma=35.0, eps=0.28, pa=0.55)
    gradients = compute_harmonic_gradient_mb(image_stack, masks_resolved, var_stack, geometry, config)
    single_band_settings = dict(
        astep=config.astep,
        linear_growth=False,
        integrator="mean",
        use_eccentric_anomaly=False,
        sclip=config.sclip,
        nclip=config.nclip,
    )
    for band_image, gradient in zip((image, 0.5 * image), gradients):
        expected = compute_harmonic_gradient(band_image, None, geometry, single_band_settings)
        assert gradient == pytest.approx(expected, rel=1e-10)
    assert gradients[1] == pytest.approx(0.5 * gradients[0], rel=1e-12)


def test_centred_gradient_is_none_for_a_band_without_a_falling_profile(planted_mock):
    """A band whose two rings do not give a finite negative slope has no usable gradient."""
    image = planted_mock[0]
    image_stack, masks_resolved, var_stack = prepare_inputs([image, np.full(SHAPE, 3.0)], None, None)
    geometry = dict(x0=200.0, y0=200.0, sma=35.0, eps=ELLIPTICITY, pa=POSITION_ANGLE)
    gradients = compute_harmonic_gradient_mb(image_stack, masks_resolved, var_stack, geometry, _config())
    assert gradients[0] is not None and gradients[0] < 0
    assert gradients[1] is None


def test_planted_harmonic_is_recovered_within_one_percent(planted_mock):
    """Noiseless planted b4: both bands within 1 % of the analytic answer.

    With the one-sided gradient the same rings are 12 to 19 % high.
    """
    image, meta = planted_mock
    isophotes = _fit([image, 0.5 * image])["isophotes"]
    judged = [iso for iso in isophotes if iso["stop_code"] == 0 and 20.0 <= iso["sma"] <= 100.0]
    assert len(judged) >= 10
    for iso in judged:
        truth = integrated_harmonic_truth(meta, iso["sma"], [4])[4]["b_bender"]
        for band in ("g", "r"):
            assert iso[f"b4_{band}"] / truth == pytest.approx(1.0, abs=0.01), (iso["sma"], band)
            # The fit's own one-sided gradient would have given a value this much larger.
            assert iso[f"grad_harmonic_{band}"] / iso[f"grad_{band}"] > 1.05


def test_harmonics_are_measured_on_the_reported_ellipse(planted_mock, monkeypatch):
    """Stored harmonics equal a fresh measurement on the reported ellipse, also where the last iteration differs."""
    image = planted_mock[0]
    bands = _noisy_bands(image, 20.0, 10.0)

    # Record the ellipse of the last ring read at each sma: the final iteration's.
    last_ellipse = {}
    original_extract = fitting_mb.extract_isophote_data_multi_prepared

    def recording_extract(*args, **kwargs):
        last_ellipse[args[5]] = (args[3], args[4], args[6], args[7])
        return original_extract(*args, **kwargs)

    final_ellipse = {}
    original_gradient = fitting_mb.compute_harmonic_gradient_mb

    def recording_gradient(image_stack, masks_resolved, var_stack, geometry, config, **kwargs):
        # Called once per ring, after the loop and before any of its own ring reads.
        final_ellipse[geometry["sma"]] = last_ellipse[geometry["sma"]]
        return original_gradient(image_stack, masks_resolved, var_stack, geometry, config, **kwargs)

    # With numba the iterations read their ring inside the compiled call (1.5.1).
    original_iteration = fitting_mb.joint_ring_iteration

    def recording_iteration(*args):
        last_ellipse[args[9]] = (args[7], args[8], args[10], args[11])
        return original_iteration(*args)

    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)  # its iterations cannot be recorded
    monkeypatch.setattr(fitting_mb, "extract_isophote_data_multi_prepared", recording_extract)
    if original_iteration is not None:
        monkeypatch.setattr(fitting_mb, "joint_ring_iteration", recording_iteration)
    monkeypatch.setattr(fitting_mb, "compute_harmonic_gradient_mb", recording_gradient)
    result = _fit(bands)
    monkeypatch.undo()

    config = _config()
    image_stack, masks_resolved, var_stack = prepare_inputs(bands, None, None)
    prepared_stack, prepared_order = prepare_sampling_stack(image_stack, config.sampling_interpolation)
    n_checked = n_last_iteration_differs = 0
    for iso in result["isophotes"]:
        if iso["sma"] == 0 or not _has_harmonics(iso, "g"):
            continue
        reported = (iso["x0"], iso["y0"], iso["eps"], iso["pa"])
        n_last_iteration_differs += final_ellipse[iso["sma"]] != reported
        stack, order = ring_sampling_stack(config, iso["sma"], image_stack, prepared_stack, prepared_order)
        data = extract_isophote_data_multi_prepared(
            image_stack,
            masks_resolved,
            var_stack,
            iso["x0"],
            iso["y0"],
            iso["sma"],
            iso["eps"],
            iso["pa"],
            use_eccentric_anomaly=False,
            sampling_stack=stack,
            interpolation_order=order,
        )
        angles, _, intens, _, _ = _per_band_sigma_clip(
            data.angles,
            data.phi,
            data.intens,
            data.variances,
            config.sclip,
            config.nclip,
            config.sclip_low,
            config.sclip_high,
        )
        for band_index, band in enumerate(("g", "r")):
            if not _has_harmonics(iso, band):
                continue
            expected = compute_deviations(angles, intens[band_index], iso["sma"], iso[f"grad_harmonic_{band}"], 4)
            assert iso[f"a4_{band}"] == pytest.approx(expected[0], rel=1e-9, abs=1e-14)
            assert iso[f"b4_{band}"] == pytest.approx(expected[1], rel=1e-9, abs=1e-14)
            n_checked += 1
    assert n_checked >= 20
    # The fixture must contain rings where measuring on the last iteration would give another answer.
    assert n_last_iteration_differs >= 3


def test_no_harmonics_where_the_pooled_gradient_fails():
    """Harmonics are stored only for stop codes 0 and 2 with the pooled gradient within ``maxgerr``.

    A Gaussian profile is flat at the centre, so the inward rings, which skip the
    fit's gradient test, converge on a gradient that is lost in the noise.
    """
    y, x = np.indices(SHAPE)
    dx, dy = x - SHAPE[1] / 2.0, y - SHAPE[0] / 2.0
    radius = np.hypot(
        dx * np.cos(POSITION_ANGLE) + dy * np.sin(POSITION_ANGLE),
        (-dx * np.sin(POSITION_ANGLE) + dy * np.cos(POSITION_ANGLE)) / (1.0 - ELLIPTICITY),
    )
    result = _fit(_noisy_bands(1000.0 * np.exp(-((radius / 30.0) ** 2)), 20.0, 10.0), minsma=1.0, maxsma=80.0)
    maxgerr = _config().maxgerr
    n_converged_without = 0
    for iso in result["isophotes"]:
        if iso["sma"] == 0:
            continue
        pooled_fails = _relative_gradient_error(iso["grad"], iso["grad_error"]) > maxgerr
        if iso["stop_code"] not in (0, 2) or pooled_fails:
            for band in ("g", "r"):
                assert not _has_harmonics(iso, band), (iso["sma"], iso["stop_code"], band)
                assert all(iso[f"{key}_err_{band}"] == 0.0 for key in HARMONIC_KEYS)
                assert np.isnan(iso[f"grad_harmonic_{band}"])
            n_converged_without += iso["stop_code"] in (0, 2)
    # The rule must act on rings that did converge, or the test shows nothing new.
    assert n_converged_without >= 1


def test_independent_mode_drops_only_the_band_whose_own_gradient_fails(planted_mock):
    """A faint band loses its harmonics where its own gradient is noise; the bright band keeps them."""
    image = planted_mock[0]
    result = _fit(_noisy_bands(image, 2.0, 200.0))
    maxgerr = _config().maxgerr
    n_only_bright_band = 0
    for iso in result["isophotes"]:
        if iso["sma"] == 0:
            continue
        for band in ("g", "r"):
            if _has_harmonics(iso, band):
                assert _relative_gradient_error(iso[f"grad_{band}"], iso[f"grad_error_{band}"]) <= maxgerr
                assert iso[f"grad_harmonic_{band}"] < 0
        if _has_harmonics(iso, "g") and not _has_harmonics(iso, "r"):
            assert _relative_gradient_error(iso["grad"], iso["grad_error"]) <= maxgerr
            n_only_bright_band += 1
    assert n_only_bright_band >= 2


def test_shared_mode_does_not_apply_the_per_band_test(planted_mock):
    """In ``shared`` mode a faint band keeps the shared shape: one coefficient is fitted for all bands."""
    image = planted_mock[0]
    result = _fit(_noisy_bands(image, 2.0, 200.0), multiband_higher_harmonics="shared")
    maxgerr = _config().maxgerr
    n_faint_band_kept = 0
    for iso in result["isophotes"]:
        if iso["sma"] == 0 or not _has_harmonics(iso, "r"):
            continue
        n_faint_band_kept += _relative_gradient_error(iso["grad_r"], iso["grad_error_r"]) > maxgerr
        # Both bands normalize to the one shared value.
        normalized = [-iso[f"b4_{band}"] / (iso["sma"] * iso[f"grad_harmonic_{band}"]) for band in ("g", "r")]
        assert normalized[0] == pytest.approx(normalized[1], rel=1e-9)
    assert n_faint_band_kept >= 1


@pytest.mark.parametrize("mode", ["simultaneous_in_loop", "simultaneous_original"])
def test_simultaneous_modes_follow_the_pooled_rule(planted_mock, mode):
    """The experimental modes store harmonics on the same rings as the default and expose the gradient."""
    image = planted_mock[0]
    result = _fit(_noisy_bands(image, 20.0, 10.0), multiband_higher_harmonics=mode)
    maxgerr = _config().maxgerr
    n_with = 0
    for iso in result["isophotes"]:
        if iso["sma"] == 0:
            continue
        kept = iso["stop_code"] in (0, 2) and _relative_gradient_error(iso["grad"], iso["grad_error"]) <= maxgerr
        for band in ("g", "r"):
            if not kept:
                assert not _has_harmonics(iso, band)
            elif _has_harmonics(iso, band):
                assert iso[f"grad_harmonic_{band}"] < 0
                n_with += 1
    assert n_with >= 10


def test_forced_photometry_reproduces_the_free_fit_harmonics(planted_mock):
    """Forced photometry on a free fit's ellipses stores the same harmonics, from the same gradient."""
    image = planted_mock[0]
    bands = _noisy_bands(image, 5.0, 2.5)
    free = _fit(bands)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forced = fit_image_multiband(bands, config=_config(), template_isophotes=free)
    forced_by_sma = {iso["sma"]: iso for iso in forced["isophotes"]}
    n_checked = 0
    for iso in free["isophotes"]:
        if iso["sma"] == 0:
            continue
        match = forced_by_sma[iso["sma"]]
        for band in ("g", "r"):
            if not _has_harmonics(iso, band):
                continue
            assert match[f"grad_{band}"] == pytest.approx(iso[f"grad_harmonic_{band}"], rel=1e-12)
            assert match[f"grad_harmonic_{band}"] == match[f"grad_{band}"]
            for key in HARMONIC_KEYS:
                assert match[f"{key}_{band}"] == pytest.approx(iso[f"{key}_{band}"], rel=1e-9, abs=1e-14)
            n_checked += 1
    assert n_checked >= 20


def test_every_debug_row_carries_the_gradient_column(planted_mock):
    """``grad_harmonic_<b>`` exists on every row of a debug fit, so the table has uniform columns."""
    image = planted_mock[0]
    result = _fit(_noisy_bands(image, 20.0, 10.0), minsma=0.0)
    for iso in result["isophotes"]:
        for band in ("g", "r"):
            assert f"grad_harmonic_{band}" in iso, iso["sma"]


@pytest.mark.parametrize(
    "overrides",
    [
        dict(linear_growth=True, astep=2.0),
        dict(integrator="median", fit_per_band_intens_jointly=False),
        dict(use_eccentric_anomaly=True),
    ],
    ids=["linear", "median", "eccentric"],
)
def test_centred_gradient_follows_the_fit_settings(planted_mock, overrides):
    """Step rule, integrator and sampling angle reach the gradient rings as in single-band."""
    image = planted_mock[0]
    bands = _noisy_bands(image, 5.0, 2.5)
    config = _config(**overrides)
    image_stack, masks_resolved, var_stack = prepare_inputs(bands, None, None)
    geometry = dict(x0=200.3, y0=199.6, sma=35.0, eps=0.28, pa=0.55)
    gradients = compute_harmonic_gradient_mb(image_stack, masks_resolved, var_stack, geometry, config)
    default_gradients = compute_harmonic_gradient_mb(image_stack, masks_resolved, var_stack, geometry, _config())
    single_band_settings = dict(
        astep=config.astep,
        linear_growth=config.linear_growth,
        integrator=config.integrator,
        use_eccentric_anomaly=config.use_eccentric_anomaly,
        sclip=config.sclip,
        nclip=config.nclip,
    )
    for band_image, gradient, default_gradient in zip(bands, gradients, default_gradients):
        assert gradient == pytest.approx(
            compute_harmonic_gradient(band_image, None, geometry, single_band_settings), rel=1e-10
        )
        # The setting must change the number, or the comparison above shows nothing.
        assert gradient != default_gradient


def _bands_with_one_band_missing_outside(image, radius_limit):
    """Two noisy bands plus a third that has no data beyond ``radius_limit`` pixels."""
    rng = np.random.default_rng(5)
    y, x = np.indices(SHAPE)
    third = 0.7 * image + rng.normal(0.0, 3.0, SHAPE)
    third[np.hypot(x - SHAPE[1] / 2.0, y - SHAPE[0] / 2.0) > radius_limit] = np.nan
    return _noisy_bands(image, 5.0, 2.5) + [third]


def test_dropped_band_keeps_its_nan_marker(planted_mock):
    """Loose validity: a band dropped at a ring has NaN harmonics and a NaN gradient, never zeros."""
    bands = _bands_with_one_band_missing_outside(planted_mock[0], 60.0)
    for mode in ("independent", "shared"):
        # A band is dropped below 60 % coverage, so rings that still have samples of it are dropped too.
        result = _fit(
            bands,
            bands=["g", "r", "i"],
            loose_validity=True,
            loose_validity_min_per_band_frac=0.6,
            multiband_higher_harmonics=mode,
        )
        n_dropped = 0
        for iso in result["isophotes"]:
            if iso["sma"] == 0 or not np.isnan(iso["intens_i"]) or iso["stop_code"] not in (0, 2):
                continue
            assert all(np.isnan(iso[f"{key}_i"]) for key in HARMONIC_KEYS), (mode, iso["sma"])
            assert np.isnan(iso["grad_harmonic_i"]), (mode, iso["sma"])
            n_dropped += 1
        assert n_dropped >= 2, mode


def test_forced_photometry_keeps_the_nan_marker_of_an_empty_band(planted_mock):
    """Forced photometry under loose validity: a band without samples reports NaN harmonics, the others values."""
    bands = _bands_with_one_band_missing_outside(planted_mock[0], 60.0)
    template = [dict(sma=sma, x0=200.5, y0=200.5, eps=ELLIPTICITY, pa=POSITION_ANGLE) for sma in (30.0, 90.0, 100.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forced = fit_image_multiband(
            bands, config=_config(bands=["g", "r", "i"], loose_validity=True), template_isophotes=template
        )
    inside, *outside = forced["isophotes"]
    assert all(np.isfinite(inside[f"{key}_i"]) for key in HARMONIC_KEYS)
    for iso in outside:
        assert np.isnan(iso["intens_i"])
        assert all(np.isnan(iso[f"{key}_i"]) for key in HARMONIC_KEYS)
        assert all(iso[f"{key}_g"] != 0.0 for key in HARMONIC_KEYS)


def test_gradient_column_survives_a_fits_round_trip(planted_mock, tmp_path):
    """``grad_harmonic_<b>`` is written to and read back from the Schema-1 file unchanged."""
    from isoster.multiband.utils_mb import isophote_results_mb_from_fits, isophote_results_mb_to_fits

    result = _fit([planted_mock[0], 0.5 * planted_mock[0]])
    path = tmp_path / "result.fits"
    isophote_results_mb_to_fits(result, str(path))
    restored = isophote_results_mb_from_fits(str(path))
    n_checked = 0
    for before, after in zip(result["isophotes"], restored["isophotes"]):
        for band in ("g", "r"):
            if np.isfinite(before[f"grad_harmonic_{band}"]):
                assert after[f"grad_harmonic_{band}"] == before[f"grad_harmonic_{band}"]
                n_checked += 1
    assert n_checked >= 20


def test_centred_gradient_rings_are_clipped(planted_mock):
    """Sigma clipping reaches the gradient rings (a sample clipped in one band is dropped in all, as in the fit)."""
    image = planted_mock[0].copy()
    image[200:204, 232:236] += 5000.0  # a compact source on the outer gradient ring
    image_stack, masks_resolved, var_stack = prepare_inputs([image, 0.5 * image], None, None)
    geometry = dict(x0=200.5, y0=200.5, sma=30.0, eps=0.0, pa=0.0)
    unclipped = compute_harmonic_gradient_mb(image_stack, masks_resolved, var_stack, geometry, _config(nclip=0))
    clipped = compute_harmonic_gradient_mb(image_stack, masks_resolved, var_stack, geometry, _config(nclip=3))
    clean_stack = prepare_inputs([planted_mock[0], 0.5 * planted_mock[0]], None, None)[0]
    clean = compute_harmonic_gradient_mb(clean_stack, masks_resolved, var_stack, geometry, _config(nclip=0))
    assert unclipped[0] is None or abs(unclipped[0] - clean[0]) > 0.2 * abs(clean[0])
    assert clipped[0] == pytest.approx(clean[0], rel=0.05)


def test_no_harmonics_on_a_failed_ring_whose_best_iteration_had_a_good_gradient(planted_mock, monkeypatch):
    """Stop code -1 stores no harmonics even when the reported iteration passed the gradient test.

    The gradient is measured normally on the first iteration of the ring and reported as lost
    (relative error 10) afterwards, so the ring ends with stop code -1 while its best iteration,
    the first, carries a well-measured gradient.
    """
    original = fitting_mb.compute_joint_gradient
    n_calls = 0

    def gradient_lost_after_first_iteration(*args, **kwargs):
        nonlocal n_calls
        n_calls += 1
        gradient, error, per_band, per_band_error = original(*args, **kwargs)
        return gradient, (error if n_calls == 1 else 10.0 * abs(gradient)), per_band, per_band_error

    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)  # it measures its gradients itself
    monkeypatch.setattr(fitting_mb, "compute_joint_gradient", gradient_lost_after_first_iteration)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iso = fitting_mb.fit_isophote_mb(
            _noisy_bands(planted_mock[0], 20.0, 10.0),
            None,
            60.0,
            dict(x0=201.5, y0=199.5, eps=0.25, pa=0.6),
            _config(use_lazy_gradient=False),
        )
    assert iso["stop_code"] == -1
    # The fixture must be the case described: a reported iteration with a good gradient.
    assert _relative_gradient_error(iso["grad"], iso["grad_error"]) <= _config().maxgerr
    for band in ("g", "r"):
        assert not _has_harmonics(iso, band)
        assert np.isnan(iso[f"grad_harmonic_{band}"])


@pytest.mark.parametrize("normalize", [True, False], ids=["noise units", "raw units"])
@pytest.mark.parametrize("mode", ["simultaneous_in_loop", "simultaneous_original"])
def test_simultaneous_band_without_a_gradient_stores_zeros(planted_mock, mode, normalize):
    """The simultaneous modes write one amplitude into every band; a band with no gradient to normalize it gets zeros.

    The second band is flat (sky only), so its centred gradient is noise around zero and is
    not negative on about half of the rings. The one amplitude is fitted in the units the
    solve reads: each band's noise units under ``band_noise_normalization`` (1.7.0), so a
    band's raw column is that amplitude times its noise scale; raw units otherwise, where
    every band stores the identical number (1.6.0).
    """
    rng = np.random.default_rng(1)
    bands = [planted_mock[0] + rng.normal(0.0, 2.0, SHAPE), 50.0 + rng.normal(0.0, 2.0, SHAPE)]
    result = _fit(bands, multiband_higher_harmonics=mode, band_noise_normalization=normalize)
    scales = result.get("band_noise_scales", {"g": 1.0, "r": 1.0})
    n_without_gradient = n_with_gradient = 0
    for iso in result["isophotes"]:
        if iso["sma"] == 0 or not _has_harmonics(iso, "g"):
            continue
        if np.isnan(iso["grad_harmonic_r"]):
            assert not _has_harmonics(iso, "r"), iso["sma"]
            assert all(iso[f"{key}_err_r"] == 0.0 for key in HARMONIC_KEYS)
            n_without_gradient += 1
        else:
            # With a gradient the band carries the same amplitude as the other one.
            if normalize:
                assert iso["b4_r"] / scales["r"] == pytest.approx(iso["b4_g"] / scales["g"], rel=1e-12)
            else:
                assert iso["b4_r"] == iso["b4_g"]
            n_with_gradient += 1
    assert n_without_gradient >= 5 and n_with_gradient >= 5


def test_per_band_sample_count_belongs_to_the_reported_iteration(planted_mock, monkeypatch):
    """``n_valid_<b>`` is the count of the best iteration, like ``ndata``, not of the last one.

    Sigma clipping makes the number of surviving samples vary from one iteration to the
    next; the test replays the fit to make sure the fixture has rings where it did.
    """
    bands = _noisy_bands(planted_mock[0], 20.0, 10.0)
    counts_seen = {}
    original_clip = fitting_mb._per_band_sigma_clip

    def recording_clip(*args, **kwargs):
        clipped = original_clip(*args, **kwargs)
        counts_seen.setdefault("current", []).append(len(clipped[0]))
        return clipped

    # With numba the iterations clip inside the compiled call (1.5.1).
    original_iteration = fitting_mb.joint_ring_iteration

    def recording_iteration(*args):
        fitted = original_iteration(*args)
        counts_seen.setdefault("current", []).append(len(fitted[0]))
        return fitted

    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)  # its iterations cannot be recorded
    monkeypatch.setattr(fitting_mb, "_per_band_sigma_clip", recording_clip)
    if original_iteration is not None:
        monkeypatch.setattr(fitting_mb, "joint_ring_iteration", recording_iteration)
    result = _fit(bands, nclip=3, sclip=2.0)
    monkeypatch.undo()

    rings = [iso for iso in result["isophotes"] if iso["sma"] > 0 and iso["stop_code"] in (0, 2)]
    assert len(rings) >= 30
    for iso in rings:
        for band in ("g", "r"):
            assert iso[f"n_valid_{band}"] == iso["ndata"], iso["sma"]
    # Counts did change between ring reads, so the last iteration's count is not always the reported one.
    assert len(set(counts_seen["current"])) > len(rings)
