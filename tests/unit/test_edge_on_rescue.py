"""Very flat (edge-on) galaxies: the first-isophote moment rescue and the thin-ring flag (1.6.0).

The rescue runs only after the first isophote has failed from the configured start, from
every ``max_retry_first_isophote`` retry and from the probes; it refits the first ring from
the image's second moments at sma0 and 2 * sma0. ``minor_axis_below_one_pixel`` marks rows
with sma * (1 - eps) < 1 px. The thin mocks below fail on 1.6.0 before the rescue (checked on
the frozen export of 1fdb31c): every test that expects a rescued fit fails without it.
"""

import warnings

import numpy as np
import pytest

import isoster.driver as driver_module
import isoster.multiband.driver_mb as driver_mb_module
from isoster import IsosterConfig, fit_image, isophote_results_from_fits, isophote_results_to_fits
from isoster._shared import _first_isophote_moment_rescue, _second_moment_shape
from isoster.multiband import IsosterConfigMB, fit_image_multiband

SIZE = 101
CENTRE = (SIZE - 1) / 2.0


def thin_galaxy(eps, pa=0.3, noise=0.5, seed=1, size=SIZE, r_e=8.0):
    """Exponential disk (n = 1 Sersic, I_e = 100) centred on the middle of the pixel grid."""
    yy, xx = np.mgrid[:size, :size].astype(float)
    centre = (size - 1) / 2.0
    dx, dy = xx - centre, yy - centre
    x_major = dx * np.cos(pa) + dy * np.sin(pa)
    y_minor = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.hypot(x_major, y_minor / (1.0 - eps))
    image = 100.0 * np.exp(-1.678 * (radius / r_e - 1.0))
    if noise:
        image = image + np.random.default_rng(seed).normal(0.0, noise, image.shape)
    return image


def fit_quietly(image, config, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit_image(image, kwargs.pop("mask", None), config, **kwargs)
    return result, [str(w.message) for w in caught]


def outer_eps(result, sma_min=12.0):
    rows = [iso for iso in result["isophotes"] if iso["sma"] >= sma_min and iso["stop_code"] in (0, 1, 2)]
    assert rows, "no usable outer ring"
    return float(np.median([iso["eps"] for iso in rows]))


def pa_offset_deg(pa, true_pa):
    d = (pa - true_pa) % np.pi
    return float(np.degrees(min(d, np.pi - d)))


# ---------------------------------------------------------------------------
# The moment estimate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [0.6, 0.8, 0.9])
@pytest.mark.parametrize("pa", [0.3, np.pi / 4, 2.2])
def test_second_moments_recover_the_shape_of_a_thin_disk(eps, pa):
    """A start, not a measurement: the pixelated region at sma 6 is good to a few hundredths."""
    shape = _second_moment_shape(thin_galaxy(eps, pa, noise=0.0), None, CENTRE, CENTRE, 6.0)
    assert shape is not None
    assert shape[0] == pytest.approx(eps, abs=0.05)
    assert pa_offset_deg(shape[1], pa) < 2.0


def test_second_moments_with_noise():
    shape = _second_moment_shape(thin_galaxy(0.8, 1.0, noise=2.0), None, CENTRE, CENTRE, 6.0)
    assert shape[0] == pytest.approx(0.8, abs=0.04)
    assert pa_offset_deg(shape[1], 1.0) < 2.0


def test_masked_or_nan_core_still_connects_the_region():
    """A masked or NaN core does not break the region; it stays out of the moments, which
    raises the estimate a little (0.805 -> 0.863 here, well inside the fit's reach)."""
    image = thin_galaxy(0.8, 0.3, noise=0.0)
    reference = _second_moment_shape(image, None, CENTRE, CENTRE, 6.0)
    core = np.zeros(image.shape, bool)
    core[48:53, 48:53] = True
    masked = _second_moment_shape(image, core, CENTRE, CENTRE, 6.0)
    nan_image = image.copy()
    nan_image[core] = np.nan
    with_nan = _second_moment_shape(nan_image, None, CENTRE, CENTRE, 6.0)
    assert masked == with_nan
    assert masked[0] == pytest.approx(reference[0], abs=0.07)
    assert pa_offset_deg(masked[1], reference[1]) < 1.0


@pytest.mark.parametrize("side", ["half", "tip"])
def test_masked_side_or_tip_is_restored_by_its_reflection(side):
    """Blocked pixels whose point reflection is in the region count (without that, 0.783 and
    0.785 against 0.805 unmasked; with it 0.805 and 0.820)."""
    image = thin_galaxy(0.8, 0.3, noise=0.0)
    reference = _second_moment_shape(image, None, CENTRE, CENTRE, 6.0)
    blocked = np.zeros(image.shape, bool)
    if side == "half":
        blocked[:, : int(CENTRE) - 1] = True
    else:
        blocked[48:56, 54:62] = True  # one end of the major axis
    # The level comes from the visible part of the circle only, so the region moves a little.
    shape = _second_moment_shape(image, blocked, CENTRE, CENTRE, 6.0)
    assert shape[0] == pytest.approx(reference[0], abs=0.02)
    assert pa_offset_deg(shape[1], reference[1]) < 1.5


def test_second_moments_undefined_cases():
    image = thin_galaxy(0.8, noise=0.0)
    assert _second_moment_shape(image, None, -5.0, CENTRE, 6.0) is None  # centre off the image
    assert _second_moment_shape(image, np.ones(image.shape, bool), CENTRE, CENTRE, 6.0) is None
    assert _second_moment_shape(image, None, np.nan, CENTRE, 6.0) is None
    dark_centre = image.copy()
    dark_centre[int(CENTRE), int(CENTRE)] = -1e6  # centre below the level of its circle
    assert _second_moment_shape(dark_centre, None, CENTRE, CENTRE, 6.0) is None


def test_rescue_loop_tries_sma0_then_twice_sma0_and_logs_every_attempt():
    image = thin_galaxy(0.8, noise=0.0)
    calls = []

    def fit_ring(sma, geometry):
        calls.append((sma, geometry))
        return {"stop_code": -1 if len(calls) == 1 else 0, "sma": sma}

    log = [{"attempt": 1, "sma0": 8.0, "eps": 0.2, "pa": 0.0, "stop_code": -1}]
    rescue = _first_isophote_moment_rescue(
        image, None, CENTRE, CENTRE, 6.0, 40.0, fit_ring, lambda iso: iso["stop_code"] == 0, log
    )
    assert rescue is not None and rescue[1] == 12.0
    assert [sma for sma, _ in calls] == [6.0, 12.0]
    assert [entry["attempt"] for entry in log] == [1, 2, 3]
    assert all(entry["method"] == "second_moments" for entry in log[1:])
    assert log[1]["stop_code"] == -1 and log[2]["stop_code"] == 0
    assert calls[0][1]["eps"] == pytest.approx(0.8, abs=0.03)


def test_rescue_loop_respects_maxsma_and_undefined_moments():
    image = thin_galaxy(0.8, noise=0.0)
    log = []
    rescue = _first_isophote_moment_rescue(
        image, None, CENTRE, CENTRE, 6.0, 10.0, lambda sma, g: {"stop_code": -1}, lambda iso: False, log
    )
    assert rescue is None and [entry["sma0"] for entry in log] == [6.0]  # 12 > maxsma 10
    log = []
    rescue = _first_isophote_moment_rescue(
        image, np.ones(image.shape, bool), CENTRE, CENTRE, 6.0, 40.0, lambda s, g: 1 / 0, lambda iso: True, log
    )
    assert rescue is None
    assert [(entry["eps"], entry["stop_code"]) for entry in log] == [(None, None), (None, None)]


# ---------------------------------------------------------------------------
# Single-band driver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pa", [0.3, np.pi / 4])
def test_thin_galaxy_is_rescued(pa):
    """Fails on 1.6.0 before U5 (FIRST-ISOPHOTE FAILURE); fitted from the moments now."""
    result, messages = fit_quietly(thin_galaxy(0.8, pa), IsosterConfig(sma0=6.0, maxsma=35.0))
    assert not result.get("first_isophote_failure")
    assert result["first_isophote_moment_rescue"] is True
    assert any("FIRST_ISOPHOTE_MOMENT_RESCUE" in message for message in messages)
    assert not any("FIRST_FEW_ISOPHOTE_FAILURE" in message for message in messages)
    rescue_entries = [e for e in result["first_isophote_retry_log"] if e.get("method") == "second_moments"]
    assert rescue_entries[-1]["stop_code"] in (0, 1, 2)
    assert len(result["isophotes"]) > 30
    assert outer_eps(result) == pytest.approx(0.8, abs=0.01)
    outer = [iso for iso in result["isophotes"] if iso["sma"] >= 12 and iso["stop_code"] in (0, 1, 2)]
    assert pa_offset_deg(float(np.median([iso["pa"] for iso in outer])), pa) < 1.0


def test_rescue_with_a_mask_and_a_variance_map_of_nan_pixels():
    image = thin_galaxy(0.8, 0.3)
    mask = np.zeros(image.shape, bool)
    mask[:, :30] = True
    image[60:63, 70:73] = np.nan
    result, _ = fit_quietly(image, IsosterConfig(sma0=6.0, maxsma=35.0), mask=mask)
    assert result["first_isophote_moment_rescue"] is True
    assert outer_eps(result) == pytest.approx(0.8, abs=0.02)


def test_no_rescue_when_retries_are_off(monkeypatch):
    """max_retry_first_isophote = 0 turns off the retries and the rescue alike."""

    def must_not_run(*args, **kwargs):
        raise AssertionError("the moment rescue ran")

    monkeypatch.setattr(driver_module, "_first_isophote_moment_rescue", must_not_run)
    result, messages = fit_quietly(thin_galaxy(0.8), IsosterConfig(sma0=6.0, maxsma=35.0, max_retry_first_isophote=0))
    assert result["first_isophote_failure"] is True
    assert "first_isophote_moment_rescue" not in result
    failure = [m for m in messages if "FIRST_FEW_ISOPHOTE_FAILURE" in m]
    assert failure and "max_retry_first_isophote > 0" in failure[0]


def test_a_fit_that_works_never_reaches_the_rescue(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the moment rescue ran")

    monkeypatch.setattr(driver_module, "_first_isophote_moment_rescue", must_not_run)
    result, _ = fit_quietly(thin_galaxy(0.3), IsosterConfig(sma0=6.0, maxsma=35.0))
    assert "first_isophote_moment_rescue" not in result
    assert "first_isophote_retry_log" not in result


def test_rescue_metadata_survives_a_fits_round_trip(tmp_path):
    result, _ = fit_quietly(thin_galaxy(0.8), IsosterConfig(sma0=6.0, maxsma=35.0))
    path = tmp_path / "thin.fits"
    isophote_results_to_fits(result, str(path))
    loaded = isophote_results_from_fits(str(path))
    assert loaded["first_isophote_moment_rescue"] is True
    assert loaded["first_isophote_retry_log"][-1]["method"] == "second_moments"
    flags = [bool(iso["minor_axis_below_one_pixel"]) for iso in loaded["isophotes"]]
    assert flags == [iso["minor_axis_below_one_pixel"] for iso in result["isophotes"]]


# ---------------------------------------------------------------------------
# Thin-ring flag
# ---------------------------------------------------------------------------


def assert_flag_matches_geometry(rows):
    for iso in rows:
        assert isinstance(iso["minor_axis_below_one_pixel"], bool)
        assert iso["minor_axis_below_one_pixel"] == bool(iso["sma"] * (1.0 - iso["eps"]) < 1.0)


def test_thin_ring_flag_on_every_row():
    result, _ = fit_quietly(thin_galaxy(0.8), IsosterConfig(sma0=6.0, maxsma=35.0, minsma=0.0))
    rows = result["isophotes"]
    assert_flag_matches_geometry(rows)
    central = [iso for iso in rows if iso["sma"] == 0.0][0]
    assert central["minor_axis_below_one_pixel"] is True
    flags = [iso["minor_axis_below_one_pixel"] for iso in rows if iso["sma"] > 0]
    assert any(flags) and not all(flags)


def test_thin_ring_flag_in_forced_photometry():
    image = thin_galaxy(0.8)
    template, _ = fit_quietly(image, IsosterConfig(sma0=6.0, maxsma=35.0))
    forced, _ = fit_quietly(image, IsosterConfig(), template=template)
    assert_flag_matches_geometry(forced["isophotes"])


def test_thin_ring_flag_on_a_round_galaxy_marks_only_the_innermost_rings():
    result, _ = fit_quietly(thin_galaxy(0.1, noise=0.5), IsosterConfig(sma0=6.0, maxsma=35.0))
    flagged = [iso["sma"] for iso in result["isophotes"] if iso["minor_axis_below_one_pixel"] and iso["sma"] > 0]
    assert flagged and max(flagged) < 1.0 / 0.85


# ---------------------------------------------------------------------------
# Multi-band
# ---------------------------------------------------------------------------


def fit_mb_quietly(images, config, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit_image_multiband(images, kwargs.pop("masks", None), config, **kwargs)
    return result, [str(w.message) for w in caught]


@pytest.mark.parametrize("reference_band", ["g", "r"])
def test_multiband_thin_galaxy_is_rescued(reference_band):
    """Fails on 1.6.0 before U5; the rescue takes the moments from the reference band."""
    image_g = thin_galaxy(0.8, 0.3, seed=1)
    image_r = 2.0 * thin_galaxy(0.8, 0.3, noise=0.0) + np.random.default_rng(2).normal(0.0, 1.0, image_g.shape)
    config = IsosterConfigMB(bands=["g", "r"], reference_band=reference_band, sma0=6.0, maxsma=35.0)
    result, messages = fit_mb_quietly([image_g, image_r], config)
    assert not result.get("first_isophote_failure")
    assert result["first_isophote_moment_rescue"] is True
    assert any("FIRST_ISOPHOTE_MOMENT_RESCUE (multiband)" in m and repr(reference_band) in m for m in messages)
    assert outer_eps(result) == pytest.approx(0.8, abs=0.01)
    assert_flag_matches_geometry(result["isophotes"])
    assert not any(key.startswith("minor_axis_below_one_pixel_") for key in result["isophotes"][0])


def test_multiband_no_rescue_when_retries_are_off(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the moment rescue ran")

    monkeypatch.setattr(driver_mb_module, "_first_isophote_moment_rescue", must_not_run)
    image = thin_galaxy(0.8)
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g", sma0=6.0, maxsma=35.0, max_retry_first_isophote=0)
    result, _ = fit_mb_quietly([image, 2.0 * image], config)
    assert result["first_isophote_failure"] is True
    assert "first_isophote_moment_rescue" not in result


def test_multiband_thin_ring_flag_in_forced_photometry():
    image = thin_galaxy(0.8)
    template, _ = fit_quietly(image, IsosterConfig(sma0=6.0, maxsma=35.0))
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g")
    forced, _ = fit_mb_quietly([image, 2.0 * image], config, template_isophotes=template)
    assert_flag_matches_geometry(forced["isophotes"])


# ---------------------------------------------------------------------------
# Fixed eps / pa are held by the retries and the rescue (U7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "perturbations", [driver_module._first_isophote_perturbations, driver_mb_module._first_isophote_perturbations]
)
def test_retries_never_perturb_a_fixed_eps_or_pa(perturbations):
    """Before U7 retry 3 set eps to 0.05 and retry 4 rotated pa under fix_eps / fix_pa."""
    free = perturbations(10.0, 0.4, 0.3, 10)
    assert {eps for _, eps, _ in free} == {0.4, 0.05} and len({pa for _, _, pa in free}) > 1
    held = perturbations(10.0, 0.4, 0.3, 10, fix_eps=True, fix_pa=True)
    assert [sma for sma, _, _ in held] == [sma for sma, _, _ in free]
    assert all(eps == 0.4 and pa == 0.3 for _, eps, pa in held)
    eps_only = perturbations(10.0, 0.4, 0.3, 10, fix_eps=True)
    assert all(eps == 0.4 for _, eps, _ in eps_only)
    assert [pa for _, _, pa in eps_only] == [pa for _, _, pa in free]


def test_rescue_takes_only_the_free_parameter_from_the_moments():
    image = thin_galaxy(0.8, 0.3, noise=0.0)
    calls = []

    def fit_ring(sma, geometry):
        calls.append(geometry)
        return {"stop_code": 0}

    log = []
    _first_isophote_moment_rescue(image, None, CENTRE, CENTRE, 6.0, 40.0, fit_ring, lambda iso: True, log, fixed_pa=0.6)
    assert calls[-1]["pa"] == 0.6 and calls[-1]["eps"] == pytest.approx(0.8, abs=0.03)
    assert log[-1]["pa"] == 0.6
    _first_isophote_moment_rescue(image, None, CENTRE, CENTRE, 6.0, 40.0, fit_ring, lambda iso: True, [], fixed_eps=0.2)
    assert calls[-1]["eps"] == 0.2 and calls[-1]["pa"] == pytest.approx(0.3, abs=0.03)
    log = []
    rescue = _first_isophote_moment_rescue(
        image, None, CENTRE, CENTRE, 6.0, 40.0, lambda s, g: 1 / 0, lambda iso: True, log, fixed_eps=0.2, fixed_pa=0.6
    )
    assert rescue is None and log == []


@pytest.mark.parametrize("fixed_pa", [0.3, 0.6])
def test_fixed_pa_is_held_on_every_ring_of_a_rescued_fit(fixed_pa):
    """Before U7 the rescue replaced the fixed pa by the moment estimate (0.287) on every ring."""
    config = IsosterConfig(sma0=6.0, maxsma=35.0, fix_pa=True, pa=fixed_pa)
    result, _ = fit_quietly(thin_galaxy(0.8, 0.3), config)
    rows = [iso for iso in result["isophotes"] if iso["sma"] > 0]
    assert all(iso["pa"] == fixed_pa for iso in rows)
    for entry in result.get("first_isophote_retry_log", []):
        assert entry["pa"] == fixed_pa


def test_fixed_eps_is_held_on_every_ring_of_a_rescued_fit():
    config = IsosterConfig(sma0=6.0, maxsma=35.0, fix_eps=True, eps=0.2)
    result, _ = fit_quietly(thin_galaxy(0.8, 0.3), config)
    assert all(iso["eps"] == 0.2 for iso in result["isophotes"] if iso["sma"] > 0)
    assert all(entry["eps"] == 0.2 for entry in result["first_isophote_retry_log"])


def test_multiband_fixed_pa_is_held_on_every_ring_of_a_rescued_fit():
    image = thin_galaxy(0.8, 0.3)
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g", sma0=6.0, maxsma=35.0, fix_pa=True, pa=0.6)
    result, _ = fit_mb_quietly([image, 2.0 * image], config)
    assert all(iso["pa"] == 0.6 for iso in result["isophotes"] if iso["sma"] > 0)
    assert all(entry["pa"] == 0.6 for entry in result["first_isophote_retry_log"])
