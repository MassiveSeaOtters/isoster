"""Multi-band fits independent of each band's flux units (1.7.0, ``band_noise_normalization``).

A change of one band's flux unit multiplies its image by k and its variance map by k**2.
With the normalization on, the joint fit must not notice: the geometry agrees to
rounding, the iteration counts and stop codes are the same, that band's flux-unit
columns scale by k, and every other column is unchanged (the pooled ``grad``,
``grad_error`` and ``rms`` are in noise units). The test runs over every setting the
spec names: with and without variance maps, clipping on and off, shared and loose
validity, joint and ``ref`` combination, in-loop and post-hoc higher harmonics, the LSB
lock, the central and outer regularizations, a per-band ``sigma_bg``, and forced
photometry. The noise estimate, the config fields and the FITS/ASDF records are tested
here too. ``band_noise_normalization=False`` reproducing 1.6.0 bit for bit is checked
by the harness (``benchmarks/mb_band_noise/README.md``), against a frozen 1.6.0 copy.
"""

import math
import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from isoster.config import revalidate_config
from isoster.multiband import IsosterConfigMB, fit_image_multiband
from isoster.multiband.band_noise_mb import (
    SOURCE_FALLBACK,
    SOURCE_GIVEN,
    SOURCE_IMAGE,
    SOURCE_VARIANCE_MAP,
    estimate_band_noise,
    flux_unit_columns,
    pixel_spread,
    second_difference_noise,
    variance_map_noise,
)
from isoster.multiband.utils_mb import (
    isophote_results_mb_from_asdf,
    isophote_results_mb_from_fits,
    isophote_results_mb_to_asdf,
    isophote_results_mb_to_fits,
)

SHAPE = (111, 111)
SCALES = (0.5, 2.0, 10.0)
RESCALED = "r"
# Geometry must agree to rounding (measured: about 3e-14 px at k = 10, exactly at 0.5 and 2).
GEOMETRY_TOLERANCE = 1e-9
# Flux columns scale by k, the others stay, to this fraction of the column's largest value.
COLUMN_TOLERANCE = 1e-10


def _sersic(amplitude, r_e, noise_sigma, seed, eps=0.3, pa=0.5, n=1.5, centre_offset=(0.3, -0.2)):
    random = np.random.default_rng(seed)
    y, x = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float64)
    dx = x - (SHAPE[1] - 1) / 2.0 - centre_offset[0]
    dy = y - (SHAPE[0] - 1) / 2.0 - centre_offset[1]
    x_rot = dx * np.cos(pa) + dy * np.sin(pa)
    y_rot = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.sqrt(x_rot**2 + (y_rot / (1.0 - eps)) ** 2)
    image = amplitude * np.exp(-(2.0 * n - 0.327) * ((radius / r_e) ** (1.0 / n) - 1.0))
    return image + random.normal(0.0, noise_sigma, SHAPE)


# Two bands whose noise differs 40-fold (the case the normalization changes most).
IMAGES = [_sersic(20.0, 14.0, 0.05, seed=1), _sersic(300.0, 11.0, 2.0, seed=2)]
VARIANCES = [np.full(SHAPE, 0.05**2), np.full(SHAPE, 2.0**2)]
_STAR = np.zeros(SHAPE, dtype=bool)
_STAR[15:30, 70:85] = True
MASKS = [_STAR, np.roll(_STAR, 22, axis=0)]
BASE = dict(bands=["g", "r"], reference_band="g", sma0=8.0, maxsma=45.0, debug=True, full_photometry=True)

FAST_SETTINGS = {
    "default": {},
    "nclip0": dict(nclip=0),
    "loose": dict(loose_validity=True),
    "ref": dict(harmonic_combination="ref"),
    "forced": dict(),  # forced photometry on the default fit's own geometry
}
SLOW_SETTINGS = {
    "loose_per_band_count": dict(loose_validity=True, loose_validity_band_normalization="per_band_count"),
    "shared_harmonics": dict(multiband_higher_harmonics="shared"),
    "simultaneous_in_loop": dict(multiband_higher_harmonics="simultaneous_in_loop"),
    "simultaneous_original": dict(multiband_higher_harmonics="simultaneous_original"),
    # A strict threshold, so the lock fires inside these high-S/N mocks (about 5 locked rings).
    "lsb_auto_lock": dict(lsb_auto_lock=True, lsb_auto_lock_integrator="mean", lsb_auto_lock_maxgerr=0.005),
    "central_regularization": dict(use_central_regularization=True, central_reg_strength=10.0),
    "outer_regularization": dict(use_outer_center_regularization=True),
    "decoupled_intercepts": dict(fit_per_band_intens_jointly=False),
    "per_band_sigma_bg": dict(sigma_bg={"g": 0.06, "r": 2.5}),  # the rescaled band's value scales too
    "given_noise": dict(band_noise=[0.05, 2.0]),  # likewise
    "compute_cog": dict(compute_cog=True),
}


def _fit(settings, scale, use_maps, use_masks, template=None):
    """Fit with band ``r`` in units ``scale`` times larger (image x k, map x k**2, given values x k)."""
    extra = dict(settings)
    if isinstance(extra.get("sigma_bg"), dict):
        extra["sigma_bg"] = dict(extra["sigma_bg"], r=extra["sigma_bg"]["r"] * scale)
    if isinstance(extra.get("band_noise"), list):
        extra["band_noise"] = [extra["band_noise"][0], extra["band_noise"][1] * scale]
    config = IsosterConfigMB(**BASE, **extra)
    images = [IMAGES[0], IMAGES[1] * scale]
    variances = [VARIANCES[0], VARIANCES[1] * scale**2] if use_maps else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image_multiband(
            images, MASKS if use_masks else None, config, variance_maps=variances, template_isophotes=template
        )


def _assert_unit_invariant(name, settings, use_maps, use_masks):
    forced = name == "forced"
    reference = _fit(settings, 1.0, use_maps, use_masks)
    template = reference if forced else None
    if forced:
        reference = _fit(settings, 1.0, use_maps, use_masks, template=template)
    if settings.get("lsb_auto_lock"):
        assert reference["lsb_auto_lock_count"] > 0  # the lock must fire for the test to test it
    flux = set(flux_unit_columns(RESCALED, [3, 4], bool(reference["harmonics_shared"])))
    rows = reference["isophotes"]
    columns = sorted(
        {
            c
            for row in rows
            for c, value in row.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    )
    for scale in SCALES:
        rescaled = _fit(settings, scale, use_maps, use_masks, template=template)
        other = rescaled["isophotes"]
        label = f"{name} maps={use_maps} masks={use_masks} k={scale}"
        assert len(other) == len(rows), label
        assert rescaled["band_noise_scales"]["r"] == pytest.approx(scale * reference["band_noise_scales"]["r"])
        assert rescaled["band_noise_scales"]["g"] == reference["band_noise_scales"]["g"]
        for before, after in zip(rows, other):
            for key in ("x0", "y0", "eps", "pa"):
                assert abs(after[key] - before[key]) <= GEOMETRY_TOLERANCE, (label, key, before["sma"])
            assert (after["niter"], after["stop_code"]) == (before["niter"], before["stop_code"]), (
                label,
                before["sma"],
            )
        for column in columns:
            factor = scale if column in flux else 1.0
            expected = np.array([float(row.get(column, np.nan)) * factor for row in rows])
            got = np.array([float(row.get(column, np.nan)) for row in other])
            assert np.array_equal(np.isnan(expected), np.isnan(got)), (label, column)
            finite = np.isfinite(expected)
            if finite.any():
                bound = COLUMN_TOLERANCE * max(np.abs(expected[finite]).max(), 1e-300)
                assert np.abs(got[finite] - expected[finite]).max() <= bound, (label, column)


@pytest.mark.parametrize("use_maps", [False, True], ids=["no maps", "variance maps"])
@pytest.mark.parametrize("name", list(FAST_SETTINGS))
def test_fit_is_independent_of_one_bands_flux_units(name, use_maps):
    _assert_unit_invariant(name, FAST_SETTINGS[name], use_maps, use_masks=name in ("loose", "forced"))


@pytest.mark.slow
@pytest.mark.parametrize("use_maps", [False, True], ids=["no maps", "variance maps"])
@pytest.mark.parametrize("name", list(SLOW_SETTINGS))
def test_fit_is_independent_of_flux_units_in_every_setting(name, use_maps):
    _assert_unit_invariant(name, SLOW_SETTINGS[name], use_maps, use_masks=True)


def test_shared_harmonics_still_normalize_to_one_shape_in_every_band():
    """CLAUDE.md invariant: shared harmonics are raw per band and normalize back to one value.

    The normalization (``-a_n_b / (sma * grad_harmonic_b)``) uses the per-band
    gradient that was scaled back to flux units with the harmonics, so every band
    still gives the same dimensionless shape.
    """
    result = _fit(SLOW_SETTINGS["shared_harmonics"], 1.0, use_maps=False, use_masks=False)
    checked = 0
    for row in result["isophotes"]:
        if row["sma"] <= 0 or row["stop_code"] not in (0, 1, 2):
            continue
        shapes = [-row[f"a4_{b}"] / (row["sma"] * row[f"grad_harmonic_{b}"]) for b in ("g", "r")]
        if all(np.isfinite(shapes)) and abs(shapes[0]) > 0:
            assert shapes[1] == pytest.approx(shapes[0], rel=1e-9)
            checked += 1
    assert checked > 5


def test_pooled_columns_are_in_noise_units_and_band_columns_in_flux_units():
    """``rms`` and ``grad`` are dimensionless: identical whatever the units, unlike in 1.6.0."""
    normalized = [_fit({}, scale, use_maps=False, use_masks=False)["isophotes"] for scale in (1.0, 10.0)]
    legacy = [_fit(dict(band_noise_normalization=False), s, False, False)["isophotes"] for s in (1.0, 10.0)]
    ring = len(normalized[0]) // 2
    assert normalized[1][ring]["rms"] == pytest.approx(normalized[0][ring]["rms"], rel=1e-10)
    assert normalized[1][ring]["grad"] == pytest.approx(normalized[0][ring]["grad"], rel=1e-10)
    assert normalized[1][ring]["intens_r"] == pytest.approx(10.0 * normalized[0][ring]["intens_r"], rel=1e-10)
    assert legacy[1][ring]["rms"] > 2.0 * legacy[0][ring]["rms"]


def test_normalization_off_keeps_the_raw_fit_and_records_nothing():
    result = _fit(dict(band_noise_normalization=False), 1.0, use_maps=True, use_masks=False)
    assert "band_noise_scales" not in result and "band_noise_sources" not in result


# ---------------------------------------------------------------------------
# The noise estimate
# ---------------------------------------------------------------------------


def test_second_differences_follow_the_noise_not_the_galaxy():
    # Pixels two apart pick up four times the curvature of the steep, bright profile
    # that fills this small image: 2.17 for a true noise of 2.
    noise = second_difference_noise(IMAGES[1])
    assert noise == pytest.approx(2.0, rel=0.10)
    # Whole image and subsample agree within the subsample's precision.
    assert second_difference_noise(IMAGES[1], sites=None) == pytest.approx(noise, rel=0.03)


def test_second_differences_scale_exactly_and_skip_nan_pixels():
    image = _sersic(100.0, 20.0, 1.0, seed=4)
    assert second_difference_noise(image * 4.0) == 4.0 * second_difference_noise(image)
    assert second_difference_noise(image * 10.0) == pytest.approx(10.0 * second_difference_noise(image), rel=1e-12)
    blanked = image.copy()
    blanked[:, :50] = np.nan
    assert math.isfinite(second_difference_noise(blanked))
    assert second_difference_noise(blanked) == pytest.approx(1.0, rel=0.10)
    assert math.isnan(second_difference_noise(np.full(SHAPE, np.nan)))


def test_second_differences_read_noise_correlated_by_resampling():
    """A half-pixel bilinear shift in both axes correlates neighbouring pixels (correlation
    0.5, none at two pixels): differences of pixels two apart still read the per-pixel
    noise, where neighbouring pixels would read about 0.58 of it."""
    white = np.random.default_rng(3).normal(0.0, 1.0, (401, 401))
    shifted = 0.5 * (white[:, :-1] + white[:, 1:])
    resampled = 0.5 * (shifted[:-1] + shifted[1:])
    assert second_difference_noise(resampled) == pytest.approx(float(np.std(resampled)), rel=0.03)


def test_variance_map_noise_is_the_root_median_of_the_usable_entries():
    variance = np.full(SHAPE, 4.0)
    variance[:10] = np.nan  # masked or unusable entries are NaN in the driver's stack
    variance[10:20] = 100.0
    assert variance_map_noise(variance) == 2.0
    assert variance_map_noise(variance, sites=None) == 2.0


def test_noise_free_band_falls_back_to_a_scale_that_still_follows_its_units():
    """A noise-free image has no measurable noise; the fallback keeps the fit unit-independent."""
    clean = np.zeros(SHAPE)
    clean[40:70, 40:70] = 5.0  # second differences mostly exactly zero
    assert second_difference_noise(clean) == 0.0
    assert pixel_spread(clean * 3.0) == pytest.approx(3.0 * pixel_spread(clean), rel=1e-12)
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g")
    with pytest.warns(UserWarning, match="could not be measured"):
        noise = estimate_band_noise(np.stack([IMAGES[0], clean]), None, config)
    assert noise.sources == (SOURCE_IMAGE, SOURCE_FALLBACK)
    assert noise.scales[1] == pixel_spread(clean) > 0.0


def test_sources_record_how_each_scale_was_obtained():
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g")
    stack = np.stack(IMAGES)
    assert estimate_band_noise(stack, np.stack(VARIANCES), config).sources == (SOURCE_VARIANCE_MAP,) * 2
    given = IsosterConfigMB(bands=["g", "r"], reference_band="g", band_noise={"r": 3.0, "g": 0.1})
    noise = estimate_band_noise(stack, None, given)
    assert noise.scales == (0.1, 3.0) and noise.sources == (SOURCE_GIVEN,) * 2


def test_given_noise_equal_to_the_map_gives_the_map_fit():
    """``band_noise`` skips the estimate: equal to the map's own scale, the fit is the same."""
    estimated = _fit({}, 1.0, use_maps=True, use_masks=False)
    given = _fit(dict(band_noise=list(estimated["band_noise_scales"].values())), 1.0, True, False)
    assert given["band_noise_sources"] == {"g": SOURCE_GIVEN, "r": SOURCE_GIVEN}
    for before, after in zip(estimated["isophotes"], given["isophotes"]):
        assert (before["eps"], before["x0"], before["intens_r"]) == (after["eps"], after["x0"], after["intens_r"])


# ---------------------------------------------------------------------------
# Configuration and records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        dict(band_noise=[1.0]),
        dict(band_noise={"g": 1.0}),
        dict(band_noise={"g": 1.0, "r": 0.0}),
        dict(band_noise=[1.0, float("nan")]),
        dict(sigma_bg=[1.0, 2.0, 3.0]),
        dict(sigma_bg={"g": 1.0, "r": 1.0, "z": 1.0}),
        dict(sigma_bg=[1.0, float("inf")]),
        dict(sigma_bg=0.0),
        dict(sigma_bg=-1.0),
    ],
)
def test_new_per_band_fields_are_validated_everywhere(bad):
    with pytest.raises(ValidationError):
        IsosterConfigMB(bands=["g", "r"], reference_band="g", **bad)
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g")
    name, value = next(iter(bad.items()))
    with pytest.raises(ValidationError):
        setattr(config, name, value)  # validated on assignment
    with pytest.raises(ValidationError):
        revalidate_config(config.model_copy(update=bad))  # and at the start of a fit


def test_per_band_sigma_bg_forms_resolve_alike():
    bands = dict(bands=["g", "r"], reference_band="g")
    as_dict = IsosterConfigMB(**bands, sigma_bg={"r": 2.0, "g": 0.5})
    as_list = IsosterConfigMB(**bands, sigma_bg=[0.5, 2.0])
    assert as_dict.resolved_sigma_bg() == as_list.resolved_sigma_bg() == {"g": 0.5, "r": 2.0}
    assert IsosterConfigMB(**bands, sigma_bg=0.7).resolved_sigma_bg() == {"g": 0.7, "r": 0.7}
    assert IsosterConfigMB(**bands).resolved_band_noise() is None


def test_a_scalar_sigma_bg_and_equal_per_band_values_give_the_same_fit():
    """Without normalization a list of equal values is the scalar, to rounding."""
    off = dict(band_noise_normalization=False)
    scalar = _fit(dict(off, sigma_bg=1.5), 1.0, use_maps=False, use_masks=False)["isophotes"]
    listed = _fit(dict(off, sigma_bg=[1.5, 1.5]), 1.0, use_maps=False, use_masks=False)["isophotes"]
    for a, b in zip(scalar, listed):
        assert a["niter"] == b["niter"]
        assert b["eps"] == pytest.approx(a["eps"], abs=1e-12)
        assert b["intens_err_g"] == pytest.approx(a["intens_err_g"], rel=1e-12)


def test_single_band_input_takes_its_per_band_sigma_bg():
    config = IsosterConfigMB(bands=["r"], reference_band="r", sma0=8.0, maxsma=30.0, sigma_bg=[2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_image_multiband([IMAGES[1]], None, config)
    assert result["config"].sigma_bg == 2.0


@pytest.mark.parametrize("writer", ["fits", "asdf"])
def test_noise_scales_and_settings_survive_a_round_trip(tmp_path, writer):
    settings = dict(band_noise={"g": 0.05, "r": 2.0}, sigma_bg=[0.06, 2.5])
    result = _fit(settings, 1.0, use_maps=False, use_masks=False)
    if writer == "fits":
        path = tmp_path / "result.fits"
        isophote_results_mb_to_fits(result, path)
        loaded = isophote_results_mb_from_fits(path)
    else:
        pytest.importorskip("asdf")
        path = tmp_path / "result.asdf"
        isophote_results_mb_to_asdf(result, path)
        loaded = isophote_results_mb_from_asdf(path)
    assert loaded["band_noise_scales"] == result["band_noise_scales"] == {"g": 0.05, "r": 2.0}
    assert loaded["band_noise_sources"] == {"g": SOURCE_GIVEN, "r": SOURCE_GIVEN}
    assert loaded["config"].band_noise_normalization is True
    assert loaded["config"].resolved_band_noise() == {"g": 0.05, "r": 2.0}
    assert loaded["config"].resolved_sigma_bg() == {"g": 0.06, "r": 2.5}
    # The result keeps the user's sigma_bg, not the noise-unit values the fitter read.
    assert result["config"].sigma_bg == [0.06, 2.5]
