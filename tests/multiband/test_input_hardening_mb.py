"""Multi-band input and config hardening of 1.6.0 (pre-drafting review C5-C17, C20, D13).

The multi-band side of ``tests/unit/test_input_hardening.py``. Each test fails on 1.5.3.
"""

import sys
import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from isoster import IsosterConfig, fit_image
from isoster.multiband import IsosterConfigMB, fit_image_multiband, fitting_mb, sampling_mb
from isoster.multiband.cog_mb import compute_cog_mb
from isoster.multiband.numba_kernels_mb import NUMBA_AVAILABLE
from isoster.multiband.plotting_mb import plot_qa_summary_mb
from isoster.multiband.utils_mb import isophote_results_mb_from_fits, isophote_results_mb_to_fits

BANDS = ["g", "r", "i"]
SIZE = 101


def _band(scale, seed, sky=0.0, noise=0.02):
    """Exponential galaxy (eps 0.3, pa 0.5) centred near (50, 50), with noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    dx, dy = x - 50.3, y - 49.6
    major = dx * np.cos(0.5) + dy * np.sin(0.5)
    minor = -dx * np.sin(0.5) + dy * np.cos(0.5)
    image = scale * 50.0 * np.exp(-np.hypot(major, minor / 0.7) / 9.0) + sky
    return image + rng.normal(scale=noise * scale, size=image.shape)


def _images(**kwargs):
    return [_band(scale, seed, **kwargs) for seed, scale in enumerate((1.0, 1.5, 2.0))]


def _config(**overrides):
    geometry = {"x0": 50.0, "y0": 50.0, "eps": 0.2, "pa": 0.4, "sma0": 6.0, "maxsma": 35.0}
    return IsosterConfigMB(**{"bands": BANDS, "reference_band": "r", **geometry, **overrides})


def _fit(images, masks=None, template=None, **overrides):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image_multiband(images, masks=masks, config=_config(**overrides), template_isophotes=template)


def _rings(images, masks=None, **overrides):
    return _fit(images, masks, **overrides)["isophotes"]


@pytest.mark.parametrize(
    "update, match",
    [
        ({"maxsma": float("inf")}, "finite"),
        ({"reference_band": "z"}, "reference_band"),
        ({"sclip_hihg": 1.0}, "sclip_hihg"),
    ],
)
def test_a_config_changed_by_model_copy_is_validated_when_the_fit_starts(update, match):
    """model_copy(update=...) skips validation; the multi-band fit validates the config again (U7)."""
    config = _config().model_copy(update=update)
    with pytest.raises(ValidationError, match=match):
        fit_image_multiband(_images(), config=config)


def _assert_same_rings(got, expected):
    assert len(got) == len(expected) > 5
    for new, old in zip(got, expected):
        assert new.keys() == old.keys()
        for key in old:
            assert np.array_equal(np.asarray(new[key]), np.asarray(old[key]), equal_nan=True), (old["sma"], key)


# --- the images -----------------------------------------------------------


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="compares the compiled read with the NumPy read")
@pytest.mark.parametrize("interpolation", ["bilinear", "cubic"])
def test_infinite_pixels_are_bad_pixels_on_both_read_paths(monkeypatch, interpolation):
    """The compiled read tested only isnan, so ±inf pixels were samples there (C5)."""
    images = _images()
    images[0][50, 70], images[1][50, 30] = np.inf, -np.inf
    with_nan = [image.copy() for image in images]
    with_nan[0][50, 70] = with_nan[1][50, 30] = np.nan
    # As in test_speed_mb: the compiled iterations agree with the NumPy ones to
    # rounding only, so they are left out and the two ring reads compared bit for bit.
    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", None)
    monkeypatch.setattr(fitting_mb, "harmonic_deviations", None)
    compiled = _rings(images, sampling_interpolation=interpolation)
    _assert_same_rings(compiled, _rings(with_nan, sampling_interpolation=interpolation))
    monkeypatch.setattr(sampling_mb, "read_ring_stack", None)
    _assert_same_rings(compiled, _rings(images, sampling_interpolation=interpolation))
    assert np.isinf(images[0][50, 70]), "the caller's image was changed"


def test_integer_images_are_fitted_as_float64():
    """Single band read off-image samples of an integer image as 0 (C8).

    Multi-band already stacked its bands as float64 in 1.5.3; this keeps it so.
    """
    counts = [np.round(image * 100.0).astype(np.int32) for image in _images(sky=3.0)]
    settings = dict(maxsma=70.0, sampling_interpolation="bilinear")
    _assert_same_rings(_rings(counts, **settings), _rings([c.astype(np.float64) for c in counts], **settings))


def test_a_list_image_is_read_as_an_array():
    images = _images()
    _assert_same_rings(_rings([image.tolist() for image in images]), _rings(images))


def test_an_image_that_is_not_2d_is_refused():
    images = _images()
    images[1] = np.stack([images[1], images[1]])
    with pytest.raises(ValueError, match="2-D"):
        fit_image_multiband(images, config=_config())


# --- the masks ------------------------------------------------------------


def _hole(rows, cols):
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[rows, cols] = True
    return mask


def test_masked_arrays_bring_their_masks():
    """The mask of a NumPy masked array was ignored (C13)."""
    images = _images()
    own, extra = _hole(slice(40, 46), slice(60, 75)), _hole(slice(55, 60), slice(30, 40))
    expected = _rings(images, masks=[own | extra, own, own])
    masked = [np.ma.masked_array(images[0], mask=extra), images[1], images[2]]
    _assert_same_rings(_rings(masked, masks=own), expected)


def test_any_nonzero_float_mask_value_is_bad():
    """A float mask of 0.3 used to count as a good pixel (C20)."""
    images = _images()
    mask = _hole(slice(40, 46), slice(60, 75))
    _assert_same_rings(_rings(images, masks=mask * 0.3), _rings(images, masks=mask))


# --- the configuration ----------------------------------------------------


@pytest.mark.parametrize("field", ["x0", "y0", "pa", "maxsma"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_geometry_and_radii_are_refused(field, value):
    with pytest.raises(ValidationError):
        IsosterConfigMB(bands=BANDS, reference_band="r", **{field: value})


def test_an_unknown_field_is_refused():
    with pytest.raises(ValidationError, match="loose_validty"):
        IsosterConfigMB(bands=BANDS, reference_band="r", loose_validty=True)


def test_assignment_is_validated():
    config = _config()
    with pytest.raises(ValidationError):
        config.reference_band = "z"
    with pytest.raises(ValidationError):
        config.maxsma = np.inf


# --- rings that are not measurements --------------------------------------


def test_a_ring_whose_harmonic_solve_failed_is_not_converged(monkeypatch):
    """The singular joint solve returns zero harmonics, which looked converged (C14)."""

    def singular(angles, intens_per_band, band_weights_arr, *args, **kwargs):
        coeffs = np.zeros(len(intens_per_band) + 4)
        coeffs[: len(intens_per_band)] = np.mean(intens_per_band, axis=1)
        return coeffs, None, False

    monkeypatch.setattr(fitting_mb, "joint_ring_iteration", None)
    monkeypatch.setattr(fitting_mb, "fit_first_and_second_harmonics_joint", singular)
    ring = fitting_mb.fit_isophote_mb(_images(), None, 15.0, {"x0": 50.0, "y0": 50.0, "eps": 0.2, "pa": 0.4}, _config())
    assert ring["stop_code"] == 3


def test_parameter_errors_do_not_depend_on_the_flux_unit():
    """The 1e-10 gradient floor zeroed the errors in small flux units (C7)."""
    n_bands = 2
    covariance = np.diag([0.01, 0.01, 0.004, 0.003, 0.002, 0.005])
    arguments = dict(n_bands=n_bands, sma=20.0, eps=0.3, pa=0.5, gradient_error=None)
    coeffs = np.array([10.0, 12.0, 0.01, 0.02, 0.03, 0.01])
    expected = fitting_mb._compute_parameter_errors_from_joint(coeffs, covariance, gradient=-0.8, **arguments)
    scale = 1e-14
    got = fitting_mb._compute_parameter_errors_from_joint(
        coeffs * scale, covariance * scale**2, gradient=-0.8 * scale, **arguments
    )
    assert all(value > 0 for value in expected)
    np.testing.assert_allclose(got, expected, rtol=1e-9)


# --- forced photometry ----------------------------------------------------


@pytest.fixture(scope="module")
def forced_shared():
    """Forced photometry under a config that asks for shared harmonics (ignored in forced mode)."""
    images = _images()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        template = fit_image(images[1], None, IsosterConfig(x0=50.0, y0=50.0, eps=0.2, pa=0.4, sma0=6.0, maxsma=35.0))
    return _fit(images, template=template, multiband_higher_harmonics="shared")


def test_forced_rows_carry_ndata_and_nflag_without_debug(forced_shared):
    """Only debug=True wrote ndata and nflag on forced rows, unlike free fits (C20)."""
    rows = [row for row in forced_shared["isophotes"] if row["sma"] > 0]
    assert rows and all("ndata" in row and "nflag" in row for row in rows)
    assert all(row["ndata"] > 0 for row in rows)


def _wedge_ring_image():
    """Round galaxy, and a mask that leaves the sma = 20 ring only a thin wedge (3 samples)."""
    size = 101
    centre = (size - 1) / 2.0
    yy, xx = np.mgrid[:size, :size].astype(float)
    image = 100.0 * np.exp(-np.hypot(xx - centre, yy - centre) / 8.0)
    image += np.random.default_rng(0).normal(0.0, 0.5, image.shape)
    radius = np.hypot(xx - centre, yy - centre)
    angle = np.arctan2(yy - centre, xx - centre)
    mask = ~((np.abs(angle) < 0.06) & (radius > 15)) & (radius > 12)
    template = [{"sma": sma, "x0": centre, "y0": centre, "eps": 0.0, "pa": 0.0} for sma in (5.0, 10.0, 20.0)]
    return image, mask, template


def _forced_rows(images, masks, template, **overrides):
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g", compute_deviations=True, **overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image_multiband(images, masks, config, template_isophotes=template)["isophotes"]


def test_a_forced_ring_with_too_few_samples_is_stop_code_3_like_single_band():
    """Multi-band forced rows had no 6-sample minimum: 3 samples gave stop 0, valid, a3 0.0 (U7)."""
    image, mask, template = _wedge_ring_image()
    rows = _forced_rows([image, 2.0 * image], mask, template)
    single = fit_image(image, mask, IsosterConfig(compute_deviations=True), template=template)["isophotes"]
    short, single_short = rows[-1], single[-1]
    assert short["n_valid_g"] == short["n_valid_r"] == 3
    assert short["stop_code"] == single_short["stop_code"] == 3
    assert short["valid"] is single_short["valid"] is False
    assert short["intens_g"] == pytest.approx(single_short["intens"], rel=1e-12)
    assert short["intens_r"] == pytest.approx(2.0 * single_short["intens"], rel=1e-12)
    for band in ("g", "r"):
        assert np.isnan(short[f"a3_{band}"]) and np.isnan(short[f"b4_err_{band}"])
    for row in rows[:2]:
        assert row["stop_code"] == 0 and row["valid"] is True and np.isfinite(row["a3_g"])


def test_a_forced_band_with_too_few_samples_is_dropped_when_the_others_are_measured():
    """Loose validity: only g falls short; g is dropped as a free fit drops a band, r stays measured."""
    image, mask, template = _wedge_ring_image()
    rows = _forced_rows([image, 2.0 * image], [mask, np.zeros_like(mask)], template, loose_validity=True)
    short = rows[-1]
    assert short["n_valid_g"] == 3 and short["n_valid_r"] > 100
    assert short["stop_code"] == 0 and short["valid"] is True
    assert np.isnan(short["intens_g"]) and np.isnan(short["intens_err_g"]) and np.isnan(short["a3_g"])
    assert short["usable_fraction_g"] == pytest.approx(3 / 125)
    assert np.isfinite(short["intens_r"]) and np.isfinite(short["a3_r"])


def test_forced_harmonics_shared_survives_a_fits_round_trip(forced_shared, tmp_path):
    """Reloading rebuilt the flag from the config as True, so the QA plot normalized twice (C11)."""
    assert forced_shared["harmonics_shared"] is False
    isophote_results_mb_to_fits(forced_shared, tmp_path / "forced.fits")
    assert isophote_results_mb_from_fits(tmp_path / "forced.fits")["harmonics_shared"] is False


def test_forced_harmonics_shared_survives_an_asdf_round_trip(forced_shared, tmp_path):
    pytest.importorskip("asdf", reason="ASDF is an optional dependency")
    from isoster.multiband.utils_mb import isophote_results_mb_from_asdf, isophote_results_mb_to_asdf

    isophote_results_mb_to_asdf(forced_shared, tmp_path / "forced.asdf")
    assert isophote_results_mb_from_asdf(tmp_path / "forced.asdf")["harmonics_shared"] is False


# --- loose validity -------------------------------------------------------


def test_reference_band_dropped_mid_ring_still_reports_per_band_counts(monkeypatch):
    """The ref-mode early return skipped the n_valid_<b> stamp (C20).

    The reference band loses its samples on the second iteration of a ring, after
    the first one has set the best row: the path that returns that row early.
    """
    original = fitting_mb._per_band_sigma_clip_loose
    calls = []

    def drop_reference_on_second_call(phi, intens, variances, *args):
        # Only the fit's own clipping counts; since 1.6.0 the gradient clips its rings too.
        if sys._getframe(1).f_code.co_name != "fit_isophote_mb":
            return original(phi, intens, variances, *args)
        calls.append(1)
        phi, intens, variances, clipped = original(phi, intens, variances, *args)
        if len(calls) == 2:
            reference = BANDS.index("r")
            phi, intens = list(phi), list(intens)
            phi[reference], intens[reference] = phi[reference][:0], intens[reference][:0]
            if variances is not None:
                variances = list(variances)
                variances[reference] = variances[reference][:0]
        return phi, intens, variances, clipped

    monkeypatch.setattr(fitting_mb, "loose_ring_samples", None)
    monkeypatch.setattr(fitting_mb, "_per_band_sigma_clip_loose", drop_reference_on_second_call)
    config = _config(loose_validity=True, harmonic_combination="ref")
    ring = fitting_mb.fit_isophote_mb(_images(), None, 15.0, {"x0": 50.0, "y0": 50.0, "eps": 0.2, "pa": 0.4}, config)
    assert ring["stop_code"] == 3 and ring["niter"] >= 1, "the early return was not reached"
    assert all(f"n_valid_{band}" in ring for band in BANDS)


# --- curve of growth and plots --------------------------------------------


def test_curve_of_growth_bridges_an_unmeasured_inner_ring():
    """One NaN ring made every later cog value of that band NaN (C17)."""
    smas = [0.0, 2.0, 4.0, 6.0, 8.0]
    intens_g = [np.nan, 9.0, np.nan, 5.0, 4.0]
    rows = [
        {"sma": s, "eps": 0.2, "pa": 0.4, "x0": 0.0, "y0": 0.0, "stop_code": 0, "intens_g": g, "intens_r": 2.0}
        for s, g in zip(smas, intens_g)
    ]
    cog = compute_cog_mb(rows, bands=["g", "r"])
    assert np.isfinite(cog["cog_g"]).all()
    assert cog["flag_cog_interpolated_g"].tolist() == [True, False, True, False, False]
    assert not cog["flag_cog_interpolated_r"].any()
    for row, value in zip(rows, [9.0, 9.0, 7.0, 5.0, 4.0]):
        row["intens_g"] = value
    np.testing.assert_allclose(cog["cog_g"], compute_cog_mb(rows, bands=["g", "r"])["cog_g"])


def test_qa_plot_refuses_a_zeropoint_without_a_pixel_scale():
    """Surface brightness needs both, passed separately (D13)."""
    result = {"isophotes": [], "bands": BANDS}
    with pytest.raises(ValueError, match="together"):
        plot_qa_summary_mb(result, _images(), sb_zeropoint=27.0)
    with pytest.raises(ValueError, match="together"):
        plot_qa_summary_mb(result, _images(), pixel_scale_arcsec=0.168)
