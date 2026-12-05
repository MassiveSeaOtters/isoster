"""Small items of the final 1.6.0 review (U7, item 5). Each test fails on b0d815f.

CLI with an empty YAML file, a saved configuration that no longer validates, boolean
images, the clip count on forced rows, the multi-band central row's aperture columns,
and a one-band multi-band config with the median LSB lock.
"""

import sys
import warnings

import numpy as np
import pytest
from astropy.io import fits

from isoster import IsosterConfig, fit_image, isophote_results_from_fits, isophote_results_to_fits
from isoster.cli import main as cli_main
from isoster.multiband import IsosterConfigMB, fit_image_multiband

SIZE = 81
CENTRE = (SIZE - 1) / 2.0


def _galaxy(seed=1):
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(float)
    image = 100.0 * np.exp(-np.hypot(xx - CENTRE, (yy - CENTRE) / 0.7) / 8.0)
    return image + np.random.default_rng(seed).normal(0.0, 0.5, image.shape)


def _fit(image, config, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image(image, kwargs.pop("mask", None), config, **kwargs)


def test_cli_accepts_an_empty_yaml_file_with_overrides(tmp_path, monkeypatch):
    """An empty file loads as None: '--x0' then raised TypeError (item assignment on None)."""
    image_path, config_path, output_path = tmp_path / "image.fits", tmp_path / "empty.yaml", tmp_path / "out.csv"
    fits.writeto(image_path, _galaxy())
    config_path.write_text("", encoding="utf-8")
    argv = ["isoster", str(image_path), "--config", str(config_path), "--output", str(output_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--x0", str(CENTRE), "--sma0", "6"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cli_main()
    assert output_path.exists()


def test_a_saved_configuration_that_no_longer_validates_is_a_warning(tmp_path):
    """It was only logged, so result['config'] came back None without a word."""
    result = _fit(_galaxy(), IsosterConfig(sma0=6.0, maxsma=30.0))
    path = tmp_path / "old.fits"
    isophote_results_to_fits(result, str(path))
    with fits.open(path, mode="update") as hdul:
        params = list(hdul["CONFIG"].data["PARAM"])
        hdul["CONFIG"].data["VALUE"][params.index("harmonic_orders")] = "[3, 4, 4]"
    with pytest.warns(UserWarning, match=r"(?s)does not validate.*duplicates"):
        loaded = isophote_results_from_fits(str(path))
    assert loaded["config"] is None and len(loaded["isophotes"]) == len(result["isophotes"])


def test_a_boolean_image_is_refused_with_a_clear_error():
    image = _galaxy() > 10.0
    with pytest.raises(TypeError, match="boolean array, which is a mask"):
        fit_image(image, None, IsosterConfig(sma0=6.0, maxsma=30.0))
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g", sma0=6.0, maxsma=30.0)
    with pytest.raises(TypeError, match=r"images\[1\] is a boolean array"):
        fit_image_multiband([_galaxy(), image], None, config)


def test_forced_rows_count_the_clipped_samples_in_nflag():
    """Debug nflag was always 0 on forced rows; a free fit counts the samples clipping removed."""
    image = _galaxy()
    image[20:23, 50:53] += 300.0
    config = IsosterConfig(sma0=6.0, maxsma=30.0, nclip=3, debug=True)
    free = _fit(image, config)
    forced = _fit(image, config, template=free)
    rings = [(a, b) for a, b in zip(free["isophotes"], forced["isophotes"]) if a["sma"] > 0]
    assert any(free_row["nflag"] > 0 for free_row, _ in rings)
    for free_row, forced_row in rings:
        assert forced_row["ndata"] == free_row["ndata"]
        assert forced_row["nflag"] == free_row["nflag"]


def test_the_multiband_central_row_carries_the_per_band_aperture_columns():
    """The ring rows had tflux_e_<b> ... npix_c_<b> and the central row did not (masked FITS cells)."""
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g", sma0=6.0, maxsma=30.0, full_photometry=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = fit_image_multiband([_galaxy(1), 2.0 * _galaxy(2)], None, config)["isophotes"]
    central = [row for row in rows if row["sma"] == 0.0][0]
    ring = [row for row in rows if row["sma"] > 3.0][0]
    for band in ("g", "r"):
        assert np.isfinite(ring[f"tflux_e_{band}"])
        assert np.isnan(central[f"tflux_e_{band}"]) and np.isnan(central[f"tflux_c_{band}"])
        assert central[f"npix_e_{band}"] == central[f"npix_c_{band}"] == 0
    assert set(central) >= set(ring) - {"grad", "grad_error", "grad_r_error"}


def test_one_band_with_the_median_lsb_lock_is_fitted_by_single_band_isoster():
    """One band never runs the joint solve, so the median lock is legal (it was refused)."""
    config = IsosterConfigMB(bands=["g"], reference_band="g", sma0=6.0, maxsma=30.0, lsb_auto_lock=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_image_multiband([_galaxy()], None, config)
    assert result["config"].lsb_auto_lock_integrator == "median" and len(result["isophotes"]) > 10
    with pytest.raises(ValueError, match="needs fit_per_band_intens_jointly=False"):
        IsosterConfigMB(bands=["g", "r"], reference_band="g", lsb_auto_lock=True)
