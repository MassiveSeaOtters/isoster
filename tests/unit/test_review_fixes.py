"""Regression tests for the defects found in the pre-paper review (1.2.4)."""

import numpy as np
import pytest

import isoster
from isoster.cog import compute_cog
from isoster.config import IsosterConfig
from isoster.fitting import compute_aperture_photometry
from isoster.sampling import extract_isophote_data


def _galaxy(noise=0.0, seed=1, n=201, eps=0.3, pa=0.6, scale=15.0):
    y, x = np.mgrid[:n, :n].astype(float)
    dx, dy = x - n // 2, y - n // 2
    xr = dx * np.cos(pa) + dy * np.sin(pa)
    yr = -dx * np.sin(pa) + dy * np.cos(pa)
    image = 1000.0 * np.exp(-np.hypot(xr, yr / (1 - eps)) / scale)
    return image + np.random.default_rng(seed).normal(0, noise, image.shape) if noise else image


@pytest.fixture(scope="module")
def noisy_fit():
    image = _galaxy(noise=20.0, seed=0)
    config = IsosterConfig(x0=100, y0=100, sma0=10, maxsma=95, sampling_cubic_min_snr=30.0, use_lazy_gradient=False)
    return image, config, isoster.fit_image(image, None, config)


def test_harmonics_belong_to_the_reported_ellipse(noisy_fit):
    """Forced photometry on a fit's own ellipses must measure the harmonics the fit stored.

    The fixture turns the lazy gradient off: a reused gradient differs from the fresh one
    forced mode measures.
    """
    image, config, free = noisy_fit
    forced = isoster.fit_image(image, None, config, template=free)
    compared = 0
    for a, b in zip(free["isophotes"], forced["isophotes"]):
        if a["sma"] > 0 and a["a4"] != 0.0 and np.isfinite(b["a4"]):
            compared += 1
            assert a["a4"] == pytest.approx(b["a4"], rel=1e-6, abs=1e-9), a["sma"]
            assert a["b3"] == pytest.approx(b["b3"], rel=1e-6, abs=1e-9), a["sma"]
    assert compared > 10


def test_forced_rows_record_the_harmonic_basis(noisy_fit):
    image, config, free = noisy_fit
    forced = isoster.fit_image(image, None, config, template=free)
    assert all("use_eccentric_anomaly" in iso for iso in forced["isophotes"] if iso["sma"] > 0)


def test_template_file_keeps_the_kernel_switch_radius(noisy_fit, tmp_path):
    image, config, free = noisy_fit
    assert free["sampling_switch_sma"] is not None
    path = tmp_path / "template.fits"
    isoster.isophote_results_to_fits(free, str(path))
    forced = isoster.fit_image(image, None, config, template=str(path))
    assert forced["sampling_switch_sma"] == pytest.approx(free["sampling_switch_sma"])


def test_cog_survives_an_unmeasured_central_pixel():
    rings = [dict(sma=s, eps=0.2, pa=0.0, x0=50.0, y0=50.0, intens=10.0) for s in (0.0, 2.0, 4.0)]
    expected = compute_cog(rings)["cog"]
    rings[0]["intens"] = np.nan
    np.testing.assert_allclose(compute_cog(rings)["cog"], expected)
    assert expected[-1] == pytest.approx(10.0 * np.pi * 16 * 0.8)


def test_cog_does_not_count_area_twice_after_a_shrunken_ring():
    rings = [dict(sma=s, eps=e, pa=0.0, x0=50.0, y0=50.0, intens=1.0) for s, e in ((10, 0.0), (10.5, 0.3), (11, 0.0))]
    assert compute_cog(rings)["cog"][-1] == pytest.approx(np.pi * 11**2)


def test_aperture_fluxes_do_not_depend_on_the_mask_type():
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    mask[95:99, 104:109] = True
    expected = compute_aperture_photometry(image, mask, 100, 100, 20, 0.3, 0.6)
    for dtype in (np.uint8, np.int64, float):
        assert compute_aperture_photometry(image, mask.astype(dtype), 100, 100, 20, 0.3, 0.6) == expected


def test_infinite_pixel_is_dropped_from_a_bilinear_ring():
    image = _galaxy()
    image[100, 112] = np.inf
    data = extract_isophote_data(image, None, 100, 100, 12.0, 0.0, 0.0, interpolation_order=1)
    assert np.all(np.isfinite(data.intens)) and len(data.intens) > 0


def test_nan_central_pixel_is_not_a_measurement():
    image = _galaxy()
    image[100, 100] = np.nan
    centre = isoster.fit_image(image, None, IsosterConfig(x0=100, y0=100, sma0=10, maxsma=30))["isophotes"][0]
    assert centre["sma"] == 0 and not centre["valid"] and centre["stop_code"] == -1
