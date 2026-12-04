"""What ``sigma_bg`` floors (1.6.0, review C20).

Without a variance map a ring's noise is its own scatter, and ``sigma_bg`` bounds how
small that estimate may be: in the convergence test and in every error built from it,
the intensity error included, in single-band and multi-band alike. Before 1.6.0 the
convergence floor was ``sigma_bg / sqrt(N)``, which a per-sample scatter rarely falls
below, and single-band's intensity error was not floored at all.
"""

import numpy as np
import pytest

from isoster import IsosterConfig
from isoster.fitting import extract_forced_photometry, fit_isophote
from isoster.multiband import IsosterConfigMB
from isoster.multiband.fitting_mb import fit_isophote_mb
from isoster.sampling import ring_sample_count

NOISE = 1.0
START = {"x0": 61.0, "y0": 59.5, "eps": 0.2, "pa": 0.2}
FIXED = {"x0": 60.0, "y0": 60.0, "eps": 0.3, "pa": 0.5}


def galaxy(seed=1):
    yy, xx = np.mgrid[:121, :121].astype(float)
    dx, dy = xx - 60.0, yy - 60.0
    radius = np.hypot(dx * np.cos(0.5) + dy * np.sin(0.5), (-dx * np.sin(0.5) + dy * np.cos(0.5)) / 0.7)
    return 100.0 * np.exp(-radius / 10.0) + np.random.default_rng(seed).normal(0.0, NOISE, radius.shape)


def test_the_convergence_floor_acts_at_the_noise_level():
    """Interpolated samples scatter less than the pixel noise; sigma_bg = that noise now counts."""
    image = galaxy()
    free = fit_isophote(image, None, 10.0, START, IsosterConfig())
    floored = fit_isophote(image, None, 10.0, START, IsosterConfig(sigma_bg=NOISE))
    assert free["rms"] < NOISE
    assert floored["niter"] < free["niter"]


def fixed(**settings):
    return IsosterConfig(fix_center=True, fix_eps=True, fix_pa=True, nclip=0, **settings)


@pytest.mark.parametrize("integrator", ["mean", "median"])
def test_intensity_error_takes_the_floor_without_a_variance_map(integrator):
    image = galaxy()
    plain = fit_isophote(image, None, 20.0, FIXED, fixed(integrator=integrator, debug=True))
    sigma_bg = 3.0 * plain["rms"]
    floored = fit_isophote(image, None, 20.0, FIXED, fixed(integrator=integrator, sigma_bg=sigma_bg))
    assert floored["intens"] == plain["intens"]
    assert floored["intens_err"] == pytest.approx(3.0 * plain["intens_err"], rel=1e-12)
    # A sigma_bg below the scatter changes nothing: a floor, not a rescale.
    low = fit_isophote(image, None, 20.0, FIXED, fixed(integrator=integrator, sigma_bg=0.1 * plain["rms"]))
    assert low["intens_err"] == plain["intens_err"]

    forced = extract_forced_photometry(
        image, None, 60.0, 60.0, 20.0, 0.3, 0.5, integrator=integrator, nclip=0, config=fixed(sigma_bg=1e3)
    )
    assert forced["intens_err"] == pytest.approx(
        1e3 / np.sqrt(ring_sample_count(20.0)) * (np.sqrt(np.pi / 2) if integrator == "median" else 1.0)
    )


def test_a_variance_map_is_not_floored():
    image = galaxy()
    variance = np.full(image.shape, NOISE**2)
    plain = fit_isophote(image, None, 20.0, FIXED, fixed(), variance_map=variance)
    floored = fit_isophote(image, None, 20.0, FIXED, fixed(sigma_bg=30.0), variance_map=variance)
    assert floored["intens_err"] == plain["intens_err"]


def test_multiband_ring_statistics_take_the_same_floor():
    """Decoupled per-band intensities (a ring statistic) are floored like single-band's."""
    images = [galaxy(1), 0.5 * galaxy(2)]
    base = dict(
        bands=["g", "r"],
        reference_band="g",
        fit_per_band_intens_jointly=False,
        **{k: True for k in ("fix_center", "fix_eps", "fix_pa")},
    )
    plain = fit_isophote_mb(images, None, 20.0, FIXED, IsosterConfigMB(**base))
    floored = fit_isophote_mb(images, None, 20.0, FIXED, IsosterConfigMB(sigma_bg=1e3, **base))
    for band in ("g", "r"):
        assert plain[f"intens_err_{band}"] < 1.0
        assert floored[f"intens_err_{band}"] == pytest.approx(1e3 / np.sqrt(floored[f"n_valid_{band}"]), rel=1e-12)
