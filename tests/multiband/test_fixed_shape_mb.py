"""Multi-band rings with the shape fully fixed equal single-band fits per band (1.6.0, decision 4).

With centre, ellipticity and PA all fixed (by the user or the LSB lock) each band reports
what a single-band fit of that band reports on the same ellipse: its own clipping and the
average of its clipped samples. The joint solve's first iteration, kept as the best, let a
bright band's harmonics leak into a faint band (review C4: 1671 against 3.71).
"""

import warnings

import numpy as np
import pytest
from scipy.special import gammaincinv

from isoster import IsosterConfig, fit_image
from isoster.fitting import fit_isophote
from isoster.multiband import IsosterConfigMB, fit_image_multiband

SHAPE = (201, 201)
CENTRE = 100.0
SCALES = (1e-3, 1.0, 1e3)
BANDS = ["g", "r", "i"]


def sersic(n=1.5, eps=0.4, pa=0.6, r_e=20.0):
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]].astype(float)
    dx, dy = xx - CENTRE, yy - CENTRE
    x_rot = dx * np.cos(pa) + dy * np.sin(pa)
    y_rot = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.hypot(x_rot, y_rot / (1.0 - eps))
    return 50.0 * np.exp(-gammaincinv(2 * n, 0.5) * ((radius / r_e) ** (1.0 / n) - 1.0))


def band_images(seed=21):
    truth = sersic()
    rng = np.random.default_rng(seed)
    return [scale * truth + rng.normal(0.0, 0.5 * scale, SHAPE) for scale in SCALES]


# A deliberately wrong ellipse (truth eps 0.4, PA 0.6), so the rings carry harmonics.
FIXED = dict(x0=CENTRE, y0=CENTRE, eps=0.3, pa=0.5, sma0=10.0, maxsma=80.0, fix_center=True, fix_eps=True, fix_pa=True)


@pytest.mark.parametrize("with_variance", [False, True])
def test_fixed_shape_bands_equal_single_band_fits(with_variance):
    images = band_images()
    variances = [np.full(SHAPE, (0.5 * scale) ** 2) for scale in SCALES] if with_variance else None
    joint = fit_image_multiband(
        images, None, IsosterConfigMB(bands=BANDS, reference_band="g", **FIXED), variance_maps=variances
    )
    for b_idx, (band, image) in enumerate(zip(BANDS, images)):
        single = fit_image(image, None, IsosterConfig(**FIXED), variance_map=variances[b_idx] if variances else None)
        assert len(single["isophotes"]) == len(joint["isophotes"])
        for row, ring in zip(joint["isophotes"], single["isophotes"]):
            assert row["sma"] == pytest.approx(ring["sma"], abs=1e-12)
            assert row[f"intens_{band}"] == pytest.approx(ring["intens"], rel=1e-9, abs=1e-12 * SCALES[b_idx]), (
                band,
                row["sma"],
            )
            if row["sma"] > 0:
                assert row[f"intens_err_{band}"] == pytest.approx(ring["intens_err"], rel=1e-9)
                assert row[f"usable_fraction_{band}"] == pytest.approx(ring["usable_fraction"])


def test_lsb_locked_rings_equal_single_band_fits_on_the_same_ellipse():
    """Rings frozen by the LSB lock are fixed-shape rings too (compact galaxy, heavy noise)."""
    truth = sersic(eps=0.25, pa=0.4, r_e=10.0)
    rng = np.random.default_rng(2026)
    images = [scale * (truth + rng.normal(0.0, 2.0, SHAPE)) for scale in (1.0, 0.5, 300.0)]
    config = IsosterConfigMB(
        bands=BANDS,
        reference_band="g",
        x0=CENTRE,
        y0=CENTRE,
        sma0=5.0,
        maxsma=80.0,
        astep=0.15,
        lsb_auto_lock=True,
        lsb_auto_lock_integrator="mean",
        lsb_auto_lock_maxgerr=0.2,
        lsb_auto_lock_debounce=2,
        sampling_interpolation="bilinear",  # what a standalone fit_isophote reads with
    )
    result = fit_image_multiband(images, None, config)
    frozen = [row for row in result["isophotes"] if row.get("lsb_locked") and not row.get("lsb_auto_lock_anchor")]
    assert frozen, "the lock did not commit on this mock"
    single_config = IsosterConfig(fix_center=True, fix_eps=True, fix_pa=True)
    for row in frozen:
        geometry = {key: row[key] for key in ("x0", "y0", "eps", "pa")}
        for band, image in zip(BANDS, images):
            ring = fit_isophote(image, None, row["sma"], geometry, single_config)
            assert row[f"intens_{band}"] == pytest.approx(ring["intens"], rel=1e-9), (band, row["sma"])


def test_amplitude_solve_warns_on_very_different_fluxes():
    """The amplitude solve warns when the numbers it reads differ by more than 30 between bands.

    These bands differ only in flux units (signal and noise scaled alike), so in each
    band's noise units (1.7.0, ``band_noise_normalization``) they are the same and the
    solve does not warn; on raw units it does.
    """
    images = band_images()
    base = dict(bands=BANDS, reference_band="g", x0=CENTRE, y0=CENTRE, sma0=10.0, maxsma=20.0)
    raw = dict(base, band_noise_normalization=False)
    with pytest.warns(UserWarning, match="geometry_parameterized_solve=False"):
        fit_image_multiband(images, None, IsosterConfigMB(geometry_parameterized_solve=False, **raw))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fit_image_multiband(images, None, IsosterConfigMB(**raw))  # the default solve: no warning
        fit_image_multiband(images, None, IsosterConfigMB(geometry_parameterized_solve=False, **base))
        similar = [images[1], 2.0 * images[1], 0.5 * images[1]]
        fit_image_multiband(similar, None, IsosterConfigMB(geometry_parameterized_solve=False, **raw))
