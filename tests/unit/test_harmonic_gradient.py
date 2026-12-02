"""The gradient that normalizes a_n and b_n.

Stored harmonics are raw ring amplitudes divided by ``sma * |dI/da|``. Up to 1.3.0 the
``dI/da`` was the fit's own one-sided gradient, which is too shallow on a profile that
flattens outward, so the harmonics came out too large (13 % at the effective radius of a
de Vaucouleurs profile). ``compute_harmonic_gradient`` is a centred difference measured
on the reported ellipse; these tests pin it against known answers.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.utils.sersic_model import (  # noqa: E402
    create_sersic_image_with_harmonics,
    integrated_harmonic_truth,
)
from isoster import fit_image  # noqa: E402
from isoster.config import IsosterConfig  # noqa: E402
from isoster.fitting import compute_harmonic_gradient, fit_isophote  # noqa: E402

SIZE = 401
CENTER = 200.0
EPS = 0.3
PA = 0.5
PLANTED_B4 = 0.02


def elliptical_radius(size=SIZE, eps=EPS, pa=PA):
    yy, xx = np.mgrid[:size, :size]
    dx, dy = xx - CENTER, yy - CENTER
    x_rot = dx * np.cos(pa) + dy * np.sin(pa)
    y_rot = -dx * np.sin(pa) + dy * np.cos(pa)
    return np.sqrt(x_rot**2 + (y_rot / (1.0 - eps)) ** 2)


def gradient_config(**overrides):
    config = {"astep": 0.1, "linear_growth": False, "integrator": "mean", "use_eccentric_anomaly": False}
    config.update(overrides)
    return config


def geometry(sma):
    return {"x0": CENTER, "y0": CENTER, "sma": sma, "eps": EPS, "pa": PA}


def planted_mock(sersic_index=4.0):
    return create_sersic_image_with_harmonics(
        sersic_index, 40.0, 1000.0, EPS, PA, (SIZE, SIZE), {(4, "cos"): PLANTED_B4}, center=(CENTER, CENTER)
    )


def fit_config(**overrides):
    settings = dict(
        x0=CENTER, y0=CENTER, eps=EPS, pa=PA, sma0=20.0, minsma=3.0, maxsma=150.0, use_eccentric_anomaly=False
    )
    settings.update(overrides)
    return IsosterConfig(**settings)


# ---------------------------------------------------------------------------
# The gradient itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("linear_growth, astep", [(False, 0.1), (False, 0.2), (True, 4.0)])
def test_exact_on_a_profile_falling_as_inverse_radius(linear_growth, astep):
    """The log-symmetric ring pair differentiates I = c / a without error."""
    image = 5000.0 / np.maximum(elliptical_radius(), 1.0)
    sma = 60.0
    gradient = compute_harmonic_gradient(
        image, None, geometry(sma), gradient_config(linear_growth=linear_growth, astep=astep)
    )
    assert gradient == pytest.approx(-5000.0 / sma**2, rel=2e-4)


def test_linear_profile_gives_its_slope():
    """Pins sign and scale. Reading a cone on a pixel grid leaves a few parts in 1e5, hence the tolerance."""
    image = 900.0 - 3.0 * elliptical_radius()
    assert compute_harmonic_gradient(image, None, geometry(50.0), gradient_config()) == pytest.approx(-3.0, rel=2e-4)


def test_much_closer_to_the_true_slope_than_the_one_sided_difference():
    """On a de Vaucouleurs profile at R_e: centred within 1 %, one-sided 12 % shallow."""
    from isoster.fitting import compute_gradient

    image, meta = create_sersic_image_with_harmonics(
        4.0, 40.0, 1000.0, EPS, PA, (SIZE, SIZE), {}, center=(CENTER, CENTER)
    )
    true_gradient = integrated_harmonic_truth(meta, 40.0, [4])[4]["gradient"]
    centred = compute_harmonic_gradient(image, None, geometry(40.0), gradient_config())
    one_sided, _ = compute_gradient(image, None, geometry(40.0), gradient_config())
    assert centred / true_gradient == pytest.approx(1.0, abs=0.01)
    assert one_sided / true_gradient < 0.90


def test_none_when_the_profile_does_not_fall():
    """A flat or rising profile has no usable Bender denominator."""
    rising = 10.0 + 0.5 * elliptical_radius()
    assert compute_harmonic_gradient(rising, None, geometry(50.0), gradient_config()) is None
    assert compute_harmonic_gradient(np.full((SIZE, SIZE), 7.0), None, geometry(50.0), gradient_config()) is None


def test_none_when_a_comparison_ring_is_fully_masked():
    image, _ = planted_mock()
    radius = elliptical_radius()
    inner_ring = 60.0 / 1.1
    mask = np.abs(radius - inner_ring) < 2.0
    assert compute_harmonic_gradient(image, mask, geometry(60.0), gradient_config()) is None
    assert compute_harmonic_gradient(image, None, geometry(60.0), gradient_config()) is not None


# ---------------------------------------------------------------------------
# Stored harmonics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("overrides", [{}, {"simultaneous_harmonics": True}, {"use_lazy_gradient": False}])
def test_free_fit_recovers_the_planted_harmonic(overrides):
    """Stored b4 within 1 % of the truth on resolved rings (1.3.0 was 10 to 19 % high here)."""
    image, meta = planted_mock()
    isophotes = fit_image(image, config=fit_config(**overrides))["isophotes"]
    checked = 0
    for iso in isophotes:
        if iso["stop_code"] != 0 or iso["sma"] * (1.0 - EPS) < 12.0 or iso["sma"] > 120.0:
            continue
        truth = integrated_harmonic_truth(meta, iso["sma"], [4])[4]["b_bender"]
        assert iso["b4"] / truth == pytest.approx(1.0, abs=0.01), f"sma={iso['sma']:.1f}"
        checked += 1
    assert checked >= 15


def test_forced_photometry_recovers_the_planted_harmonic():
    image, meta = planted_mock()
    template = [geometry(sma) for sma in (25.0, 40.0, 60.0, 90.0)]
    isophotes = fit_image(image, config=fit_config(), template=template)["isophotes"]
    assert len(isophotes) == len(template)
    for iso in isophotes:
        truth = integrated_harmonic_truth(meta, iso["sma"], [4])[4]["b_bender"]
        assert iso["b4"] / truth == pytest.approx(1.0, abs=0.01)


def test_stored_denominator_is_the_centred_gradient_on_the_reported_ellipse():
    """``grad_harmonic`` belongs to the ring's reported geometry, with the lazy gradient on or off.

    Up to 1.3.0 the lazy gradient left the denominator on the ring's starting ellipse.
    """
    rng = np.random.default_rng(5)
    image, _ = planted_mock()
    image = image + rng.normal(0.0, 2.0, image.shape)
    for lazy in (True, False):
        config = fit_config(use_lazy_gradient=lazy, debug=True, sampling_interpolation="bilinear")
        isophotes = fit_image(image, config=config)["isophotes"]
        checked = 0
        for iso in isophotes:
            if iso["stop_code"] != 0 or iso["sma"] < 10 or not np.isfinite(iso["grad_harmonic"]):
                continue
            expected = compute_harmonic_gradient(
                image,
                np.zeros(image.shape, dtype=bool),
                iso,
                gradient_config(sclip=config.sclip, nclip=config.nclip),
            )
            assert iso["grad_harmonic"] == expected
            checked += 1
        assert checked >= 15


def test_harmonics_unchanged_by_flux_scale_and_background_offset():
    """Multiplying the image or adding a constant must leave a_n, b_n where they were.

    A guard, not a regression test: it held before the centred gradient too.
    """
    image, _ = planted_mock()
    template = [geometry(sma) for sma in (30.0, 60.0)]
    reference = fit_image(image, config=fit_config(), template=template)["isophotes"]
    for changed in (image * 7.3e-4, image + 250.0):
        result = fit_image(changed, config=fit_config(), template=template)["isophotes"]
        for before, after in zip(reference, result):
            for key in ("a3", "b3", "a4", "b4"):
                assert after[key] == pytest.approx(before[key], rel=1e-9, abs=1e-12)


def test_unmeasurable_denominator_means_unmeasured_harmonics():
    """Inner comparison ring masked: zero harmonics in a free fit, NaN in forced photometry.

    There is no fallback to the fit's one-sided gradient, which the same mask leaves intact.
    """
    image, _ = planted_mock()
    sma = 60.0
    mask = np.abs(elliptical_radius() - sma / 1.1) < 2.0

    start = {"x0": CENTER, "y0": CENTER, "eps": EPS, "pa": PA}
    free = fit_isophote(image, mask, sma, start, fit_config(debug=True))
    assert free["stop_code"] == 0
    assert np.isfinite(free["grad"]) and free["grad"] < 0
    assert np.isnan(free["grad_harmonic"])
    assert free["b4"] == 0.0 and free["b4_err"] == 0.0

    unmasked = fit_isophote(image, None, sma, start, fit_config(debug=True))
    assert unmasked["b4"] > 0.015

    forced = fit_image(image, mask=mask, config=fit_config(), template=[geometry(sma)])["isophotes"][0]
    assert np.isnan(forced["b4"]) and np.isnan(forced["a3_err"])


def test_denominator_follows_the_kernel_integrator_clipping_and_angle_mode_of_the_fit():
    """Non-default settings: cubic read, median, asymmetric clipping, eccentric anomaly, variance map.

    The expected value is rebuilt outside ``fit_isophote`` from the same public pieces; a
    wrong kernel, integrator, clip threshold or angle mode moves it by 0.01 to several per cent.
    """
    from isoster.sampling import prepare_sampling_image

    rng = np.random.default_rng(11)
    image, _ = planted_mock()
    image = image + rng.normal(0.0, 3.0, image.shape)
    variance = np.full(image.shape, 9.0)
    config = fit_config(
        debug=True, integrator="median", use_eccentric_anomaly=True, nclip=2, sclip_low=2.0, sclip_high=2.5
    )
    isophotes = fit_image(image, config=config, variance_map=variance)["isophotes"]
    sampling_image, order = prepare_sampling_image(image, "cubic")
    settings = gradient_config(
        integrator="median", use_eccentric_anomaly=True, sclip=config.sclip, nclip=2, sclip_low=2.0, sclip_high=2.5
    )
    no_mask = np.zeros(image.shape, dtype=bool)
    checked = 0
    for iso in isophotes:
        if iso["stop_code"] != 0 or iso["sma"] < 10 or not np.isfinite(iso["grad_harmonic"]):
            continue
        expected = compute_harmonic_gradient(
            sampling_image, no_mask, iso, settings, variance_map=variance, interpolation_order=order
        )
        assert iso["grad_harmonic"] == expected
        wrong_integrator = compute_harmonic_gradient(
            sampling_image,
            no_mask,
            iso,
            dict(settings, integrator="mean"),
            variance_map=variance,
            interpolation_order=order,
        )
        checked += wrong_integrator != expected
    assert checked >= 10  # the comparison can tell the settings apart


def test_ring_stopped_for_too_many_clipped_samples_keeps_its_errors_and_columns():
    """Stop code 1 after a first good iteration returns early; it must still carry what 1.3.0 gave it.

    The geometry errors are computed after the loop, and this is the one return that
    leaves before the end of the function.
    """
    rng = np.random.default_rng(3)
    image, _ = planted_mock()
    image = image + rng.normal(0.0, 5.0, image.shape)
    # Small inward rings have few samples, so losing two of them already exceeds fflag.
    config = fit_config(debug=True, fflag=0.02, nclip=3, sclip=2.0, minsma=0.0)
    isophotes = fit_image(image, config=config)["isophotes"]
    stopped = [iso for iso in isophotes if iso["stop_code"] == 1 and iso["niter"] > 1 and iso["sma"] > 0]
    assert stopped, "the fixture no longer produces a stop-code-1 ring with a best iteration"
    for iso in stopped:
        assert iso["eps_err"] > 0 and iso["x0_err"] > 0
        assert "grad_harmonic" in iso and np.isnan(iso["grad_harmonic"])
        assert iso["a4"] == 0.0 and iso["b4"] == 0.0


def test_nan_in_a_float_mask_counts_as_masked():
    from isoster.sampling import _nearest_pixel_is_masked

    mask = np.zeros((5, 5))
    mask[2, 3] = np.nan
    mask[1, 1] = 0.7
    x, y = np.array([3.2, 1.0, 0.0]), np.array([1.9, 1.4, 0.0])
    assert _nearest_pixel_is_masked(mask, x, y).tolist() == [True, True, False]
