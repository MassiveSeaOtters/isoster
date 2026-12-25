"""The radial gradient compares two rings; both must be sigma-clipped the same way.

Until 1.6.0 single-band ``compute_gradient`` compared the fitted ring, clipped, with a
comparison ring read fresh and not clipped, and multi-band ``compute_joint_gradient``
clipped neither (while the solve whose amplitudes the gradient divides used clipped
samples). On a trial ellipse much rounder than a thin galaxy, the only bright samples
are the few where the ring crosses the disk, and a 3-sigma clip removes exactly those:
a clipped mean minus an unclipped one made the gradient positive at true eps 0.9
(+1.766 instead of -3.394, ``outputs/research_edge_on/exp04_clipping_asymmetry.log``).
"""

import warnings

import numpy as np
import pytest
from scipy.special import gammaincinv

from isoster import IsosterConfig, fit_image
from isoster.fitting import compute_gradient, sigma_clip
from isoster.multiband import fitting_mb
from isoster.multiband.config_mb import IsosterConfigMB
from isoster.multiband.fitting_mb import _per_band_sigma_clip, compute_joint_gradient
from isoster.multiband.sampling_mb import extract_isophote_data_multi_prepared, prepare_inputs
from isoster.sampling import extract_isophote_data

SIZE = 201
CENTRE = 100.0


def thin_sersic(eps=0.9, pa=0.3, n=1.5, r_e=15.0, i_e=100.0, noise=0.5, seed=1):
    """Sersic galaxy of the edge-on study (exp04), centred on pixel (100, 100)."""
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(float)
    dx, dy = xx - CENTRE, yy - CENTRE
    x_rot = dx * np.cos(pa) + dy * np.sin(pa)
    y_rot = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.hypot(x_rot, y_rot / (1.0 - eps))
    b_n = gammaincinv(2 * n, 0.5)
    image = i_e * np.exp(-b_n * ((radius / r_e) ** (1.0 / n) - 1.0))
    return image + np.random.default_rng(seed).normal(0.0, noise, image.shape), noise


def gradient_config(nclip=1, integrator="mean"):
    return {
        "astep": 0.1,
        "linear_growth": False,
        "integrator": integrator,
        "use_eccentric_anomaly": False,
        "sclip": 3.0,
        "nclip": nclip,
        "sclip_low": None,
        "sclip_high": None,
    }


def clipped_ring_mean(image, sma, eps, pa, nclip=1):
    data = extract_isophote_data(image, None, CENTRE, CENTRE, sma, eps, pa)
    return sigma_clip(data.angles, data.intens, 3.0, nclip)[1].mean()


def test_round_trial_ring_over_thin_disk_gives_a_falling_gradient():
    """The sign flip of the edge-on study: a round trial ring (eps 0.2, PA 0) at sma 10."""
    image, _ = thin_sersic()
    trial = {"x0": CENTRE, "y0": CENTRE, "sma": 10.0, "eps": 0.2, "pa": 0.0}
    data = extract_isophote_data(image, None, CENTRE, CENTRE, 10.0, 0.2, 0.0)
    angles, intens, n_clipped = sigma_clip(data.angles, data.intens, 3.0, 1)
    assert n_clipped > 0  # the disk crossings are clipped from the fitted ring

    gradient, _ = compute_gradient(image, None, trial, gradient_config(), current_data=(angles, intens))

    assert gradient < 0.0
    # Clipped mean at 1.1 sma minus clipped mean at sma, over the radial step.
    expected = (clipped_ring_mean(image, 11.0, 0.2, 0.0) - intens.mean()) / 1.0
    assert gradient == pytest.approx(expected, rel=1e-12)


def test_current_ring_is_clipped_when_compute_gradient_reads_it():
    """Without cached samples both rings are read here, and both are clipped."""
    image, _ = thin_sersic()
    trial = {"x0": CENTRE, "y0": CENTRE, "sma": 10.0, "eps": 0.2, "pa": 0.0}
    gradient, _ = compute_gradient(image, None, trial, gradient_config())
    expected = clipped_ring_mean(image, 11.0, 0.2, 0.0) - clipped_ring_mean(image, 10.0, 0.2, 0.0)
    assert gradient == pytest.approx(expected, rel=1e-12)


def test_variances_follow_the_clipping_of_the_comparison_ring():
    """With a variance map the gradient error comes from the kept samples only."""
    image, noise = thin_sersic()
    variance = np.full(image.shape, noise**2)
    trial = {"x0": CENTRE, "y0": CENTRE, "sma": 10.0, "eps": 0.2, "pa": 0.0}
    _, error = compute_gradient(image, None, trial, gradient_config(), variance_map=variance)
    counts = []
    for sma in (10.0, 11.0):
        data = extract_isophote_data(image, None, CENTRE, CENTRE, sma, 0.2, 0.0)
        counts.append(sigma_clip(data.angles, data.intens, 3.0, 1)[1].size)
    expected = np.sqrt(noise**2 / counts[0] + noise**2 / counts[1]) / 1.0
    assert error == pytest.approx(expected, rel=1e-12)


def test_thin_galaxy_first_ring_fits_with_a_variance_map():
    """With a variance map (noise-based gradient error) the clipping fault alone failed the first ring.

    exp13 of the edge-on study: Sersic eps 0.9, default start (eps 0.2, PA 0), true
    centre, nclip 1 -> 6 of 6 first-isophote failures; nclip 0 -> 0 of 6.
    """
    image, noise = thin_sersic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_image(
            image,
            None,
            IsosterConfig(x0=CENTRE, y0=CENTRE, maxsma=60.0),
            variance_map=np.full(image.shape, noise**2),
        )
    assert not result.get("first_isophote_failure", False)
    rings = [iso for iso in result["isophotes"] if iso["sma"] > 0 and iso["stop_code"] in (0, 1, 2)]
    # The rings walked from the round start to the thin shape.
    assert np.median([iso["eps"] for iso in rings if 5.0 <= iso["sma"] <= 15.0]) == pytest.approx(0.9, abs=0.05)


# --- multi-band ------------------------------------------------------------------


def hot_pixel_image():
    """Smooth galaxy plus bright unmasked pixels on the ring at sma 20, which a 3-sigma clip removes."""
    image, _ = thin_sersic(eps=0.3, pa=0.4, n=1.0, r_e=30.0, noise=0.2, seed=3)
    for angle in (0.3, 2.1, 4.0):
        radius = 20.0 * 0.7 / np.hypot(0.7 * np.cos(angle), np.sin(angle))
        x = CENTRE + radius * (np.cos(angle) * np.cos(0.4) - np.sin(angle) * np.sin(0.4))
        y = CENTRE + radius * (np.cos(angle) * np.sin(0.4) + np.sin(angle) * np.cos(0.4))
        image[int(round(y)) - 1 : int(round(y)) + 2, int(round(x)) - 1 : int(round(x)) + 2] += 5000.0
    return image


def mb_config(bands, **kwargs):
    return IsosterConfigMB(bands=list(bands), reference_band=bands[0], astep=0.1, linear_growth=False, **kwargs)


@pytest.mark.parametrize("loose", [False, True])
@pytest.mark.parametrize("compiled", [True, False])
def test_joint_gradient_clips_both_rings(monkeypatch, loose, compiled):
    """Each band's gradient is the difference of its two clipped ring means, compiled or not."""
    if not compiled:
        monkeypatch.setattr(fitting_mb, "ring_statistics", None)
        monkeypatch.setattr(fitting_mb, "ring_statistics_loose", None)
    images = [hot_pixel_image(), 0.5 * hot_pixel_image()]
    image_stack, masks, var_stack = prepare_inputs(images, None, None)
    geometry = {"x0": CENTRE, "y0": CENTRE, "sma": 20.0, "eps": 0.3, "pa": 0.4}
    config = mb_config(("g", "r"), loose_validity=loose)
    _, _, per_band, _ = compute_joint_gradient(image_stack, masks, var_stack, geometry, config, np.ones(2))

    means = []
    for sma in (20.0, 22.0):
        data = extract_isophote_data_multi_prepared(image_stack, masks, var_stack, CENTRE, CENTRE, sma, 0.3, 0.4)
        clipped = _per_band_sigma_clip(data.angles, data.phi, data.intens, data.variances, 3.0, 1, None, None)[2]
        means.append(clipped.mean(axis=1))
    expected = (means[1] - means[0]) / 2.0
    # The hot pixels sit on the fitted ring: unclipped, its mean rises and the gradient steepens.
    assert np.allclose(per_band, expected, rtol=1e-10, atol=0.0)


def test_one_band_joint_gradient_equals_single_band_with_clipping():
    """B = 1: the joint gradient and its error equal single-band's, both rings clipped in both."""
    image = hot_pixel_image()
    image_stack, masks, var_stack = prepare_inputs([image], None, None)
    geometry = {"x0": CENTRE, "y0": CENTRE, "sma": 20.0, "eps": 0.3, "pa": 0.4}
    grad_mb, err_mb, _, _ = compute_joint_gradient(
        image_stack, masks, var_stack, geometry, mb_config(("g",)), np.ones(1)
    )
    grad_sb, err_sb = compute_gradient(image, None, geometry, gradient_config())
    assert grad_mb == pytest.approx(grad_sb, rel=1e-12)
    assert err_mb == pytest.approx(err_sb, rel=1e-12)


@pytest.mark.parametrize("with_variance", [False, True])
@pytest.mark.parametrize("clip", [(3.0, 1, None, None), (2.0, 3, 1.5, 2.5)])
def test_compiled_and_numpy_comparison_ring_clip_agree(monkeypatch, with_variance, clip):
    """The compiled clip of a comparison ring keeps the samples the NumPy rule keeps."""
    from isoster import fitting

    image = hot_pixel_image()
    variance = np.full(image.shape, 0.04) if with_variance else None
    # The compiled read clips the ring itself; without it both ways below read with SciPy.
    monkeypatch.setattr(fitting, "read_clipped_ring_samples", None)
    rings = {}
    for label, kernel in (("compiled", fitting.clip_ring_values), ("numpy", None)):
        monkeypatch.setattr(fitting, "clip_ring_values", kernel)
        rings[label] = [
            fitting._read_clipped_ring(image, None, CENTRE, CENTRE, sma, 0.3, 0.4, False, clip, variance, True, 1)
            for sma in (12.0, 20.0, 33.0)
        ]
    for (intens_c, var_c), (intens_n, var_n) in zip(rings["compiled"], rings["numpy"]):
        assert intens_c.size == intens_n.size
        np.testing.assert_array_equal(intens_c, intens_n)
        if with_variance:
            np.testing.assert_array_equal(var_c, var_n)
        else:
            assert var_c is None and var_n is None
