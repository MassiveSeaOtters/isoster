"""Multi-band error bars: each band's own noise, any weights (U2).

The joint solve combines the bands with weights the user chooses; the error bars
must describe the noise in the data, not that choice. Four properties, each a
reviewer finding of 2026-12-03:

* **C1** Without a variance map every band reported the same ``intens_err``, from
  a residual variance pooled over bands, and the geometry errors used the same
  pooled value. A band forty times quieter than the other reported the noisy
  band's error. Now each band's noise is the scatter of its samples about its own
  harmonic fit.
* **C2** Loose validity without a variance map reported ``intens_err = 0``.
* **C3** The errors were the bare ``(A^T W A)^-1``, the covariance only when the
  weights are the inverse variances: ``band_weights=[10, 10]`` shrank every error
  by sqrt(10), and the per-band-count normalization inflated them by sqrt(N).
  Now they are the sandwich ``(A^T W A)^-1 A^T W S W A (A^T W A)^-1``, which does
  not change when all weights are multiplied by one factor.
* **C12** A band that loose validity dropped from the solve still entered the
  pooled gradient, and through it maxgerr and the gradient-error checks.

The noise-draw calibration compares the reported error with the scatter over
noise realisations, as a ratio, against the same ratio from single-band fits of
the same images. The single-band ratio is not 1 either (neighbouring ring samples
share pixels through the interpolation, and the geometry refit adds noise that no
reported error carries yet); the claim is only that multi-band now matches it.
"""

import warnings

import numpy as np
import pytest

from isoster._shared import _blank_masked_pixels
from isoster.config import IsosterConfig
from isoster.fitting import fit_isophote
from isoster.multiband.config_mb import IsosterConfigMB
from isoster.multiband.fitting_mb import fit_isophote_mb
from isoster.sampling import prepare_sampling_image

SIZE = 121
TRUTH = {"x0": 60.0, "y0": 60.0, "eps": 0.3, "pa": 0.5}
SMA = 20.0
BANDS = ("g", "r")
ERROR_KEYS = ("x0_err", "y0_err", "eps_err", "pa_err", "intens_err_g", "intens_err_r")


def galaxy(amplitude, noise, seed, n_sersic=1.5, r_eff=25.0):
    """A Sersic ellipse at ``TRUTH`` with Gaussian pixel noise of standard deviation ``noise``."""
    y, x = np.mgrid[:SIZE, :SIZE].astype(np.float64)
    dx, dy = x - TRUTH["x0"], y - TRUTH["y0"]
    cos_pa, sin_pa = np.cos(TRUTH["pa"]), np.sin(TRUTH["pa"])
    radius = np.hypot(dx * cos_pa + dy * sin_pa, (-dx * sin_pa + dy * cos_pa) / (1.0 - TRUTH["eps"]))
    b_n = 2.0 * n_sersic - 0.327
    image = amplitude * np.exp(-b_n * ((radius / r_eff) ** (1.0 / n_sersic) - 1.0))
    return image + np.random.default_rng(seed).normal(0.0, noise, image.shape)


def star_mask(seed, n_stars=3, radius=2.5):
    """A few small masked discs on the fitted ring, so the ring stays nearly complete."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:SIZE, :SIZE].astype(np.float64)
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    for angle in rng.uniform(0.0, 2.0 * np.pi, n_stars):
        # A point on the ellipse at eccentric anomaly `angle`, in image coordinates.
        along, across = SMA * np.cos(angle), SMA * (1.0 - TRUTH["eps"]) * np.sin(angle)
        cx = TRUTH["x0"] + along * np.cos(TRUTH["pa"]) - across * np.sin(TRUTH["pa"])
        cy = TRUTH["y0"] + along * np.sin(TRUTH["pa"]) + across * np.cos(TRUTH["pa"])
        mask |= np.hypot(x - cx, y - cy) < radius
    return mask


# Each case: per-band amplitude and noise, whether variance maps and star masks
# are used, and the multi-band configuration on top of the defaults.
CASES = {
    "noise_contrast": dict(amplitudes=(100.0, 200.0), noises=(0.05, 2.0)),
    "flux_contrast": dict(amplitudes=(2000.0, 20.0), noises=(0.5, 0.5)),
    "variance_maps": dict(
        amplitudes=(100.0, 200.0), noises=(0.05, 2.0), variance=True, config=dict(band_weights={"g": 1.0, "r": 5.0})
    ),
    "loose_validity": dict(amplitudes=(100.0, 200.0), noises=(0.05, 2.0), config=dict(loose_validity=True)),
    "star_masks": dict(
        amplitudes=(100.0, 200.0),
        noises=(0.05, 2.0),
        masks=True,
        config=dict(loose_validity=True, loose_validity_band_normalization="per_band_count"),
    ),
}


def realisation(case, seed):
    """Images, masks and variance maps of one noise draw of a case."""
    spec = CASES[case]
    images = [galaxy(a, s, seed=1000 * b + seed) for b, (a, s) in enumerate(zip(spec["amplitudes"], spec["noises"]))]
    masks = [star_mask(7000 + 10 * seed + b) for b in range(len(BANDS))] if spec.get("masks") else [None, None]
    variances = [np.full((SIZE, SIZE), s**2) for s in spec["noises"]] if spec.get("variance") else [None, None]
    return images, masks, variances


FIXED_GEOMETRY = dict(fix_center=True, fix_pa=True, fix_eps=True)


def fit_joint(images, masks, variances, **config):
    cfg = IsosterConfigMB(bands=list(BANDS), reference_band="g", nclip=0, **config)
    return fit_isophote_mb(
        images,
        masks if any(m is not None for m in masks) else None,
        SMA,
        dict(TRUTH),
        cfg,
        variance_maps=variances if variances[0] is not None else None,
    )


def fit_single(image, mask, variance, **config):
    """The single-band fit of one band, prepared as the single-band driver does."""
    cfg = IsosterConfig(nclip=0, **config)
    # The driver reads a masked pixel as NaN (1.6.0); so does the joint fit.
    image = _blank_masked_pixels(image, mask)
    sampling_image, order = prepare_sampling_image(image, cfg.sampling_interpolation)
    return fit_isophote(
        image,
        mask,
        SMA,
        dict(TRUTH),
        cfg,
        variance_map=variance,
        sampling_image=sampling_image,
        interpolation_order=order,
    )


def calibration(case, n_realisations=30):
    """Reported error over actual scatter, joint and single-band, per quantity.

    Returns ``{name: (joint_ratio, single_ratio)}`` for ``intens_<b>`` and
    ``eps``. The ratio is the median reported error over the standard deviation
    of the value across ``n_realisations`` noise draws.

    ``intens_<b>`` is measured with the geometry fixed at the truth, so the joint
    and the single-band fit read the same ellipse: with a free geometry the
    scatter of a quiet band's intensity is set by the jitter that the noisy band
    gives the shared geometry, which no reported error models yet. ``eps`` comes
    from free fits; its single-band ratio is that of the band that dominates the
    joint geometry under the case's weights: the noisier one under OLS (equal
    weights let its noise through), the quieter one under WLS.
    """
    spec = CASES[case]
    config = spec.get("config", {})
    joint, joint_fixed = [], []
    single = {b: [] for b in BANDS}
    single_fixed = {b: [] for b in BANDS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(n_realisations):
            images, masks, variances = realisation(case, seed)
            joint.append(fit_joint(images, masks, variances, **config))
            joint_fixed.append(fit_joint(images, masks, variances, **config, **FIXED_GEOMETRY))
            for b, band in enumerate(BANDS):
                single[band].append(fit_single(images[b], masks[b], variances[b]))
                single_fixed[band].append(fit_single(images[b], masks[b], variances[b], **FIXED_GEOMETRY))

    def ratio(rows, value_key, error_key):
        values = np.array([float(row[value_key]) for row in rows])
        errors = np.array([float(row[error_key]) for row in rows])
        return float(np.median(errors) / np.std(values, ddof=1))

    out = {
        f"intens_{band}": (
            ratio(joint_fixed, f"intens_{band}", f"intens_err_{band}"),
            ratio(single_fixed[band], "intens", "intens_err"),
        )
        for band in BANDS
    }
    noisy = int(np.argmax(spec["noises"]))
    dominant = BANDS[1 - noisy] if spec.get("variance") else BANDS[noisy]
    out["eps"] = (ratio(joint, "eps", "eps_err"), ratio(single[dominant], "eps", "eps_err"))
    return out


@pytest.mark.parametrize("case", sorted(CASES))
def test_reported_errors_match_the_single_band_calibration(case):
    """Joint errors are as well calibrated as single-band errors, band by band."""
    for name, (joint_ratio, single_ratio) in calibration(case).items():
        assert joint_ratio / single_ratio == pytest.approx(1.0, abs=0.25), (name, joint_ratio, single_ratio)


# ---------------------------------------------------------------------------
# The overall weight scale is not information (C3)
# ---------------------------------------------------------------------------

# Every mode whose error path differs: OLS and WLS, loose validity with masks
# (jagged rows), the per-band-count normalization, decoupled intercepts, and the
# three shared-harmonic modes.
WEIGHT_SCALE_MODES = {
    "ols": dict(),
    "wls": dict(variance=True),
    "loose_masks": dict(masks=True, config=dict(loose_validity=True)),
    "per_band_count": dict(
        masks=True, config=dict(loose_validity=True, loose_validity_band_normalization="per_band_count")
    ),
    "per_band_count_wls": dict(
        masks=True,
        variance=True,
        config=dict(loose_validity=True, loose_validity_band_normalization="per_band_count"),
    ),
    "decoupled": dict(config=dict(fit_per_band_intens_jointly=False)),
    "shared": dict(config=dict(multiband_higher_harmonics="shared")),
    "simultaneous_in_loop": dict(config=dict(multiband_higher_harmonics="simultaneous_in_loop")),
    "simultaneous_original": dict(config=dict(multiband_higher_harmonics="simultaneous_original")),
}


@pytest.mark.parametrize("mode", sorted(WEIGHT_SCALE_MODES))
def test_scaling_every_weight_changes_nothing(mode):
    """``band_weights`` 10x larger in every band: the same fit, the same errors.

    Unequal weights (1 : 3), so the sandwich path is the one exercised. Before
    U2 the factor 10 shrank every error by sqrt(10).
    """
    spec = WEIGHT_SCALE_MODES[mode]
    images = [galaxy(100.0, 0.05, seed=1), galaxy(200.0, 2.0, seed=2)]
    masks = [star_mask(11), star_mask(12)] if spec.get("masks") else [None, None]
    variances = [np.full((SIZE, SIZE), s**2) for s in (0.05, 2.0)] if spec.get("variance") else [None, None]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for scale in (1.0, 10.0):
            weights = {"g": 1.0 * scale, "r": 3.0 * scale}
            rows.append(fit_joint(images, masks, variances, band_weights=weights, debug=True, **spec.get("config", {})))
    # The default harmonic orders (3, 4) put the higher-order errors in every mode.
    keys = [k for k in rows[0] if "_err" in k or k in ("x0", "y0", "eps", "pa", "grad", "intens_g", "intens_r")]
    assert {"a3_err_g", "b4_err_r", "grad_error"} <= set(keys)
    for key in keys:
        assert float(rows[1][key]) == pytest.approx(float(rows[0][key]), rel=1e-9, nan_ok=True), key
    assert all(float(rows[0][k]) > 0.0 for k in ERROR_KEYS)


# ---------------------------------------------------------------------------
# Loose validity without variance maps (C2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coupled", [True, False])
def test_loose_validity_without_variance_maps_reports_errors(coupled):
    """Every intensity error was exactly zero here before U2."""
    images, masks, _ = realisation("star_masks", seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = fit_joint(images, masks, [None, None], loose_validity=True, fit_per_band_intens_jointly=coupled)
    for key in ERROR_KEYS:
        assert np.isfinite(float(row[key])) and float(row[key]) > 0.0, key


# ---------------------------------------------------------------------------
# The reduction: two copies of one band
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variance", [False, True])
def test_two_copies_of_one_band_halve_the_geometry_variance(variance):
    """The joint fit of a band with itself is that band's fit, measured twice.

    Equal data, equal weights, equal noise: the joint geometry is the single-band
    geometry, its errors are the single-band errors over sqrt(2) (twice the
    samples, the same noise), and each band's intensity error is the single-band
    one. A pooled or a weight-dependent error scale would break one of the three.
    """
    image = galaxy(100.0, 0.5, seed=21)
    variance_map = np.full((SIZE, SIZE), 0.25) if variance else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single = fit_single(image, None, variance_map)
        joint = fit_joint([image, image], [None, None], [variance_map, variance_map])
    for key in ("x0", "y0", "eps", "pa"):
        assert float(joint[key]) == pytest.approx(float(single[key]), rel=1e-9), key
    for key in ("x0_err", "y0_err", "eps_err", "pa_err"):
        assert float(joint[key]) == pytest.approx(float(single[key]) / np.sqrt(2.0), rel=1e-9), key
    for band in BANDS:
        assert float(joint[f"intens_err_{band}"]) == pytest.approx(float(single["intens_err"]), rel=1e-9)


# ---------------------------------------------------------------------------
# A band dropped from the solve is out of the pooled gradient (C12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variance", [False, True])
def test_a_dropped_band_does_not_move_the_gradient(variance):
    """Band z dropped by loose validity must act as if it had no samples at all.

    The t07 scenario of the review on one ring: band z is ten times steeper,
    masked over the ring's annulus except a 30-degree wedge (below the keep
    fraction, so it is dropped), against the same band masked over the whole
    annulus. Before U2 the wedge still entered the pooled gradient: at
    sma = 32 the review measured -7160.5 against -5373.3.
    """
    noise = 50.0
    images = [galaxy(1.0e5, noise, seed=31), galaxy(2.0e5, noise, seed=32), galaxy(1.0e6, noise, seed=33, r_eff=8.0)]
    y, x = np.mgrid[:SIZE, :SIZE]
    radius = np.hypot(x - TRUTH["x0"], y - TRUTH["y0"])
    annulus = (radius > 10.0) & (radius < 26.0)
    wedge = np.arctan2(y - TRUTH["y0"], x - TRUTH["x0"]) <= -2.6
    variances = [np.full((SIZE, SIZE), noise**2)] * 3 if variance else None
    cfg = IsosterConfigMB(bands=["g", "r", "z"], reference_band="g", loose_validity=True, nclip=0, debug=True)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mask_z in (annulus & ~wedge, annulus):
            rows.append(fit_isophote_mb(images, [None, None, mask_z], SMA, dict(TRUTH), cfg, variance_maps=variances))
    dropped, absent = rows
    assert np.isnan(float(dropped["intens_z"]))  # the wedge really was dropped
    for key in ("grad", "grad_error", "x0", "y0", "eps", "pa", "intens_g", "intens_r", *ERROR_KEYS):
        assert float(dropped[key]) == pytest.approx(float(absent[key]), rel=1e-12), key
