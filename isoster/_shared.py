"""
Shared internal helpers used by both single-band (`isoster.fitting`,
`isoster.plotting`, `isoster.utils`) and multi-band (`isoster.multiband.*`).

This module is the **single source of truth** for the small utilities
that both code paths need. Single-band re-imports the names back into
their historical locations (`isoster.fitting._tikhonov_alpha`,
`isoster.utils._build_config_hdu`, …) for backward compatibility, so
external code that referenced the old paths continues to work without
change.

The leading underscore on the module name (and on the helper names) is
kept to signal that this is an internal API — it is not part of the
public `isoster` package surface and may evolve without notice. The
intent is *only* to give multi-band a stable, documented import path
that doesn't reach into single-band's private modules: doing so used to
make any rename of a single-band private helper silently break the
multi-band code path.

Membership criteria for adding a new helper here:

* Must be needed by both single-band and multi-band paths.
* Must not depend on either path's config / driver state. The helpers
  here are pure (numpy, math, json, FITS) — anything that needs an
  `IsosterConfig` or `IsosterConfigMB` belongs in the path-specific
  module.
"""

from __future__ import annotations

import json
import logging

import numpy as np
from astropy.io import fits
from astropy.table import Table

logger = logging.getLogger(__name__)


def _weighted_mean_variance(variances):
    """Variance of an inverse-variance-weighted mean, 1/sum(1/var_i).

    Exact for the inverse-variance-weighted mean estimator; equals
    ``sum(var_i)/N^2`` (the unweighted mean's variance) for uniform
    variances. Returns np.inf when no sample carries finite weight.
    """
    wsum = np.sum(1.0 / variances)
    if not np.isfinite(wsum) or wsum <= 0:
        return np.inf
    return float(1.0 / wsum)


def _ring_statistic_and_variance(intens, variances, integrator):
    """Return a ring's location and the variance of that same location.

    The variance must belong to the estimator actually reported. The variance
    of an inverse-variance-weighted mean, ``1/sum(1/v)``, is correct only for
    that weighted mean; using it for an unweighted mean understates the
    uncertainty whenever the variances differ across the ring, and using it for
    a median also drops the median's ``pi/2`` penalty.

    Args:
        intens: Sampled intensities along one ring.
        variances: Matching per-sample variances, or None when no variance map
            was supplied. Callers must already have excluded unusable samples;
            :func:`isoster.sampling.extract_isophote_data` does this.
        integrator: ``"median"`` selects the median; anything else is treated as
            the mean, matching the historical ``compute_gradient`` behaviour for
            an unresolved ``"adaptive"`` setting.

    Returns:
        tuple: ``(location, variance_of_location)``. ``(nan, inf)`` for an empty
        ring, meaning the location and its uncertainty are both unavailable.

    Notes:
        The heteroscedastic median variance uses the normal-theory asymptotic
        form ``pi*N / (2*(sum 1/sqrt(v))**2)``, which reduces to
        ``pi*sigma**2/(2N)`` for uniform variance. It is an approximation:
        real rings carry azimuthal galaxy structure and neighbouring samples are
        correlated through interpolation, neither of which the derivation
        assumes. Monte Carlo agreement for independent Gaussian samples is
        within a few per cent.
    """
    n_samples = intens.size
    if n_samples == 0:
        return np.nan, np.inf

    if integrator == "median":
        location = float(np.median(intens))
        if variances is not None:
            inverse_scale_sum = np.sum(1.0 / np.sqrt(variances))
            if not np.isfinite(inverse_scale_sum) or inverse_scale_sum <= 0:
                return location, np.inf
            variance = float(np.pi * n_samples / (2.0 * inverse_scale_sum**2))
        else:
            variance = float((np.pi / 2.0) * _std(intens) ** 2 / n_samples)
        return location, variance

    location = float(np.add.reduce(intens) / n_samples)  # np.mean without its wrapper
    if variances is not None:
        variance = float(np.sum(variances) / n_samples**2)
    else:
        variance = float(_std(intens) ** 2 / n_samples)
    return location, variance


# ---------------------------------------------------------------------------
# Input normalization at the entry of fit_image / fit_image_multiband
# ---------------------------------------------------------------------------


def _prepare_input_image(image, label="image"):
    """Return ``(image, masked_pixels)``: a 2-D float image every read path handles alike.

    Applied once at the entry of a fit so that the bilinear, cubic, compiled and
    NumPy reads, the aperture photometry and the central pixel all see the same
    pixels:

    * A list or other array-like is converted with ``np.asarray``.
    * A NumPy masked array contributes its mask (``np.ma.getmaskarray``) as
      ``masked_pixels``, for the caller to merge into the bad-pixel mask; the
      data underneath are used as they are.
    * Anything but a 2-D array raises ``ValueError``.
    * Boolean, integer and other non-float pixels are converted to float64:
      SciPy interpolates in the input dtype, so an integer image would read
      off-image samples as 0 instead of NaN and round every interpolated value.
      float32 and float64 (either byte order) are kept as they are, so their
      fits do not change. Complex, string and object pixels raise ``TypeError``.
    * +-inf pixels become NaN (on a copy), so every read drops them exactly as
      it drops NaN. The compiled multi-band reads test only for NaN, and an
      infinite pixel would otherwise also enter the aperture sums.

    ``masked_pixels`` is ``None`` unless ``image`` is a masked array. An image that
    needs none of the conversions is returned as the same object.
    """
    masked_pixels = None
    if isinstance(image, np.ma.MaskedArray):
        masked_pixels = np.ma.getmaskarray(image)
        image = np.ma.getdata(image)
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"{label} must be a 2-D array; got {image.ndim} dimension(s) with shape {image.shape}")
    kind = image.dtype.kind
    if kind in "biu" or (kind == "f" and image.dtype.itemsize not in (4, 8)):
        image = image.astype(np.float64)
    elif kind != "f":
        raise TypeError(f"{label} must hold real numbers; got dtype {image.dtype}")
    infinite = np.isinf(image)
    if infinite.any():
        image = image.copy()
        image[infinite] = np.nan
    return image, masked_pixels


def _prepare_input_mask(mask, image_shape, masked_pixels=None, label="mask"):
    """Return the bad-pixel mask as a boolean array (True = bad), or ``None``.

    A numeric mask counts every non-zero value as bad, NaN included, which is
    the rule of the command line (``astype(bool)``); a value of 0.3 is bad, not
    rounded away. A boolean mask is returned as the same object. A mask whose
    shape differs from the image raises ``ValueError`` instead of being read
    with the wrong pixels (a transposed mask) or failing deep in a ring read (a
    smaller one). ``masked_pixels``, the mask of a masked-array image, is
    merged in.
    """
    if mask is not None:
        if isinstance(mask, np.ma.MaskedArray):
            # A masked entry of the mask itself is treated as bad.
            mask = (np.ma.getdata(mask) != 0) | np.ma.getmaskarray(mask)
        mask = np.asarray(mask)
        if mask.shape != tuple(image_shape):
            raise ValueError(f"{label} shape {mask.shape} does not match image shape {tuple(image_shape)}")
        if mask.dtype != np.bool_:
            mask = mask != 0
    if masked_pixels is not None and masked_pixels.any():
        mask = masked_pixels.copy() if mask is None else (mask | masked_pixels)
    return mask


# ---------------------------------------------------------------------------
# Mask / Tikhonov helpers (originally in isoster.fitting)
# ---------------------------------------------------------------------------


def _var(values, ddof=0):
    """Variance of a 1-D float array, bit-identical to ``np.var``.

    ``np.var`` and ``np.std`` spend more time in their Python wrappers than in
    arithmetic on a ring of a few hundred samples, and the fit calls them
    several times per iteration. This performs the same operations in the same
    order (pairwise sum for the mean, subtract, square, pairwise sum, divide),
    so the result is the same to the last bit at under half the cost. An empty
    array, or one with no degrees of freedom left, gives NaN.
    """
    n_values = values.size
    if n_values - ddof <= 0:
        return np.nan
    deviations = values - np.add.reduce(values) / n_values
    return np.add.reduce(deviations * deviations) / (n_values - ddof)


def _std(values, ddof=0):
    """Standard deviation of a 1-D float array, bit-identical to ``np.std``; see :func:`_var`."""
    return np.sqrt(_var(values, ddof))


def _prepare_mask_float(mask):
    """Convert a boolean/integer mask to float64 once for map_coordinates.

    The single-band ring read no longer needs this (1.4.0: it looks the mask
    up directly); the multi-band sampler still does.

    ``scipy.ndimage.map_coordinates`` requires a floating-point array.
    Converting a large boolean mask on every call is the dominant cost
    when a mask is supplied. Pre-converting here avoids repeated
    allocation inside the per-iteration sampling loop.

    Every non-zero value counts as bad (1.0), NaN included, as everywhere else
    (:func:`_prepare_input_mask`); before 1.6.0 a float mask was kept as it was
    and a value below 0.5, such as 0.3, read as good.

    Returns ``None`` when the input is ``None`` so callers can pass it
    through unchanged.
    """
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.dtype == np.bool_:
        return mask.astype(np.float64)
    return (mask != 0).astype(np.float64)


def _tikhonov_alpha(coeff, lambda_sma):
    """Return the fraction ``alpha`` in [0, 1) by which a geometry step is shrunk.

    The outer regularization multiplies the free step of a parameter by
    ``1 - alpha`` with

        alpha = lambda * coeff^2 / (1 + lambda * coeff^2)

    where ``coeff = sigma_p / tau_p`` is the 1-sigma uncertainty of the
    parameter on this ring divided by its tolerance. The ratio has no units,
    so ``alpha`` does not change when the image is multiplied by a constant.
    ``alpha = 0`` leaves the step untouched (data much better than the
    tolerance); ``alpha -> 1`` freezes it (data much worse, or a very large
    strength).

    Parameters
    ----------
    coeff : float
        Dimensionless ratio ``sigma_p / tau_p``. The callers form it as
        (step per unit harmonic amplitude) * (amplitude noise) / tolerance;
        only its square is used, so the sign does not matter.
    lambda_sma : float
        Regularization strength at this sma (``outer_reg_strength``, times
        the optional logistic ramp).

    Returns
    -------
    float
        The shrink fraction, in ``[0, 1)``.
    """
    if lambda_sma <= 0.0:
        return 0.0
    coeff_sq = coeff * coeff
    if coeff_sq == 0.0 or not np.isfinite(coeff_sq):
        return 0.0
    denom = 1.0 + lambda_sma * coeff_sq
    if denom <= 0.0 or not np.isfinite(denom):
        return 0.0
    return lambda_sma * coeff_sq / denom


# ---------------------------------------------------------------------------
# Plotting helper (originally in isoster.plotting)
# ---------------------------------------------------------------------------


def _normalize_harmonic_for_plot(harm, sma, grad, intens):
    """Bender-convention normalization for plotting: ``-A_n / (a · dI/da)``.

    This is the plotting counterpart to
    ``benchmarks.exhausted.analysis.scenario_summary.normalize_harmonic``.
    The two agree on the formula but the plot version is deliberately
    permissive about masking: it only drops non-finite values and zero
    denominators, so the viewer can see the noise distribution. The
    audit version uses a relative floor to suppress points near profile
    turnovers.

    Gradient fallback: when ``grad`` is non-finite on a point, use the
    local finite-difference of ``intens`` vs ``sma`` (required for the
    autoprof tool, which ships ``grad == NaN``).

    Returns a float array the same shape as ``harm``, with NaN where
    the normalization is undefined.
    """
    harm = np.asarray(harm, dtype=float)
    sma = np.asarray(sma, dtype=float)
    grad = np.asarray(grad, dtype=float)
    intens = np.asarray(intens, dtype=float)
    # Local finite-difference fallback for rows missing grad.
    if np.isfinite(sma).sum() >= 2 and np.isfinite(intens).sum() >= 2:
        # Sort by sma, unique-ify, compute np.gradient, map back.
        order = np.argsort(sma)
        s_sorted = sma[order]
        v_sorted = intens[order]
        good = np.isfinite(s_sorted) & np.isfinite(v_sorted)
        if good.sum() >= 2:
            uniq = np.concatenate(([True], np.diff(s_sorted[good]) > 0))
            s_u = s_sorted[good][uniq]
            v_u = v_sorted[good][uniq]
            if s_u.size >= 2:
                g_u = np.gradient(v_u, s_u)
                fallback = np.full_like(sma, np.nan)
                idx_back = np.where(good)[0][uniq]
                fallback[order[idx_back]] = g_u
                grad = np.where(np.isfinite(grad), grad, fallback)
    denom = sma * grad
    out = np.full_like(harm, np.nan, dtype=float)
    valid = np.isfinite(harm) & np.isfinite(denom) & (denom != 0.0)
    out[valid] = -harm[valid] / denom[valid]
    return out


# ---------------------------------------------------------------------------
# FITS / config-dict helpers (originally in isoster.utils)
# ---------------------------------------------------------------------------


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalar types."""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _config_to_dict(config) -> dict:
    """Convert a config object (Pydantic model, dict, or generic) to a plain dict.

    Returns an empty dict if ``config`` is ``None``.
    """
    if config is None:
        return {}
    if hasattr(config, "model_dump"):
        return config.model_dump()
    if hasattr(config, "dict"):
        return config.dict()
    if isinstance(config, dict):
        return config
    return getattr(config, "__dict__", {})


def _build_config_hdu(results) -> fits.BinTableHDU:
    """Build a CONFIG BinTableHDU with PARAM/VALUE rows.

    Each value is JSON-serialized so that lists, dicts, bools, and
    ``None`` round-trip faithfully without FITS header length or
    HIERARCH issues. Used by both single-band
    ``isophote_results_to_fits`` and multi-band
    ``isophote_results_mb_to_fits``.
    """
    config = results.get("config", None) if isinstance(results, dict) else None
    config_dict = _config_to_dict(config)

    params: list = []
    values: list = []
    for key, value in config_dict.items():
        params.append(key)
        values.append(json.dumps(value, cls=_NumpyEncoder))

    config_tbl = Table()
    config_tbl["PARAM"] = params if params else np.array([], dtype="U1")
    config_tbl["VALUE"] = values if values else np.array([], dtype="U1")

    config_hdu = fits.table_to_hdu(config_tbl)
    config_hdu.name = "CONFIG"
    return config_hdu


def _build_meta_hdu(meta: dict) -> fits.BinTableHDU:
    """Build a META BinTableHDU with PARAM/VALUE rows from a plain dict.

    Same JSON pattern as :func:`_build_config_hdu`, for non-structural
    top-level result keys (lock-state metadata, first-isophote
    diagnostics, sky offsets, the outer-regularization flag). Non-serializable
    values are skipped with a warning.
    """
    params: list = []
    values: list = []
    for key, value in meta.items():
        try:
            values.append(json.dumps(value, cls=_NumpyEncoder))
        except (TypeError, ValueError):
            logger.warning("Skipping non-serializable META key %r", key)
            continue
        params.append(key)
    tbl = Table()
    tbl["PARAM"] = params if params else np.array([], dtype="U1")
    tbl["VALUE"] = values if values else np.array([], dtype="U1")
    hdu = fits.table_to_hdu(tbl)
    hdu.name = "META"
    return hdu


def _parse_meta_hdu(hdu: fits.BinTableHDU) -> dict:
    """Parse a META HDU (JSON PARAM/VALUE rows) back into a plain dict."""
    meta: dict = {}
    tbl = Table.read(hdu)
    for row in tbl:
        key = str(row["PARAM"])
        try:
            meta[key] = json.loads(row["VALUE"])
        except (json.JSONDecodeError, TypeError):
            logger.warning("Skipping unparseable META key '%s'", key)
    return meta
