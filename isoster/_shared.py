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
    * A boolean image raises ``TypeError``: it is almost certainly a mask passed as
      the image, and its 0/1 pixels have no isophotes (the fit used to fail at the
      first ring with no word about why).
    * Integer and other non-float pixels are converted to float64:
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
    if kind == "b":
        raise TypeError(
            f"{label} is a boolean array, which is a mask, not an image: pass it as the mask, "
            f"or convert it with .astype(float) if 0/1 pixel values are really meant"
        )
    if kind in "iu" or (kind == "f" and image.dtype.itemsize not in (4, 8)):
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


def _blank_masked_pixels(image, mask):
    """Return ``image`` with NaN under ``mask`` (True = bad), so a masked pixel is read as a NaN pixel.

    Every read then excludes the values under the mask by the rule it already applies
    to NaN pixels (1.6.0). Without this the mask was only tested at a sample's nearest
    pixel, while the reads use more: a bilinear sample blends its 2 x 2 neighbours, and
    the cubic spline was built over the whole image, so the values under a mask (a
    saturated star, a sentinel such as -999 or the 1e20 fill of a masked array) reached
    samples up to about 8 px away. As NaN, they drop the bilinear samples that touch
    them, and the cubic spline is built with them replaced by the nearest unmasked
    value (:func:`isoster.sampling.fill_non_finite_pixels`). The image is copied only
    when the mask hides a finite pixel; without a mask it is returned as is.
    """
    if mask is None:
        return image
    hidden = mask & np.isfinite(image)
    if not hidden.any():
        return image
    image = image.copy()
    image[hidden] = np.nan
    return image


def _fill_masked_variance(variance_map, mask):
    """Return ``variance_map`` with each entry under ``mask`` replaced by the nearest unmasked one (1.6.0).

    The variance map is read bilinearly, so a sample next to a mask blended the
    variance under it, whatever it was (a saturated star's, or an invalid one that then
    dropped the sample). The cubic read gives such a sample the nearest unmasked pixel
    values (:func:`_blank_masked_pixels`); their variances are the nearest unmasked
    variances, which is what this puts under the mask. Bilinear samples that touch the
    mask are dropped by the image read anyway. Returned as is without a mask, or when
    every pixel is masked.
    """
    if mask is None or not mask.any() or mask.all():
        return variance_map
    from scipy.ndimage import distance_transform_edt

    nearest = distance_transform_edt(mask, return_distances=False, return_indices=True)
    return variance_map[tuple(nearest)]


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


# ---------------------------------------------------------------------------
# Very flat (edge-on) galaxies: first-isophote rescue and thin-ring flag (1.6.0)
# ---------------------------------------------------------------------------

# Radii, as multiples of the configured sma0, at which the moment rescue tries the first ring.
MOMENT_RESCUE_SMA_FACTORS = (1.0, 2.0)

# Fraction of the circle of radius sma whose brightest samples set the region's level.
_MOMENT_LEVEL_PERCENTILE = 90.0


def _second_moment_shape(image, mask, x0, y0, sma):
    """Ellipticity and position angle of the bright region around a centre, from its second moments.

    The starting shape of the first-isophote rescue for very flat galaxies. The level is the
    90th percentile of the image on a circle of radius ``sma`` about ``(x0, y0)``: on an
    elongated galaxy that circle crosses the major axis near the isophote of semi-major axis
    ``sma``, and its brightest samples are those crossings. The region is the set of pixels at
    or above that level inside a box of half-size ``2 * sma``, connected to the centre pixel.
    Masked and non-finite pixels ("blocked") connect the region, so a masked core or a masked
    trail across the galaxy does not cut it in two. A blocked pixel enters the moments only
    where its point reflection about the centre is in the region, which restores a galaxy
    whose tip or side is masked; a blocked core stays out (it raises the estimated
    ellipticity a little; the ring fit corrects the start). The unweighted second moments of
    the region about ``(x0, y0)``, the centre the ring fit will use, minus the 1/12 px^2 of a
    pixel's own extent, give the axis ratio sqrt(lambda_2 / lambda_1) and the major-axis
    angle.

    Args:
        image: 2-D image (NaN allowed).
        mask: Boolean bad-pixel mask (True = bad) or None.
        x0, y0: Centre (pixels).
        sma: Radius of the level circle (pixels).

    Returns:
        ``(eps, pa)`` with eps clipped to [0.05, 0.95] and pa in [0, pi), or None when the
        centre lies outside the image, fewer than 8 circle samples are usable, the centre pixel
        is below the level, or the region has fewer than 5 usable pixels.
    """
    from scipy.ndimage import label

    image = np.asarray(image)
    h, w = image.shape
    if not (np.isfinite(x0) and np.isfinite(y0) and np.isfinite(sma) and sma > 0):
        return None
    cx, cy = int(round(x0)), int(round(y0))
    if not (0 <= cx < w and 0 <= cy < h):
        return None

    blocked = ~np.isfinite(image)
    if mask is not None:
        blocked = blocked | np.asarray(mask, dtype=bool)

    # Level: nearest-pixel samples on the circle, inside the image and usable.
    n_samples = max(64, int(2.0 * np.pi * sma))
    phi = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
    ix = np.round(x0 + sma * np.cos(phi)).astype(int)
    iy = np.round(y0 + sma * np.sin(phi)).astype(int)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ix, iy = ix[inside], iy[inside]
    usable = ~blocked[iy, ix]
    if np.count_nonzero(usable) < 8:
        return None
    level = np.percentile(image[iy[usable], ix[usable]], _MOMENT_LEVEL_PERCENTILE)

    # Region: pixels at or above the level, connected to the centre pixel through each
    # other or through blocked pixels, inside the box. Diagonal neighbours count as
    # connected: a disk thinner than a pixel at 45 degrees is a chain of corner contacts.
    half = int(np.ceil(2.0 * sma))
    xa, xb = max(0, cx - half), min(w, cx + half + 1)
    ya, yb = max(0, cy - half), min(h, cy + half + 1)
    box_blocked = blocked[ya:yb, xa:xb]
    with np.errstate(invalid="ignore"):
        bright = (image[ya:yb, xa:xb] >= level) & ~box_blocked
    labels, _ = label(bright | box_blocked, structure=np.ones((3, 3), dtype=bool))
    centre_label = labels[cy - ya, cx - xa]
    if centre_label == 0:
        return None
    component = labels == centre_label
    region = component & bright
    # A blocked pixel of the component whose point reflection about the centre is in the
    # region counts as well: a mask over one tip or one side of the galaxy then leaves the
    # moments as they would be without it. A blocked core (whose reflection is blocked too)
    # still connects the region but stays out of the moments.
    by, bx = np.nonzero(component & box_blocked)
    mirror_x = np.round(2.0 * (x0 - xa) - bx).astype(int)
    mirror_y = np.round(2.0 * (y0 - ya) - by).astype(int)
    inside = (mirror_x >= 0) & (mirror_x < region.shape[1]) & (mirror_y >= 0) & (mirror_y < region.shape[0])
    mirrored = np.zeros(by.size, dtype=bool)
    mirrored[inside] = region[mirror_y[inside], mirror_x[inside]]
    region[by[mirrored], bx[mirrored]] = True
    yy, xx = np.nonzero(region)
    if yy.size < 5:
        return None

    dx = xx + xa - x0
    dy = yy + ya - y0
    mxx = max(float(np.mean(dx * dx)) - 1.0 / 12.0, 1e-6)
    myy = max(float(np.mean(dy * dy)) - 1.0 / 12.0, 1e-6)
    mxy = float(np.mean(dx * dy))
    half_trace = 0.5 * (mxx + myy)
    spread = np.sqrt(max(half_trace * half_trace - (mxx * myy - mxy * mxy), 0.0))
    major, minor = half_trace + spread, max(half_trace - spread, 1e-6)
    eps = float(min(max(1.0 - np.sqrt(minor / major), 0.05), 0.95))
    pa = float((0.5 * np.arctan2(2.0 * mxy, mxx - myy)) % np.pi)
    return eps, pa


def _first_isophote_moment_rescue(
    image, mask, x0, y0, sma0, maxsma, fit_ring, is_acceptable, retry_log, fixed_eps=None, fixed_pa=None
):
    """Last resort for a first isophote that failed from the start and from every retry.

    Very flat galaxies fail there because the gradient-error test stops a ring whose trial
    shape is far from the galaxy's (the research record
    ``docs/publication/reference/2026-12-04-edge-on-isophotes.md``). This refits the first
    ring from the shape of the image's second moments (:func:`_second_moment_shape`), at
    ``sma0`` and then at ``2 * sma0`` (skipped beyond ``maxsma``), and stops at the first
    acceptable ring. Every attempt is appended to ``retry_log`` with
    ``method="second_moments"``; an attempt whose moments are undefined has ``eps``, ``pa``
    and ``stop_code`` None.

    A fixed ellipticity or position angle (``fix_eps`` / ``fix_pa``) is held: the fit keeps
    the start value of a fixed parameter on every ring, so the moments may only set the free
    one. With both fixed the moments have nothing to set and the rescue does not run.

    Args:
        image, mask: The image the moments are taken from (the reference band in multi-band).
        x0, y0: Starting centre.
        sma0: Configured first semi-major axis.
        maxsma: Largest semi-major axis of the fit.
        fit_ring: ``fit_ring(sma, geometry) -> isophote dict``; geometry has x0, y0, eps, pa.
        is_acceptable: ``is_acceptable(isophote) -> bool``.
        retry_log: List the attempts are appended to.
        fixed_eps, fixed_pa: The configured value of a parameter the fit holds fixed, which
            replaces the moment estimate; None for a free parameter.

    Returns:
        ``(isophote, sma, eps, pa)`` of the first acceptable ring, or None.
    """
    if fixed_eps is not None and fixed_pa is not None:
        return None
    for factor in MOMENT_RESCUE_SMA_FACTORS:
        sma = max(1.0, float(sma0) * factor)
        if factor > 1.0 and sma > maxsma:
            break
        entry = {"attempt": len(retry_log) + 1, "sma0": sma, "method": "second_moments"}
        shape = _second_moment_shape(image, mask, x0, y0, sma)
        if shape is None:
            retry_log.append(dict(entry, eps=None, pa=None, stop_code=None))
            continue
        eps = shape[0] if fixed_eps is None else float(fixed_eps)
        pa = shape[1] if fixed_pa is None else float(fixed_pa)
        candidate = fit_ring(sma, {"x0": x0, "y0": y0, "eps": eps, "pa": pa})
        retry_log.append(dict(entry, eps=eps, pa=pa, stop_code=int(candidate["stop_code"])))
        if is_acceptable(candidate):
            return candidate, sma, eps, pa
    return None


def _flag_minor_axis_below_one_pixel(isophotes):
    """Set ``minor_axis_below_one_pixel`` on every row: True where sma * (1 - eps) < 1 px.

    Such a ring cannot resolve the light across its minor axis: its samples near the minor
    axis average disk and sky, and the fit is pulled round (on synthetic thin disks fitted
    from the truth, eps is low by 0.21-0.26 where the minor axis is below 0.5 px and by
    0.014-0.042 at 0.5-1 px; research record 2026-12-04, exp11). The central pixel (sma 0)
    is always flagged: it has no shape. Every row gets the key so the table schema is uniform.
    """
    for iso in isophotes:
        sma = float(iso.get("sma", np.nan))
        eps = float(iso.get("eps", np.nan))
        iso["minor_axis_below_one_pixel"] = bool(sma * (1.0 - eps) < 1.0)
