"""
Image reconstruction from fitted isophote profiles.

This module provides functions to reconstruct 2D galaxy images from isophote
fitting results using radial interpolation.
"""

import re
import warnings

import numpy as np
from scipy.interpolate import interp1d

RADIUS_TOLERANCE = 1e-4  # pixels; 2026-11-29 scan: models within 1e-3 % RMS of the exact solve, render 1.5x slower than 0.1
MAX_FIXED_POINT_STEPS = 3


def build_isoster_model(
    image_shape,
    isophote_results,
    fill=0.0,
    interp_kind="linear",
    use_harmonics=True,
    harmonic_orders=None,
    use_eccentric_anomaly=None,
    harmonic_min_snr=2.0,
    radius_tolerance=RADIUS_TOLERANCE,
):
    """
    Reconstruct a 2D galaxy image model from fitted isophotes.

    This implementation uses radial interpolation between isophotes to create
    a smooth intensity profile, including higher-order harmonic deviations if
    available. This is significantly more accurate than layer-by-layer filling.

    Algorithm:
    1. For each pixel, solve for its elliptical radius r = R(r), R being its radius in the
       geometry interpolated at r (fixed-point steps; bisection where they do not converge)
    2. Interpolate intensity between adjacent isophotes
    3. Apply harmonic deviations (a3, b3, a4, b4, ...) to modify elliptical radius
    4. Fill regions outside fitted range with specified value

    Parameters
    ----------
    image_shape : tuple
        The (height, width) of the output image.
    isophote_results : list of dict
        The 'isophotes' list from fit_image() results. Each dict should contain:
        - 'sma': semi-major axis length
        - 'x0', 'y0': center coordinates
        - 'eps': ellipticity
        - 'pa': position angle
        - 'intens': mean intensity
        - Optional: 'a3', 'b3', 'a4', 'b4', ...: harmonic deviations
    fill : float, optional
        Value to fill pixels outside the largest isophote (default: 0.0)
    interp_kind : str, optional
        Interpolation method for radial intensity profile. Options:
        - 'linear': Linear interpolation (default, faster)
        - 'cubic': Cubic spline interpolation (smoother)
        - 'log_linear': Linear interpolation of log(intensity); exact for an
          exponential profile and far less biased than 'linear' for any steep
          convex profile. An interval that touches a ring with intensity <= 0
          (noisy outskirts) is interpolated linearly; the others stay log-linear.
    use_harmonics : bool, optional
        If True (default), include harmonic deviations in the model reconstruction.
        Harmonics modify the effective elliptical radius to capture isophote shape
        deviations (diskiness, boxiness, etc.).
    harmonic_orders : list of int or None, optional
        Harmonic orders to include. If None (default), auto-detects available
        orders by scanning isophote keys for ``a{n}`` patterns where n >= 3.
        Can be explicitly set to e.g. [3, 4, 5, 6] to override auto-detection.
    use_eccentric_anomaly : bool or None, optional
        Whether harmonics were fitted in eccentric anomaly (ψ) space. If None
        (default), auto-detects from the ``use_eccentric_anomaly`` key stored
        in the isophote results by ``fit_isophote()``. Set explicitly to
        override auto-detection. When True, uses ψ = arctan2(y_rot/(1-eps),
        x_rot) instead of φ = arctan2(y_rot, x_rot) for harmonic evaluation.
    harmonic_min_snr : float, optional
        Draw harmonic order n of a ring only where its amplitude signal-to-noise,
        √(aₙ² + bₙ²) / √((σ_aₙ² + σ_bₙ²) / 2), is at least this value (default 2).
        Below it the harmonic is noise, and drawing it adds that noise to the model.
        0 draws every harmonic. An order whose errors
        ``a{n}_err``, ``b{n}_err`` are missing from any ring is drawn uncut, with a
        warning. The isophote list is not changed.
    radius_tolerance : float, optional
        Accuracy, in pixels, of each pixel's solved elliptical radius. The model
        intensity is then accurate to about ``radius_tolerance`` times the local
        intensity gradient per pixel. Smaller values cost render time.

    Returns
    -------
    model : ndarray
        The reconstructed 2D image model of shape image_shape.

    Notes
    -----
    - For pixels outside the outermost isophote or inside the innermost,
      uses the boundary isophote's parameters with no extrapolation.
    - Harmonic deviations are applied as radial corrections:
      r_corrected = r * (1 - Σₙ [aₙ·sin(nθ) + bₙ·cos(nθ)])
      where θ is the position angle on the ellipse. A positive
      deviation (the isophote bulges outward) shrinks the corrected
      radius, so the pixel samples the higher intensity of the
      bulging isophote.
    - Harmonics below ``harmonic_min_snr`` are withheld first; then harmonics
      of a ring whose summed amplitude Σₙ √(aₙ² + bₙ²) is >= 1 are
      ignored with a warning: they could drive the corrected radius to zero.
    - The function uses local geometry interpolation at each radius to
      handle varying ellipticity and position angle profiles.

    Examples
    --------
    >>> results = isoster.fit_image(image, mask, config)
    >>> model = build_isoster_model(image.shape, results['isophotes'])
    >>> residual = image - model
    """
    if not harmonic_min_snr >= 0:
        raise ValueError(f"harmonic_min_snr must be >= 0, got {harmonic_min_snr}")
    if not radius_tolerance > 0:
        raise ValueError(f"radius_tolerance must be > 0, got {radius_tolerance}")
    if harmonic_orders is None:
        # Auto-detect available harmonic orders from isophote keys
        detected_orders = set()
        for iso in isophote_results:
            for key in iso:
                match = re.match(r"^a(\d+)$", key)
                if match:
                    n = int(match.group(1))
                    if n >= 3:
                        detected_orders.add(n)
        harmonic_orders = sorted(detected_orders) if detected_orders else []

    h, w = image_shape
    model = np.full((h, w), fill, dtype=np.float64)

    # Filter valid isophotes: require finite values in all geometry and intensity columns
    _required_keys = ("intens", "x0", "y0", "eps", "pa")
    valid_isos = [
        iso
        for iso in isophote_results
        if iso["sma"] > 0 and all(np.isfinite(iso.get(k, np.nan)) for k in _required_keys)
    ]

    if len(valid_isos) == 0:
        # No valid isophotes, return fill value
        return model

    # Sort by SMA
    sorted_isos = sorted(valid_isos, key=lambda x: x["sma"])

    # Create coordinate grids
    y_grid, x_grid = np.ogrid[:h, :w]
    y_grid = y_grid.astype(np.float64)
    x_grid = x_grid.astype(np.float64)

    # Extract SMA values and intensities for interpolation
    sma_values = np.array([iso["sma"] for iso in sorted_isos])
    intens_values = np.array([iso["intens"] for iso in sorted_isos])

    # Create intensity interpolator
    if len(sma_values) == 1:
        # Only one isophote - use constant value within SMA, fill outside
        sma_single = sma_values[0]
        intens_single = intens_values[0]

        def intens_interp(r):
            result = np.where(r <= sma_single, intens_single, fill)
            return result
    elif interp_kind == "log_linear":
        # Linear in log intensity between two rings that are both positive; linear in
        # intensity in any interval that touches a ring with intensity <= 0 (noisy
        # outskirts of sky-subtracted images), and at the two boundaries.
        linear_interp = interp1d(
            sma_values, intens_values, kind="linear", bounds_error=False, fill_value=(intens_values[0], fill)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            log_values = np.where(intens_values > 0, np.log(intens_values), np.nan)
        log_interp = interp1d(sma_values, log_values, kind="linear", bounds_error=False, fill_value=np.nan)

        def intens_interp(r):
            out = np.exp(log_interp(r))
            return np.where(np.isfinite(out), out, linear_interp(r))
    else:
        # Interpolate, with boundary handling
        intens_interp = interp1d(
            sma_values,
            intens_values,
            kind=interp_kind,
            bounds_error=False,
            fill_value=(intens_values[0], fill),
        )

    # For each pixel, we need to:
    # 1. Find the local geometry (x0, y0, eps, pa) at that elliptical radius
    # 2. Compute elliptical radius
    # 3. Interpolate intensity

    # To handle varying geometry, we'll process the image in annular regions
    # and use interpolated geometry for each region

    # Interpolate geometry parameters
    x0_interp = interp1d(
        sma_values,
        [iso["x0"] for iso in sorted_isos],
        kind="linear",
        bounds_error=False,
        fill_value=([iso["x0"] for iso in sorted_isos][0], [iso["x0"] for iso in sorted_isos][-1]),
    )
    y0_interp = interp1d(
        sma_values,
        [iso["y0"] for iso in sorted_isos],
        kind="linear",
        bounds_error=False,
        fill_value=([iso["y0"] for iso in sorted_isos][0], [iso["y0"] for iso in sorted_isos][-1]),
    )
    eps_interp = interp1d(
        sma_values,
        [iso["eps"] for iso in sorted_isos],
        kind="linear",
        bounds_error=False,
        fill_value=([iso["eps"] for iso in sorted_isos][0], [iso["eps"] for iso in sorted_isos][-1]),
    )
    pa_raw = np.array([iso["pa"] for iso in sorted_isos])
    pa_unwrapped = np.unwrap(pa_raw, period=np.pi)
    pa_interp = interp1d(
        sma_values, pa_unwrapped, kind="linear", bounds_error=False, fill_value=(pa_unwrapped[0], pa_unwrapped[-1])
    )

    x_pixels, y_pixels = np.broadcast_arrays(x_grid, y_grid)

    def ellipse_frame(s, select=Ellipsis):
        """Rotated offsets and eps of the pixels ``select`` in the geometry interpolated at radius ``s``."""
        dx = x_pixels[select] - x0_interp(s)
        dy = y_pixels[select] - y0_interp(s)
        pa_s = pa_interp(s)
        x_rot = dx * np.cos(pa_s) + dy * np.sin(pa_s)
        y_rot = -dx * np.sin(pa_s) + dy * np.cos(pa_s)
        return x_rot, y_rot, np.clip(eps_interp(s), 0, 0.99)  # clip: avoid division by zero for eps ~= 1

    def radius_at(s, select=Ellipsis):
        x_rot, y_rot, eps_s = ellipse_frame(s, select)
        return np.sqrt(x_rot**2 + (y_rot / (1.0 - eps_s)) ** 2)

    # Each pixel's radius r solves r = R(r), its elliptical radius in the geometry
    # interpolated at r. Fixed-point steps from the outer ring's geometry converge where the
    # geometry varies slowly with radius.
    sma_max = sma_values[-1]
    r_outer = radius_at(np.full((h, w), sma_max))
    r_ell = r_outer
    for _ in range(MAX_FIXED_POINT_STEPS):
        r_ell_new = radius_at(r_ell)
        converged = np.max(np.abs(r_ell_new - r_ell)) < radius_tolerance
        r_ell = r_ell_new
        if converged:
            break
    # The frame (and with it the harmonic angle) is the one at the final radius.
    x_rot, y_rot, eps_safe = ellipse_frame(r_ell)

    # Where it twists fast (bars, spiral cores: about 20 % of the inner zone of SGA-2020
    # spirals) the steps oscillate and leave a radius that no ring passes through. A root
    # always exists below the last ring: g(s) = R(s) - s is positive at s = 0 and not
    # positive at s = sma_max for a pixel inside it, so those pixels are bisected. Pixels
    # outside the last ring keep R(sma_max), the outer geometry's radius.
    # ponytail: where rings cross, several radii are consistent and bisection returns one;
    # averaging the intensity over all of them (what photutils' painting does) is the
    # upgrade if crossing rings matter.
    residual = np.sqrt(x_rot**2 + (y_rot / (1.0 - eps_safe)) ** 2) - r_ell
    unsolved = (np.abs(residual) > radius_tolerance) & (r_outer <= sma_max)
    if unsolved.any():
        low = np.zeros(int(unsolved.sum()))
        high = np.full_like(low, sma_max)
        while np.max(high - low) > radius_tolerance:
            mid = 0.5 * (low + high)
            outside = radius_at(mid, unsolved) > mid
            low, high = np.where(outside, mid, low), np.where(outside, high, mid)
        r_ell[unsolved] = 0.5 * (low + high)
        x_rot[unsolved], y_rot[unsolved], eps_safe[unsolved] = ellipse_frame(r_ell[unsolved], unsolved)

    # Apply harmonic deviations if requested
    if use_harmonics and harmonic_orders and len(sorted_isos) >= 2:
        # Check if any harmonic coefficients are present
        has_harmonics = any(f"a{n}" in iso for n in harmonic_orders for iso in sorted_isos)

        if has_harmonics:
            # Determine angle space: eccentric anomaly (ψ) or position angle (φ)
            # If use_eccentric_anomaly is None, auto-detect from isophote results
            ea_mode = use_eccentric_anomaly
            if ea_mode is None:
                ea_mode = any(iso.get("use_eccentric_anomaly", False) for iso in sorted_isos)

            if ea_mode:
                # Eccentric anomaly: ψ = arctan2(y_rot / (1 - eps), x_rot)
                # This matches the angle space used during fitting in EA mode
                theta = np.arctan2(y_rot / (1.0 - eps_safe), x_rot)
            else:
                # Position angle: φ = arctan2(y_rot, x_rot)
                theta = np.arctan2(y_rot, x_rot)

            # Each ring's a_n, b_n refer to its own ``pa``; theta below is measured
            # in the frame of ``pa_unwrapped``, which can differ from that ``pa`` by
            # a multiple of pi (every ring outward of a > pi/2 jump is rotated). The
            # ellipse is the same, but sin(n*theta) and cos(n*theta) change by
            # (-1)**n per pi, so the odd-order coefficients of a ring rotated by an
            # odd number of half-turns must be negated before interpolation.
            # Without this, one inner-ring pa flip renders a3, b3 with the wrong
            # sign over the whole galaxy outside it.
            pa_half_turns = np.rint((pa_unwrapped - pa_raw) / np.pi).astype(int)

            harm_coeffs = {}
            for n in harmonic_orders:
                an_key, bn_key = f"a{n}", f"b{n}"
                if any(an_key in iso for iso in sorted_isos):
                    frame_sign = np.where((n % 2 == 1) & (pa_half_turns % 2 != 0), -1.0, 1.0)
                    an_values = np.array([iso.get(an_key, 0.0) for iso in sorted_isos])
                    bn_values = np.array([iso.get(bn_key, 0.0) for iso in sorted_isos])
                    an_values = frame_sign * np.where(np.isfinite(an_values), an_values, 0.0)
                    bn_values = frame_sign * np.where(np.isfinite(bn_values), bn_values, 0.0)
                    harm_coeffs[n] = (an_values, bn_values)

            if harmonic_min_snr > 0:
                uncut = []
                for n, (an_values, bn_values) in harm_coeffs.items():
                    if not all(f"a{n}_err" in iso and f"b{n}_err" in iso for iso in sorted_isos):
                        uncut.append(n)
                        continue
                    a_err = np.array([iso[f"a{n}_err"] for iso in sorted_isos], dtype=float)
                    b_err = np.array([iso[f"b{n}_err"] for iso in sorted_isos], dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        snr = np.hypot(an_values, bn_values) / np.sqrt(0.5 * (a_err**2 + b_err**2))
                    significant = snr >= harmonic_min_snr  # NaN (0/0, non-finite error) is withheld
                    harm_coeffs[n] = (np.where(significant, an_values, 0.0), np.where(significant, bn_values, 0.0))
                if uncut:
                    warnings.warn(
                        f"build_isoster_model: harmonic errors missing for order(s) {uncut}; "
                        "drawn without the harmonic_min_snr cut",
                        stacklevel=2,
                    )

            # A ring whose summed amplitude sum_n hypot(a_n, b_n) reaches 1 can set
            # dr/r >= 1 at some angle, i.e. a corrected radius <= 0 that would draw
            # the central intensity in the outskirts. Such a ring is not a small
            # perturbation of an ellipse, so its harmonics are dropped. Linear
            # interpolation between rings below the bound stays below it, so every
            # pixel's corrected radius remains positive.
            amplitude_sum = sum(np.hypot(an_values, bn_values) for an_values, bn_values in harm_coeffs.values())
            invalid_rings = np.asarray(amplitude_sum >= 1.0)
            if invalid_rings.any():
                warnings.warn(
                    f"build_isoster_model: ignoring harmonics on {int(invalid_rings.sum())} ring(s) "
                    "whose summed harmonic amplitude is >= 1",
                    stacklevel=2,
                )

            # Create interpolators for harmonic coefficients
            harm_interps = {}
            for n, (an_values, bn_values) in harm_coeffs.items():
                an_values = np.where(invalid_rings, 0.0, an_values)
                bn_values = np.where(invalid_rings, 0.0, bn_values)
                harm_interps[n] = (
                    interp1d(
                        sma_values,
                        an_values,
                        kind="linear",
                        bounds_error=False,
                        fill_value=(an_values[0], an_values[-1]),
                    ),
                    interp1d(
                        sma_values,
                        bn_values,
                        kind="linear",
                        bounds_error=False,
                        fill_value=(bn_values[0], bn_values[-1]),
                    ),
                )

            # Compute harmonic deviation: Δr/r = Σₙ [aₙ·sin(nθ) + bₙ·cos(nθ)]
            # The harmonic coefficients are already normalized by (gradient * sma)
            # so Δr = (aₙ * sma) * sin(nθ) + (bₙ * sma) * cos(nθ)
            # and Δr/r = aₙ * sin(nθ) + bₙ * cos(nθ)
            r_ell_flat = r_ell.ravel()
            dr_over_r = np.zeros_like(r_ell_flat)

            for n, (an_interp, bn_interp) in harm_interps.items():
                an_local = an_interp(r_ell_flat)
                bn_local = bn_interp(r_ell_flat)
                theta_flat = theta.ravel()
                dr_over_r += an_local * np.sin(n * theta_flat) + bn_local * np.cos(n * theta_flat)

            dr_over_r = dr_over_r.reshape(r_ell.shape)

            # Apply harmonic correction to elliptical radius
            # If deviation is positive (isophote bulges out), the effective radius
            # is smaller to get higher intensity at that location
            r_ell_corrected = r_ell * (1.0 - dr_over_r)
            r_ell_corrected = np.clip(r_ell_corrected, 0, np.max(sma_values) * 2)

            # Interpolate intensity at corrected radius
            model_flat = intens_interp(r_ell_corrected.ravel())
            model = model_flat.reshape(image_shape)
        else:
            # No harmonics available, use basic interpolation
            model_flat = intens_interp(r_ell.ravel())
            model = model_flat.reshape(image_shape)
    else:
        # Harmonics disabled or insufficient isophotes
        model_flat = intens_interp(r_ell.ravel())
        model = model_flat.reshape(image_shape)

    # The central-pixel row (sma == 0) is the one directly measured pixel value;
    # it must be written after the interpolated model so it is not overwritten.
    central_iso = [iso for iso in isophote_results if iso["sma"] == 0]
    if central_iso and np.isfinite(central_iso[0]["intens"]):
        iso = central_iso[0]
        x0, y0 = int(np.round(iso["x0"])), int(np.round(iso["y0"]))
        if 0 <= y0 < h and 0 <= x0 < w:
            model[y0, x0] = iso["intens"]

    return model


# Keep old name as alias for backward compatibility
def build_ellipse_model(image_shape, isophote_results, fill=0.0):
    """
    Legacy name for build_isoster_model().

    .. deprecated::
        Use build_isoster_model() instead. Will be removed in 2.0.0.
    """
    import warnings

    warnings.warn(
        "build_ellipse_model() is deprecated, use build_isoster_model() instead", DeprecationWarning, stacklevel=2
    )
    return build_isoster_model(image_shape, isophote_results, fill=fill)
