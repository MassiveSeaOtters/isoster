import warnings

import numpy as np

# Shared helpers (re-imported here for backward compatibility — historical
# call sites and external code continue to access them at the original
# ``isoster.fitting._prepare_mask_float`` / ``._tikhonov_alpha`` paths).
# Single source of truth lives in ``isoster._shared``.
from ._shared import (  # noqa: F401
    _prepare_mask_float,
    _ring_statistic_and_variance,
    _std,
    _tikhonov_alpha,
    _var,
    _weighted_mean_variance,
)
from .config import IsosterConfig
from .intensity_error import intensity_error_with_geometry

# Import numba-accelerated kernels (with numpy fallback)
from .numba_kernels import (
    build_harmonic_matrix,
    clip_ring_values,
    harmonic_model,
    harmonic_pair_fit,
    read_clipped_ring_samples,
    ring_iteration,
)
from .sampling import extract_isophote_data, ring_sample_count


def compute_central_regularization_penalty(current_geom, previous_geom, sma, config):
    """
    Penalty for geometry changes between consecutive rings in the central region.

    Returns ``lambda_c(sma) * sum_p w_p * dp^2`` with
    ``lambda_c(sma) = central_reg_strength * exp(-(sma / central_reg_sma_threshold)^2)``
    and ``dp`` the change from the previous ring in pixels (center), dimensionless
    (eps) and radians (PA). The value carries no flux units: the caller multiplies it
    by the ring's harmonic-amplitude noise before adding it to the amplitude that
    ranks the iterations, so the fit does not depend on the image's flux units.

    Args:
        current_geom (dict): Current geometry {'x0', 'y0', 'eps', 'pa'}
        previous_geom (dict): Previous isophote geometry (or None)
        sma (float): Current semi-major axis
        config (IsosterConfig): Configuration with regularization parameters

    Returns:
        float: Penalty in units of the harmonic-amplitude noise.
    """
    if not config.use_central_regularization:
        return 0.0

    if previous_geom is None:
        return 0.0

    # Regularization strength decays exponentially from center
    # λ(sma) = max_strength * exp(-(sma/threshold)²)
    lambda_sma = config.central_reg_strength * np.exp(-((sma / config.central_reg_sma_threshold) ** 2))

    # No regularization beyond 3× threshold
    if lambda_sma < 1e-6:
        return 0.0

    weights = config.central_reg_weights

    # Compute changes from previous isophote
    delta_eps = current_geom["eps"] - previous_geom["eps"]
    delta_pa = current_geom["pa"] - previous_geom["pa"]

    # Handle PA wrap-around (force to [-π, π])
    delta_pa = ((delta_pa + np.pi) % (2 * np.pi)) - np.pi

    delta_x0 = current_geom["x0"] - previous_geom["x0"]
    delta_y0 = current_geom["y0"] - previous_geom["y0"]

    # Penalty: λ(sma) * weighted sum of squared changes
    penalty = lambda_sma * (
        weights.get("eps", 1.0) * delta_eps**2
        + weights.get("pa", 1.0) * delta_pa**2
        + weights.get("center", 1.0) * (delta_x0**2 + delta_y0**2)
    )

    return penalty


#: Fewest usable samples a ring needs after clipping: one more than the five
#: terms of the geometry fit. Fewer give stop code 3, in free and forced fits.
MIN_RING_SAMPLES = 6

# Built once: forced photometry is called per isophote, and constructing a
# Pydantic model in that loop would be wasteful.
_DEFAULT_GRADIENT_CONFIG = IsosterConfig()


def extract_forced_photometry(
    image,
    mask,
    x0,
    y0,
    sma,
    eps,
    pa,
    integrator="mean",
    sclip=3.0,
    nclip=0,
    use_eccentric_anomaly=False,
    config=None,
    variance_map=None,
    variance_map_prepared=False,
    sampling_image=None,
    interpolation_order=1,
    sclip_low=None,
    sclip_high=None,
):
    """
    Extract forced photometry at a single SMA without fitting.

    This is used for template-based forced mode where geometry is predetermined.
    Ring intensities and the gradient are read from ``sampling_image`` (the raw image,
    or its cubic spline coefficients from :func:`isoster.sampling.prepare_sampling_image`)
    with ``interpolation_order``, exactly as a free fit would; aperture photometry keeps
    reading ``image``.

    Args:
        image (np.ndarray): Input image.
        mask (np.ndarray): Bad pixel mask.
        x0, y0 (float): Center coordinates.
        sma (float): Semi-major axis length.
        eps (float): Ellipticity.
        pa (float): Position angle in radians.
        integrator (str): 'mean' or 'median'.
        sclip (float): Sigma clipping threshold.
        nclip (int): Number of sigma clipping iterations.
        sclip_low, sclip_high (float, optional): Lower / upper thresholds that replace
            ``sclip`` on that side, as in a free fit (ignored before 1.6.0).
        use_eccentric_anomaly (bool): Whether to use eccentric anomaly sampling mode.
        config (IsosterConfig, optional): Configuration object. When provided,
            harmonic keys are only included if compute_deviations or
            simultaneous_harmonics is enabled, using config.harmonic_orders
            for key names. When None, harmonics default to [3, 4] for
            backward compatibility.

    Returns:
        dict: Isophote structure with intensity from the target image.
    """
    # Determine whether to include harmonic keys and which orders
    if config is not None:
        include_harmonics = config.compute_deviations or config.simultaneous_harmonics
        harmonic_orders = config.harmonic_orders if include_harmonics else []
    else:
        # Backward compatibility: include default [3, 4] when called without config
        include_harmonics = True
        harmonic_orders = [3, 4]

    def _unmeasured_harmonic_fields(orders):
        """Harmonic keys for a ring that could not be measured.

        NaN rather than 0.0 on purpose: zero is also the correct answer for a
        perfect ellipse, so a zero placeholder is indistinguishable from a
        genuine null result. NaN also propagates instead of silently biasing
        any average taken over a profile.
        """
        fields = {}
        for order in orders:
            fields[f"a{order}"] = np.nan
            fields[f"b{order}"] = np.nan
            fields[f"a{order}_err"] = np.nan
            fields[f"b{order}_err"] = np.nan
        return fields

    if sampling_image is None:
        sampling_image = image

    # Sample along the ellipse
    data = extract_isophote_data(
        sampling_image,
        mask,
        x0,
        y0,
        sma,
        eps,
        pa,
        use_eccentric_anomaly=use_eccentric_anomaly,
        variance_map=variance_map,
        variance_map_prepared=variance_map_prepared,
        interpolation_order=interpolation_order,
    )
    phi = data.angles  # position angle or eccentric anomaly depending on mode
    intens = data.intens
    variances = data.variances

    if len(intens) == 0:
        result = {
            "x0": x0,
            "y0": y0,
            "eps": eps,
            "pa": pa,
            "sma": sma,
            "intens": np.nan,
            "rms": np.nan,
            "intens_err": np.nan,
            "intens_err_with_geometry": np.nan,
            "usable_fraction": 0.0,
            "x0_err": 0.0,
            "y0_err": 0.0,
            "eps_err": 0.0,
            "pa_err": 0.0,
            "tflux_e": np.nan,
            "tflux_c": np.nan,
            "npix_e": 0,
            "npix_c": 0,
            "stop_code": 3,
            "niter": 0,
            "valid": False,
        }
        if include_harmonics:
            result.update(_unmeasured_harmonic_fields(harmonic_orders))
        return result

    # Sigma clipping (clip variances in lockstep when present)
    n_clipped = 0
    if nclip > 0:
        if variances is not None:
            phi, intens, n_clipped, variances = sigma_clip(
                phi, intens, sclip, nclip, sclip_low, sclip_high, extra_arrays=[variances]
            )
        else:
            phi, intens, n_clipped = sigma_clip(phi, intens, sclip, nclip, sclip_low, sclip_high)

    # The same average of the clipped samples as a free fit reports (1.6.0: with a
    # variance map and the median integrator the median, as in a free fit; the
    # weighted mean before).
    rms = np.std(intens)
    intensity, intens_err = _ring_average(
        intens, variances, integrator, rms, config.sigma_bg if config is not None else None
    )
    if variances is None and len(intens) < 2:
        # One sample has no scatter to measure; 0.0 would read as certainty.
        intens_err = np.nan
    # The geometry is given, not fitted: only the samples' shared pixels enter
    # (intensity_error_with_geometry with nothing free), on the same clipped samples.
    intens_err_fixed, intens_err_geometry = intensity_error_with_geometry(
        sampling_image.shape,
        interpolation_order,
        {"x0": x0, "y0": y0, "sma": sma, "eps": eps, "pa": pa},
        phi,
        intens,
        variances=variances,
        variance_map=variance_map,
        use_eccentric_anomaly=use_eccentric_anomaly,
        integrator=integrator,
        free=(False, False, False),
        noise_floor=config.sigma_bg if config is not None else None,
    )

    # Like a free fit, a ring needs MIN_RING_SAMPLES usable samples after clipping
    # (stop code 3 otherwise). Its statistic is still reported, from the samples
    # there are, but the ring is flagged and its harmonics are not measured.
    too_few_samples = len(intens) < MIN_RING_SAMPLES

    result = {
        "x0": x0,
        "y0": y0,
        "eps": eps,
        "pa": pa,
        "sma": sma,
        "intens": intensity,
        "rms": rms,
        "intens_err": intens_err,
        "intens_err_with_geometry": intens_err_geometry,
        "usable_fraction": len(intens) / ring_sample_count(sma),
        "x0_err": 0.0,
        "y0_err": 0.0,
        "eps_err": 0.0,
        "pa_err": 0.0,
        "tflux_e": np.nan,
        "tflux_c": np.nan,
        "npix_e": 0,
        "npix_c": 0,
        "stop_code": 3 if too_few_samples else 0,
        "niter": 0,
        "valid": not too_few_samples,
        # The model renderer reads this to draw the harmonics in the basis they were fitted in.
        "use_eccentric_anomaly": use_eccentric_anomaly,
    }

    # Higher-order harmonics. The geometry is fixed here, but the harmonic
    # solve is the same one the free path runs after convergence, and it needs
    # the same Bender denominator (sma * |dI/da|) -- so a radial gradient has
    # to be measured even though nothing is being fitted.
    debug = bool(getattr(config, "debug", False)) if config is not None else False
    gradient = None
    gradient_error = None
    # Build the gradient's configuration from the *effective arguments*,
    # not from the config object. The current ring was sampled and reduced
    # according to `integrator` and `use_eccentric_anomaly` as passed; a
    # comparison ring following different settings would make the Bender
    # numerator and denominator describe two different ring statistics.
    # Only the radial-step settings, which have no argument, come from
    # config.
    gradient_config = {
        "astep": getattr(config, "astep", _DEFAULT_GRADIENT_CONFIG.astep),
        "linear_growth": getattr(config, "linear_growth", _DEFAULT_GRADIENT_CONFIG.linear_growth),
        "integrator": integrator,
        "use_eccentric_anomaly": use_eccentric_anomaly,
        # Read by compute_gradient and compute_harmonic_gradient: their rings are clipped
        # as this ring was.
        "sclip": sclip,
        "nclip": nclip,
        "sclip_low": sclip_low,
        "sclip_high": sclip_high,
    }
    if debug:
        # The one-sided gradient a free fit would use here, for the diagnostic
        # columns only; it normalizes nothing.
        gradient, gradient_error = compute_gradient(
            sampling_image,
            mask,
            {"x0": x0, "y0": y0, "sma": sma, "eps": eps, "pa": pa},
            gradient_config,
            # Same shape the free path passes, built from the same
            # post-clipping arrays the harmonic solve uses.
            current_data=((phi, intens, variances) if variances is not None else (phi, intens)),
            variance_map=variance_map,
            variance_map_prepared=variance_map_prepared,
            interpolation_order=interpolation_order,
        )

    harmonic_gradient = None
    if include_harmonics and too_few_samples:
        result.update(_unmeasured_harmonic_fields(harmonic_orders))
    elif include_harmonics:
        # The Bender denominator is the centred gradient measured for that
        # purpose (see compute_harmonic_gradient), the same one the free fit
        # uses, on rings read and clipped the way this ring was (gradient_config
        # carries sclip and nclip). It returns None when it cannot be measured, and
        # the harmonics are then NaN: there is no fallback number that could
        # pass for a measurement.
        harmonic_gradient = compute_harmonic_gradient(
            sampling_image,
            mask,
            {"x0": x0, "y0": y0, "sma": sma, "eps": eps, "pa": pa},
            gradient_config,
            variance_map=variance_map,
            variance_map_prepared=variance_map_prepared,
            interpolation_order=interpolation_order,
        )
        if harmonic_gradient is None:
            result.update(_unmeasured_harmonic_fields(harmonic_orders))
        else:
            for order in harmonic_orders:
                a_n, b_n, a_err, b_err, deviation_status = compute_deviations(
                    phi, intens, sma, harmonic_gradient, order, variances=variances, return_status=True
                )
                if deviation_status != DEVIATIONS_MEASURED:
                    # Singular and underdetermined solves also return zeros,
                    # and zero is the right answer for a perfect ellipse.
                    result.update(_unmeasured_harmonic_fields([order]))
                    continue
                result[f"a{order}"] = a_n
                result[f"b{order}"] = b_n
                result[f"a{order}_err"] = a_err
                result[f"b{order}_err"] = b_err

    if debug:
        result.update(
            {
                # As in a free fit: samples kept, and samples removed by clipping.
                "ndata": len(intens),
                "nflag": int(n_clipped),
                "intens_err_fixed_geometry": intens_err_fixed,
                "intens_fit_intercept": np.nan,  # no harmonic fit of the intensity here
                "grad": gradient if gradient is not None else np.nan,
                "grad_error": gradient_error if gradient_error is not None else np.nan,
                "grad_r_error": (
                    abs(gradient_error / gradient)
                    if (gradient_error is not None and gradient is not None and gradient < 0)
                    else np.nan
                ),
                "grad_harmonic": harmonic_gradient if harmonic_gradient is not None else np.nan,
            }
        )
    return result


def fit_first_and_second_harmonics(phi, intensity, variances=None):
    """
    Fit the 1st and 2nd harmonics to the intensity profile.

    The model is:
    y = y0 + A1*sin(E) + B1*cos(E) + A2*sin(2E) + B2*cos(2E)

    When variances are provided, uses Weighted Least Squares (WLS) with
    weights = 1/variance, giving exact covariance without residual scaling.

    Args:
        phi (np.ndarray): eccentric anomaly angles.
        intensity (np.ndarray): sampled intensity values.
        variances (np.ndarray, optional): per-pixel variance values for WLS.

    Returns:
        tuple: (coeffs, ata_inv)
            coeffs: array of [y0, A1, B1, A2, B2]
            ata_inv: inverse covariance matrix.
                OLS: (A^T A)^-1 (needs residual scaling for true covariance)
                WLS: (A^T W A)^-1 (exact covariance, no scaling needed)
    """
    # Use numba-accelerated design matrix construction
    A = build_harmonic_matrix(phi)

    try:
        if variances is not None:
            weights = 1.0 / variances
            AW = A * weights[:, None]
            ATWA = AW.T @ A
            ATWy = AW.T @ intensity
            coeffs = np.linalg.solve(ATWA, ATWy)
            ata_inv = np.linalg.inv(ATWA)
            return coeffs, ata_inv

        coeffs, residuals, rank, s = np.linalg.lstsq(A, intensity, rcond=None)

        # Compute covariance matrix (A^T * A)^-1
        # This is used for parameter error estimation later
        ata_inv = np.linalg.inv(np.dot(A.T, A))
        return coeffs, ata_inv
    except np.linalg.LinAlgError:
        return np.array([np.mean(intensity), 0.0, 0.0, 0.0, 0.0]), None


def harmonic_function(phi, coeffs):
    """
    Evaluate harmonic model at given angles.

    Uses numba-accelerated implementation when available for better performance.
    """
    return harmonic_model(phi, coeffs)


def sigma_clip(phi, intens, sclip=3.0, nclip=0, sclip_low=None, sclip_high=None, extra_arrays=None):
    """Perform iterative sigma clipping on intensity data.

    Args:
        phi: Angle array to clip in parallel with intens.
        intens: Intensity array used for computing clip thresholds.
        sclip: Symmetric sigma threshold (used if sclip_low/sclip_high not set).
        nclip: Number of clipping iterations (0 = no clipping).
        sclip_low: Lower sigma threshold (overrides sclip).
        sclip_high: Upper sigma threshold (overrides sclip).
        extra_arrays: Optional list of additional arrays to clip with the same mask.
            Each must have the same length as phi/intens.

    Returns:
        tuple: (phi_clipped, intens_clipped, total_clipped) when extra_arrays is None.
            (phi_clipped, intens_clipped, total_clipped, *extra_clipped) when extra_arrays
            is provided.
    """
    if nclip <= 0:
        if extra_arrays:
            return phi, intens, 0, *extra_arrays
        return phi, intens, 0

    s_low = sclip_low if sclip_low is not None else sclip
    s_high = sclip_high if sclip_high is not None else sclip

    phi_c = phi.copy()
    intens_c = intens.copy()
    extras_c = [a.copy() for a in extra_arrays] if extra_arrays else []
    total_clipped = 0

    for _ in range(nclip):
        if len(intens_c) < 3:
            break
        mean = np.add.reduce(intens_c) / intens_c.size  # np.mean without its wrapper
        std = _std(intens_c)

        lower = mean - s_low * std
        upper = mean + s_high * std

        mask = (intens_c >= lower) & (intens_c <= upper)
        n_clipped = len(intens_c) - np.count_nonzero(mask)

        if n_clipped == 0:
            break

        total_clipped += n_clipped
        phi_c = phi_c[mask]
        intens_c = intens_c[mask]
        extras_c = [a[mask] for a in extras_c]

    if extras_c:
        return phi_c, intens_c, total_clipped, *extras_c
    return phi_c, intens_c, total_clipped


def compute_parameter_errors(
    phi,
    intens,
    x0,
    y0,
    sma,
    eps,
    pa,
    gradient,
    gradient_error=None,
    cov_matrix=None,
    coeffs=None,
    var_residual_floor=None,
    use_exact_covariance=False,
    residual_variance=None,
):
    """Compute parameter errors based on the covariance matrix of harmonic coefficients.

    Args:
        phi: Angles array. Must be in the same angular coordinate the coefficients
            were fitted in: the eccentric anomaly psi under EA sampling, the polar
            angle otherwise. Only used to rebuild a residual model when
            ``residual_variance`` is not supplied (and to re-fit when ``coeffs``
            is None), so callers that fit in psi must either pass psi here or
            supply ``residual_variance`` directly.
        intens: Intensity array
        x0, y0, sma, eps, pa: Geometry parameters
        gradient: Intensity gradient
        gradient_error: Uncertainty in the intensity gradient (optional)
        cov_matrix: Covariance matrix from harmonic fit (optional)
        coeffs: Harmonic coefficients [y0, A1, B1, A2, B2] (optional, avoids re-fitting)
        var_residual_floor: Minimum variance for residuals (optional, e.g. sigma_bg^2)
        use_exact_covariance: If True (WLS mode), skip residual-variance scaling and
            use cov_matrix directly as the parameter covariance.
        residual_variance: Residual variance of the *complete* fitted model,
            computed by the caller where the exact design matrix and full
            coefficient vector are still in scope (optional). Supplying it is
            the only correct option when the fitted model has more terms than
            the five geometric ones, because this function only knows how to
            rebuild the five-parameter model and would otherwise count real
            higher-order signal as noise. Pass ``0.0`` when the fit has no
            residual degrees of freedom (as many samples as parameters): the
            returned errors are then zero, meaning "not measurable", which is
            distinct from ``None``, meaning "not supplied, rebuild it".
            Ignored when ``use_exact_covariance`` is True.

    Returns:
        Tuple of (x0_err, y0_err, eps_err, pa_err)
    """
    # No errors without a usable gradient. The test is for zero or a non-finite
    # value only: a fixed floor such as 1e-10 is a flux level, and in small flux
    # units (an image in erg/s/cm^2/Hz, say) it zeroed the errors of real rings.
    if gradient is None or not np.isfinite(gradient) or gradient == 0:
        return 0.0, 0.0, 0.0, 0.0
    # Guard against too few data points for the harmonic model (5 params)
    if len(intens) <= 5:
        return 0.0, 0.0, 0.0, 0.0

    g_err_sq = gradient_error**2 if gradient_error is not None else 0.0
    g_sq = gradient**2

    try:
        # 1. Determine coefficients if not provided
        if coeffs is None:
            if cov_matrix is not None:
                # We have covariance but no coeffs? This shouldn't happen in EFF-2 path
                # but we'll re-fit just in case.
                coeffs, _ = fit_first_and_second_harmonics(phi, intens)
            else:
                # No covariance, no coeffs: use fit_first_and_second_harmonics
                coeffs, cov_matrix = fit_first_and_second_harmonics(phi, intens)

        # 2. Determine covariance
        if cov_matrix is None:
            return 0.0, 0.0, 0.0, 0.0

        if use_exact_covariance:
            # WLS mode: cov_matrix = (A^T W A)^-1 is already the exact covariance
            covariance = cov_matrix
        else:
            # OLS mode: scale by residual variance. Prefer the caller's value,
            # which is the only one that can account for a model with more than
            # the five geometric terms; fall back to rebuilding the five-parameter
            # model for external callers that fit in this same angle basis.
            if residual_variance is not None:
                var_residual = float(residual_variance)
            else:
                n_params = 5
                model = harmonic_function(phi, coeffs)
                var_residual = np.var(intens - model, ddof=n_params)
            if var_residual_floor is not None:
                var_residual = max(var_residual, var_residual_floor)
            covariance = cov_matrix * var_residual
        errors = np.sqrt(np.diagonal(covariance))

        # Parameter error formulas (Corrected to include gradient uncertainty)
        # 1. Harmonic coefficient variances
        sig_a1_sq, sig_b1_sq = errors[1] ** 2, errors[2] ** 2
        sig_a2_sq, sig_b2_sq = errors[3] ** 2, errors[4] ** 2

        # 2. Geometric harmonic amplitudes (A1, B1, A2, B2)
        # indexing matches fit_first_and_second_harmonics: [y0, A1, B1, A2, B2]
        a1, b1 = coeffs[1], coeffs[2]
        a2, b2 = coeffs[3], coeffs[4]

        # 3. Propagated variances for major/minor axis shifts
        # Major axis: Var(B1/g) = (1/g^2) * [Var(B1) + (B1/g)^2 * Var(g)]
        var_major = (sig_b1_sq + (b1**2 / g_sq) * g_err_sq) / g_sq
        # Minor axis: Var(A1*(1-eps)/g) = ((1-eps)^2/g^2) * [Var(A1) + (A1/g)^2 * Var(g)]
        var_minor = ((1.0 - eps) ** 2 / g_sq) * (sig_a1_sq + (a1**2 / g_sq) * g_err_sq)

        x0_err = np.sqrt((var_minor * np.sin(pa) ** 2) + (var_major * np.cos(pa) ** 2))
        y0_err = np.sqrt((var_minor * np.cos(pa) ** 2) + (var_major * np.sin(pa) ** 2))

        # 4. Ellipticity variance
        # Var(eps) = Var(2*(1-eps)*B2 / (a*g))
        #          = (2*(1-eps)/(a*g))^2 * [Var(B2) + (B2/g)^2 * Var(g)]
        var_eps = (2.0 * (1.0 - eps) / (sma * gradient)) ** 2 * (sig_b2_sq + (b2**2 / g_sq) * g_err_sq)
        eps_err = np.sqrt(var_eps)

        # 5. Position angle variance
        if abs(eps) > np.finfo(float).resolution:
            # denom = (1-eps)^2 - 1
            denom = (1.0 - eps) ** 2 - 1.0
            if abs(denom) < 1e-10:
                denom = -1e-10

            # Var(PA) = Var(2*(1-eps)*A2 / (a*g*denom))
            #         = (2*(1-eps)/(a*g*denom))^2 * [Var(A2) + (A2/g)^2 * Var(g)]
            var_pa = (2.0 * (1.0 - eps) / (sma * gradient * denom)) ** 2 * (sig_a2_sq + (a2**2 / g_sq) * g_err_sq)
            pa_err = np.sqrt(var_pa)
        else:
            pa_err = 0.0

        return float(x0_err), float(y0_err), float(eps_err), float(pa_err)
    except (np.linalg.LinAlgError, ValueError) as e:
        # Singular matrix or numerical instability - return zero errors
        warnings.warn(
            f"compute_parameter_errors failed (singular matrix or numerical issue): {e}. Returning zero errors.",
            RuntimeWarning,
        )
        return 0.0, 0.0, 0.0, 0.0
    # Note: Removed broad 'except Exception' - unexpected errors should be raised for debugging


#: ``compute_deviations`` status values, in the same spirit as ``GRADIENT_*``:
#: the failure paths return zeros, and zero is a legitimate measured amplitude
#: for a perfect ellipse.
DEVIATIONS_MEASURED = "measured"
DEVIATIONS_UNDERDETERMINED = "underdetermined"
DEVIATIONS_SINGULAR = "singular"
DEVIATIONS_NO_FACTOR = "zero_normalization_factor"


def _is_float64_vector(array):
    """True for a 1-D array of native float64, the only kind the compiled harmonic fit takes."""
    return isinstance(array, np.ndarray) and array.ndim == 1 and array.dtype == np.float64 and array.dtype.isnative


def _fit_harmonic_pair(phi, intens, order, variances):
    """``(a, b, a_err, b_err)`` of one harmonic order from the compiled fit, or None.

    None when numba is missing, when the inputs are not float64 arrays of one length, and when
    the fit is underdetermined or nearly degenerate: :func:`compute_deviations` then uses
    its own solve, which also decides what such a ring reports.
    """
    if harmonic_pair_fit is None:
        return None
    use_variance = variances is not None
    arrays = (phi, intens, variances) if use_variance else (phi, intens)
    if not all(_is_float64_vector(array) and array.size == intens.size for array in arrays):
        return None
    # Strided arrays (a row of a multi-band stack) are copied, not refused: the result must
    # not depend on how the samples lie in memory.
    arrays = [np.ascontiguousarray(array) for array in arrays]
    *values, usable = harmonic_pair_fit(arrays[0], arrays[1], arrays[-1], use_variance, float(order))
    return values if usable else None


def compute_deviations(phi, intens, sma, gradient, order, variances=None, return_status=False):
    """Compute deviations from perfect ellipticity (higher order harmonics).

    Both paths solve the same least-squares problem: WLS with the exact
    covariance when variances are provided, otherwise OLS with the inverse
    normal equations scaled by the residual variance. The compiled fit
    (``numba_kernels.harmonic_pair_fit``) does it when it can; the explicit
    design-matrix solve below is its reference and takes every other case.

    With ``return_status=True`` a fifth element names how the result was
    obtained. The failure paths return zeros, which cannot be told apart from
    the correct answer for a perfect ellipse; callers that must distinguish
    "measured, and round" from "not measured" should ask for the status.
    """
    try:
        compiled_fit = _fit_harmonic_pair(phi, intens, order, variances)
        if compiled_fit is not None:
            # Laid out as the design-matrix solves return them: constant, sine, cosine.
            coeffs = (np.nan, compiled_fit[0], compiled_fit[1])
            errors = (np.nan, compiled_fit[2], compiled_fit[3])
        elif variances is not None:
            # WLS: explicit weighted solve
            s_n = np.sin(order * phi)
            c_n = np.cos(order * phi)
            A = np.column_stack([np.ones_like(phi), s_n, c_n])
            weights = 1.0 / variances
            AW = A * weights[:, None]
            ATWA = AW.T @ A
            ATWy = AW.T @ intens
            coeffs = np.linalg.solve(ATWA, ATWy)
            ata_inv = np.linalg.inv(ATWA)
            errors = np.sqrt(np.diagonal(ata_inv))
        else:
            # OLS: explicit design-matrix solve with residual-scaled covariance.
            # (Same construction as the WLS branch. Review finding B1:
            # scipy leastsq returns cov_x=None on noise-free data, which used
            # to silently zero out correct coefficients.)
            s_n = np.sin(order * phi)
            c_n = np.cos(order * phi)
            A = np.column_stack([np.ones_like(phi), s_n, c_n])
            coeffs, _, _, _ = np.linalg.lstsq(A, intens, rcond=None)
            ata_inv = np.linalg.inv(A.T @ A)

            model = coeffs[0] + coeffs[1] * s_n + coeffs[2] * c_n
            if len(intens) <= len(coeffs):
                return (0.0, 0.0, 0.0, 0.0, DEVIATIONS_UNDERDETERMINED) if return_status else (0.0, 0.0, 0.0, 0.0)
            var_residual = _var(intens - model, ddof=len(coeffs))
            covariance = ata_inv * var_residual
            errors = np.sqrt(np.diagonal(covariance))

        factor = sma * abs(gradient)
        if factor == 0:
            return (0.0, 0.0, 0.0, 0.0, DEVIATIONS_NO_FACTOR) if return_status else (0.0, 0.0, 0.0, 0.0)

        a = coeffs[1] / factor
        b = coeffs[2] / factor
        a_err = errors[1] / factor
        b_err = errors[2] / factor

        return (a, b, a_err, b_err, DEVIATIONS_MEASURED) if return_status else (a, b, a_err, b_err)
    except (np.linalg.LinAlgError, ValueError, TypeError) as e:
        warnings.warn(
            f"compute_deviations (order={order}) failed (singular matrix, numerical issue, or degenerate input): {e}. "
            f"Returning zeros.",
            RuntimeWarning,
        )
        return (0.0, 0.0, 0.0, 0.0, DEVIATIONS_SINGULAR) if return_status else (0.0, 0.0, 0.0, 0.0)


def build_isofit_design_matrix(angles, orders):
    """
    Build extended design matrix for ISOFIT simultaneous harmonic fitting.

    Columns: [1, sin(θ), cos(θ), sin(2θ), cos(2θ), sin(n₁θ), cos(n₁θ), ...]
    First 5 columns are identical to build_harmonic_matrix() output.

    Args:
        angles: Array of angles in radians (ψ in EA mode, φ in regular mode).
        orders: List of higher-order harmonic orders (e.g. [3, 4]).

    Returns:
        Design matrix of shape (n_samples, 5 + 2*len(orders)).
    """
    n = len(angles)
    n_cols = 5 + 2 * len(orders)
    A = np.zeros((n, n_cols))

    # First 5 columns: constant, sin(θ), cos(θ), sin(2θ), cos(2θ)
    A[:, 0] = 1.0
    A[:, 1] = np.sin(angles)
    A[:, 2] = np.cos(angles)
    A[:, 3] = np.sin(2.0 * angles)
    A[:, 4] = np.cos(2.0 * angles)

    # Higher-order columns
    for k, n_order in enumerate(orders):
        A[:, 5 + 2 * k] = np.sin(n_order * angles)
        A[:, 5 + 2 * k + 1] = np.cos(n_order * angles)

    return A


def fit_all_harmonics(angles, intens, orders, variances=None):
    """
    Fit all harmonics simultaneously via least squares (ISOFIT approach).

    Fits the model: I(θ) = I₀ + A₁sin(θ) + B₁cos(θ) + A₂sin(2θ) + B₂cos(2θ)
                          + Σₙ [Aₙsin(nθ) + Bₙcos(nθ)]

    Coefficients layout: [I₀, A₁, B₁, A₂, B₂, A_{n1}, B_{n1}, A_{n2}, B_{n2}, ...]

    When variances are provided, uses WLS with weights = 1/variance.

    Args:
        angles: Angle array in radians.
        intens: Intensity values at each angle.
        orders: List of higher-order harmonic orders (e.g. [3, 4]).
        variances (np.ndarray, optional): per-pixel variance values for WLS.

    Returns:
        (coeffs, ata_inv): coeffs array and inverse of (A^T W A) or (A^T A).
        On failure, returns (zeros, None).
    """
    n_params = 5 + 2 * len(orders)
    A = build_isofit_design_matrix(angles, orders)

    try:
        if variances is not None:
            weights = 1.0 / variances
            AW = A * weights[:, None]
            ATWA = AW.T @ A
            ATWy = AW.T @ intens
            coeffs = np.linalg.solve(ATWA, ATWy)
            ata_inv = np.linalg.inv(ATWA)
            return coeffs, ata_inv

        coeffs, residuals, rank, s = np.linalg.lstsq(A, intens, rcond=None)
        ata_inv = np.linalg.inv(np.dot(A.T, A))
        return coeffs, ata_inv
    except np.linalg.LinAlgError:
        return np.zeros(n_params), None


def evaluate_harmonic_model(angles, coeffs, orders):
    """
    Evaluate the full ISOFIT harmonic model at given angles.

    Model: I(θ) = I₀ + A₁sin(θ) + B₁cos(θ) + A₂sin(2θ) + B₂cos(2θ)
                + Σₙ [Aₙsin(nθ) + Bₙcos(nθ)]

    When orders is empty, this is equivalent to harmonic_function() (5-param model).

    Args:
        angles: Array of angles in radians.
        coeffs: Full coefficient array from fit_all_harmonics().
        orders: List of higher-order harmonic orders matching the coeffs layout.

    Returns:
        Array of model intensities.
    """
    model = (
        coeffs[0]
        + coeffs[1] * np.sin(angles)
        + coeffs[2] * np.cos(angles)
        + coeffs[3] * np.sin(2.0 * angles)
        + coeffs[4] * np.cos(2.0 * angles)
    )

    for k, n_order in enumerate(orders):
        model += coeffs[5 + 2 * k] * np.sin(n_order * angles)
        model += coeffs[5 + 2 * k + 1] * np.cos(n_order * angles)

    return model


def fit_higher_harmonics_simultaneous(angles, intens, sma, gradient, orders=None, variances=None):
    """
    Fit multiple higher-order harmonics simultaneously.

    This implements the ISOFIT approach from Ciambur 2015, fitting all higher-order
    harmonics (n >= 3) in a single least squares solve. This accounts for cross-correlations
    between harmonics and provides better error estimates compared to sequential fitting.

    Model: I(θ) = I₀ + Σₙ [Aₙ*sin(nθ) + Bₙ*cos(nθ)]

    The coefficients are normalized by (sma * |gradient|) to give dimensionless
    deviations that can be directly compared across different radii.

    When variances are provided, uses WLS with exact covariance (no residual scaling).

    Args:
        angles: Angle array in radians (ψ in EA mode, φ in regular mode)
        intens: Intensity values at each angle
        sma: Semi-major axis length
        gradient: Radial intensity gradient (should be negative for typical galaxies)
        orders: List of harmonic orders to fit (default [3, 4])
        variances (np.ndarray, optional): per-pixel variance values for WLS.

    Returns:
        dict: {n: (a_n, b_n, a_n_err, b_n_err) for n in orders}
              a_n = sin coefficient / (sma * |gradient|)
              b_n = cos coefficient / (sma * |gradient|)
              Errors are similarly normalized.

    Raises:
        ValueError: If orders is empty or contains invalid values
    """
    if orders is None:
        orders = [3, 4]

    if len(orders) == 0:
        return {}

    if len(intens) < 2 * len(orders) + 1:
        # Not enough data points for the number of parameters
        return {n: (0.0, 0.0, 0.0, 0.0) for n in orders}

    # Build design matrix: [1, sin(n1*θ), cos(n1*θ), sin(n2*θ), cos(n2*θ), ...]
    n_params = 1 + 2 * len(orders)  # intercept + 2 params per harmonic
    A = np.zeros((len(angles), n_params))
    A[:, 0] = 1.0  # constant term

    col_idx = 1
    for n in orders:
        A[:, col_idx] = np.sin(n * angles)
        A[:, col_idx + 1] = np.cos(n * angles)
        col_idx += 2

    try:
        if variances is not None:
            # WLS: exact covariance, no residual scaling
            weights = 1.0 / variances
            AW = A * weights[:, None]
            ATWA = AW.T @ A
            ATWy = AW.T @ intens
            coeffs = np.linalg.solve(ATWA, ATWy)
            ata_inv = np.linalg.inv(ATWA)
            errors = np.sqrt(np.diagonal(ata_inv))
        else:
            # OLS: residual-scaled covariance
            coeffs, residuals, rank, s = np.linalg.lstsq(A, intens, rcond=None)
            ata_inv = np.linalg.inv(np.dot(A.T, A))
            model = np.dot(A, coeffs)
            if len(intens) <= n_params:
                return {n: (0.0, 0.0, 0.0, 0.0) for n in orders}
            var_residual = np.var(intens - model, ddof=n_params)
            covariance = ata_inv * var_residual
            errors = np.sqrt(np.diagonal(covariance))

    except (np.linalg.LinAlgError, ValueError) as e:
        warnings.warn(f"fit_higher_harmonics_simultaneous failed: {e}. Returning zeros.", RuntimeWarning)
        return {n: (0.0, 0.0, 0.0, 0.0) for n in orders}

    # Normalization factor
    factor = sma * abs(gradient) if gradient != 0 else 1.0
    if factor == 0:
        factor = 1.0

    # Extract results for each harmonic order
    result = {}
    col_idx = 1
    err_idx = 1
    for n in orders:
        sin_coeff = coeffs[col_idx]
        cos_coeff = coeffs[col_idx + 1]
        sin_err = errors[err_idx]
        cos_err = errors[err_idx + 1]

        # Normalize by (sma * gradient) to get dimensionless deviations
        a_n = sin_coeff / factor
        b_n = cos_coeff / factor
        a_n_err = sin_err / factor
        b_n_err = cos_err / factor

        result[n] = (a_n, b_n, a_n_err, b_n_err)

        col_idx += 2
        err_idx += 2

    return result


#: ``compute_gradient`` status values. ``MEASURED`` is the only one that
#: licenses using the returned value as a Bender denominator; the others mean a
#: fallback number was substituted so the caller could keep going.
GRADIENT_MEASURED = "measured"
GRADIENT_NO_CURRENT_RING = "empty_current_ring"
GRADIENT_NO_COMPARISON_RING = "empty_comparison_ring"
GRADIENT_SLOPE_GUARD = "slope_guard_fallback"


def _ring_average(intens, variances, integrator, scatter, noise_floor=None):
    """A ring's reported intensity and its error: the average of the samples left after clipping.

    With the median integrator, the median; its error is ``sqrt(pi/2) * scatter / sqrt(N)``
    without a variance map and the median's own variance with one
    (:func:`_ring_statistic_and_variance`). Otherwise the inverse-variance weighted mean
    with error ``1 / sqrt(sum 1/var_i)`` when there are variances, and the plain mean with
    ``scatter / sqrt(N)`` when there are not. ``scatter`` is the rms the caller reports (the
    free fit's residual about the harmonic model; forced photometry's about the mean). On a
    complete ring the mean equals the constant term of the harmonic fit; on a partial
    (masked, clipped or edge) ring it does not, and photutils reports the mean.

    ``noise_floor`` is ``sigma_bg``: without a variance map the noise is the ring's own
    scatter, and ``sigma_bg`` bounds how small that estimate may be, exactly as it bounds
    the residual variance behind the geometry errors and the multi-band intercepts (C20).
    """
    if noise_floor is not None:
        scatter = max(scatter, noise_floor)
    if integrator == "median":
        location = float(np.median(intens))
        if variances is not None:
            return location, float(np.sqrt(_ring_statistic_and_variance(intens, variances, "median")[1]))
        # The median's standard error is sqrt(pi/2) larger than the mean's for Gaussian noise.
        return location, float(scatter / np.sqrt(intens.size) * np.sqrt(np.pi / 2.0))
    if variances is not None:
        weights = 1.0 / variances
        weight_sum = np.add.reduce(weights)
        return float(np.add.reduce(weights * intens) / weight_sum), float(1.0 / np.sqrt(weight_sum))
    return float(np.add.reduce(intens) / intens.size), float(scatter / np.sqrt(intens.size))


_NO_VARIANCES = np.empty(0)
_NO_MASK = np.zeros((1, 1), dtype=np.bool_)


def _read_clipped_ring(
    image,
    mask,
    x0,
    y0,
    sma,
    eps,
    pa,
    use_eccentric_anomaly,
    clip,
    variance_map,
    variance_map_prepared,
    interpolation_order,
):
    """Intensities and variances of one ring, read and sigma-clipped the way a fitted ring is.

    ``clip`` is ``(sclip, nclip, sclip_low, sclip_high)``; the variances are clipped in
    lockstep. Used for the rings :func:`compute_gradient` compares with the fitted ring,
    so that both sides of the difference are the same statistic of the same kind of
    sample set. The read and the clipping run in one compiled call under the same
    conditions as the compiled ring iteration (:func:`_compiled_read_supports`).
    """
    sclip, nclip, sclip_low, sclip_high = clip
    low = sclip_low if sclip_low is not None else sclip
    high = sclip_high if sclip_high is not None else sclip
    if (
        read_clipped_ring_samples is not None
        and not use_eccentric_anomaly
        and 0.0 <= eps < 1.0  # extract_isophote_data rejects any other ellipticity
        and _compiled_read_supports(image, mask, variance_map, variance_map_prepared, interpolation_order)
    ):
        use_variance = variance_map is not None
        intens, variances = read_clipped_ring_samples(
            image,
            interpolation_order,
            mask if mask is not None else _NO_MASK,
            mask is not None,
            variance_map if use_variance else image,
            use_variance,
            float(x0),
            float(y0),
            float(sma),
            float(eps),
            float(pa),
            float(low),
            float(high),
            int(nclip),
        )
        return intens, (variances if use_variance else None)
    data = extract_isophote_data(
        image,
        mask,
        x0,
        y0,
        sma,
        eps,
        pa,
        use_eccentric_anomaly=use_eccentric_anomaly,
        variance_map=variance_map,
        variance_map_prepared=variance_map_prepared,
        interpolation_order=interpolation_order,
    )
    intens, variances = data.intens, data.variances
    if nclip > 0 and clip_ring_values is not None:
        # Compiled, in place: both arrays are fresh copies made by the read.
        use_variance = variances is not None
        count = clip_ring_values(
            intens, variances if use_variance else _NO_VARIANCES, use_variance, float(low), float(high), int(nclip)
        )
        return intens[:count], (variances[:count] if use_variance else None)
    # The rule of sigma_clip, with the same mean and scatter, without its copies of
    # the angle arrays, which a comparison ring does not need.
    for _ in range(nclip):
        if intens.size < 3:
            break
        mean = np.add.reduce(intens) / intens.size
        scatter = _std(intens)
        keep = (intens >= mean - low * scatter) & (intens <= mean + high * scatter)
        if keep.all():
            break
        intens = intens[keep]
        if variances is not None:
            variances = variances[keep]
    return intens, variances


def compute_gradient(
    image,
    mask,
    geometry,
    config,
    previous_gradient=None,
    current_data=None,
    variance_map=None,
    variance_map_prepared=False,
    return_status=False,
    interpolation_order=1,
):
    """Compute the radial intensity gradient.

    Every ring is sigma-clipped with the sclip, nclip, sclip_low and sclip_high of
    ``config``: the ring at ``sma`` and the ring(s) it is compared with. Until 1.6.0
    only the fitted ring was clipped. On a trial ellipse much rounder than a thin
    galaxy, the few bright samples where the ring crosses the disk are exactly the
    ones a 3-sigma clip removes, so a clipped mean was compared with an unclipped one
    and the gradient came out positive (+1.766 instead of -3.394 at true eps 0.9,
    ``outputs/research_edge_on/exp04_clipping_asymmetry.log``).

    Args:
        image: 2D image array
        mask: 2D boolean mask array (True = masked)
        geometry: dict with keys {x0, y0, sma, eps, pa}
        config: dict or IsosterConfig with keys/attrs {astep, linear_growth, integrator,
            use_eccentric_anomaly} and, optionally, the clipping keys {sclip, nclip,
            sclip_low, sclip_high}. A dict without them means no clipping.
        previous_gradient: Previous gradient value for comparison (optional)
        current_data: Cached (phi, intens) tuple, or (phi, intens, variances) when
            variance_map is used, to avoid re-extraction (optional). These are the
            fitted ring's samples *after* clipping; they are not clipped again.
        variance_map: 2D per-pixel variance array (optional). When provided, gradient
            error uses exact per-sample variance instead of scatter-based estimates.

        return_status: When True, return a third element naming how the value
            was obtained. Several failure paths substitute a plausible number
            (``-1.0``, or a scaled previous gradient) so that fitting can
            continue; those are indistinguishable from a measurement by
            inspection, and ``-1.0`` is itself a legal gradient. Callers that
            must not normalize by a fallback should ask for the status rather
            than test the value.

    Returns:
        (gradient, gradient_error), or (gradient, gradient_error, status) when
        ``return_status=True``. ``status`` is one of the ``GRADIENT_*``
        constants; only ``GRADIENT_MEASURED`` reflects two real rings.
    """
    # Unpack geometry
    x0, y0, sma, eps, pa = geometry["x0"], geometry["y0"], geometry["sma"], geometry["eps"], geometry["pa"]

    # Unpack config (dict from fit_isophote, or IsosterConfig in tests)
    _get = config.get if isinstance(config, dict) else lambda k: getattr(config, k)
    step = _get("astep")
    linear_growth = _get("linear_growth")
    integrator = _get("integrator")
    use_eccentric_anomaly = _get("use_eccentric_anomaly")
    if isinstance(config, dict):
        clip = (config.get("sclip", 3.0), config.get("nclip", 0), config.get("sclip_low"), config.get("sclip_high"))
    else:
        clip = (config.sclip, config.nclip, config.sclip_low, config.sclip_high)

    def read_ring(ring_sma):
        return _read_clipped_ring(
            image,
            mask,
            x0,
            y0,
            ring_sma,
            eps,
            pa,
            use_eccentric_anomaly,
            clip,
            variance_map,
            variance_map_prepared,
            interpolation_order,
        )

    var_c = None
    if current_data is not None:
        if len(current_data) == 3:
            phi_c, intens_c, var_c = current_data
        else:
            phi_c, intens_c = current_data
    else:
        intens_c, var_c = read_ring(sma)

    if len(intens_c) == 0:
        fallback = previous_gradient * 0.8 if previous_gradient else -1.0
        return (fallback, None, GRADIENT_NO_CURRENT_RING) if return_status else (fallback, None)

    mean_c, var_mean_c = _ring_statistic_and_variance(intens_c, var_c, integrator)

    if linear_growth:
        gradient_sma = sma + step
    else:
        gradient_sma = sma * (1.0 + step)

    intens_g, var_g = read_ring(gradient_sma)

    if len(intens_g) == 0:
        fallback = previous_gradient * 0.8 if previous_gradient else -1.0
        return (fallback, None, GRADIENT_NO_COMPARISON_RING) if return_status else (fallback, None)

    mean_g, var_mean_g = _ring_statistic_and_variance(intens_g, var_g, integrator)
    delta_r = step if linear_growth else sma * step
    gradient = (mean_g - mean_c) / delta_r

    # The uncertainty comes from the variance of the same ring statistics that
    # produced the gradient, on the same samples. An infinite ring variance
    # means no usable uncertainty rather than an enormous one.
    if np.isfinite(var_mean_c) and np.isfinite(var_mean_g):
        gradient_error = np.sqrt(var_mean_c + var_mean_g) / delta_r
    else:
        gradient_error = None

    if previous_gradient is None:
        previous_gradient = gradient + gradient_error if gradient_error is not None else gradient

    # EFF-1: Early termination if first gradient is reliable
    # Compute relative error to decide if second gradient SMA is needed
    relative_error = (
        abs(gradient_error / gradient)
        if (gradient_error is not None and gradient is not None and gradient != 0)
        else np.inf
    )

    # Skip second gradient if:
    # 1. First gradient looks good (< previous_gradient / 3)
    # 2. OR first gradient is reliable (relative_error < 0.3)
    # relative_error carries the ring-matched gradient_error from above, so a
    # more honest error here can change whether the second baseline is taken.
    need_second_gradient = (gradient >= (previous_gradient / 3.0)) and (relative_error >= 0.3)

    if need_second_gradient:
        if linear_growth:
            gradient_sma_2 = sma + 2 * step
        else:
            gradient_sma_2 = sma * (1.0 + 2 * step)

        intens_g2, var_g2 = read_ring(gradient_sma_2)

        if len(intens_g2) > 0:
            mean_g2, var_mean_g2 = _ring_statistic_and_variance(intens_g2, var_g2, integrator)
            delta_r_2 = 2 * step if linear_growth else sma * 2 * step
            gradient = (mean_g2 - mean_c) / delta_r_2
            if np.isfinite(var_mean_c) and np.isfinite(var_mean_g2):
                gradient_error = np.sqrt(var_mean_c + var_mean_g2) / delta_r_2
            else:
                gradient_error = None

    status = GRADIENT_MEASURED
    if gradient >= (previous_gradient / 3.0):
        gradient = previous_gradient * 0.8
        gradient_error = None
        status = GRADIENT_SLOPE_GUARD

    return (gradient, gradient_error, status) if return_status else (gradient, gradient_error)


def compute_harmonic_gradient(
    image,
    mask,
    geometry,
    config,
    variance_map=None,
    variance_map_prepared=False,
    interpolation_order=1,
):
    """Radial intensity gradient at ``sma`` used to normalize a_n and b_n.

    The stored harmonics are raw amplitudes divided by ``sma * |dI/da|``. This
    is the ``dI/da`` of that division, and of nothing else: the fit keeps its
    own gradient (:func:`compute_gradient`) for the geometry steps, the
    ``maxgerr`` test and the geometry errors.

    It is a centred difference between the rings just inside and just outside
    ``sma`` on the same ellipse, placed symmetrically in log radius::

        (I(sma * (1 + r)) - I(sma / (1 + r))) / (sma * (1 + r) - sma / (1 + r))

    with ``r = astep`` for geometric steps and ``r = astep / sma`` for linear
    ones, so the outer ring is the next radius of the fit's own grid in both
    cases. The log-symmetric pair is exact for a profile falling as 1/a, and on
    Sersic mocks it is 1 to 2 % closer to the true slope than the pair
    ``sma -/+ step``.

    :func:`compute_gradient` uses the photutils rule, the difference between
    ``sma`` and the next ring outward. On a profile that flattens outward (any
    Sersic profile with n >= 1) that one-sided slope is shallower than the
    slope at ``sma``, which made the harmonics too large: 13 % at the effective
    radius of a de Vaucouleurs profile with ``astep=0.1``, more further out.
    The centred difference removes the leading error term. What is left, on
    Sersic mocks with ``astep=0.1``, is below 1 % while the logarithmic slope
    ``-dlnI/dlna`` is under 3 and 2.4 % at most up to 5; beyond that, and for
    larger steps, the slope comes out too steep and the harmonics too small
    (5 % at a slope of 6). As a consequence
    isoster's a_n, b_n are smaller than photutils' by the ratio of the two
    slopes; see docs/03-algorithm.md, "Gradient of the harmonic normalization".

    Both rings are read, clipped and averaged the way the fitted ring is.

    Args:
        image: The array the rings are read from (``sampling_image`` of the fit).
        mask: 2D mask (True = bad pixel) or None.
        geometry: dict with keys {x0, y0, sma, eps, pa}; the reported ellipse.
        config: dict with keys {astep, linear_growth, integrator,
            use_eccentric_anomaly} and, optionally, the sigma-clipping keys
            {sclip, nclip, sclip_low, sclip_high} (no clipping when absent).
        variance_map: Per-pixel variance, used only to drop the samples the
            fit also drops (non-finite or non-positive variance).
        variance_map_prepared, interpolation_order: as in
            :func:`isoster.sampling.extract_isophote_data`.

    Returns:
        float or None: the gradient, or None when it is not a usable
        denominator: a ring is empty or outside the image, or the result is
        not a finite negative number. A caller
        must then report the harmonics as not measured rather than fall back
        on another slope.
    """
    sma = geometry["sma"]
    relative_step = config["astep"] / sma if config["linear_growth"] else config["astep"]
    inner_sma, outer_sma = sma / (1.0 + relative_step), sma * (1.0 + relative_step)

    clip = (config.get("sclip", 3.0), config.get("nclip", 0), config.get("sclip_low"), config.get("sclip_high"))
    ring_values = []
    for ring_sma in (inner_sma, outer_sma):
        intens, _ = _read_clipped_ring(
            image,
            mask,
            geometry["x0"],
            geometry["y0"],
            ring_sma,
            geometry["eps"],
            geometry["pa"],
            config["use_eccentric_anomaly"],
            clip,
            variance_map,
            variance_map_prepared,
            interpolation_order,
        )
        if intens.size == 0:
            return None
        ring_values.append(_ring_statistic_and_variance(intens, None, config["integrator"])[0])

    gradient = (ring_values[1] - ring_values[0]) / (outer_sma - inner_sma)
    return float(gradient) if np.isfinite(gradient) and gradient < 0 else None


def compute_aperture_photometry(image, mask, x0, y0, sma, eps, pa):
    """
    Compute total flux and pixel counts within elliptical and circular apertures.

    This uses a vectorized numpy approach for speed.
    """
    h, w = image.shape

    # Bounding box
    x_min = max(0, int(x0 - sma - 1))
    x_max = min(w, int(x0 + sma + 1))
    y_min = max(0, int(y0 - sma - 1))
    y_max = min(h, int(y0 + sma + 1))

    if x_max <= x_min or y_max <= y_min:
        return 0.0, 0.0, 0, 0

    y, x = np.mgrid[y_min:y_max, x_min:x_max]

    # Circular aperture
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    mask_c = r2 <= sma**2

    # Elliptical aperture
    dx = x - x0
    dy = y - y0
    cos_pa, sin_pa = np.cos(pa), np.sin(pa)
    x_rot = dx * cos_pa + dy * sin_pa
    y_rot = -dx * sin_pa + dy * cos_pa
    sma_pix2 = x_rot**2 + (y_rot / (1.0 - eps)) ** 2
    mask_e = sma_pix2 <= sma**2

    # Data extraction
    data = image[y_min:y_max, x_min:x_max]
    if mask is not None:
        mdata = mask[y_min:y_max, x_min:x_max]
        valid = ~np.asarray(mdata, dtype=bool)  # `~` on an integer mask is bitwise, not logical
    else:
        valid = np.ones_like(data, dtype=bool)

    # fit_image turns infinite pixels into NaN; a direct caller may not have.
    valid &= np.isfinite(data)

    # Calculate metrics
    tflux_c = np.sum(data[mask_c & valid])
    npix_c = np.sum(mask_c & valid)

    tflux_e = np.sum(data[mask_e & valid])
    npix_e = np.sum(mask_e & valid)

    return tflux_e, tflux_c, npix_e, npix_c


def _attach_full_photometry(isophote_result, image, mask):
    """Populate aperture photometry fields in-place for a fitted isophote result."""
    tflux_e, tflux_c, npix_e, npix_c = compute_aperture_photometry(
        image,
        mask,
        isophote_result["x0"],
        isophote_result["y0"],
        isophote_result["sma"],
        isophote_result["eps"],
        isophote_result["pa"],
    )
    isophote_result.update(
        {
            "tflux_e": tflux_e,
            "tflux_c": tflux_c,
            "npix_e": npix_e,
            "npix_c": npix_c,
        }
    )


def _zero_harmonics(geometry, harmonic_orders):
    """Store zero a_n, b_n and errors: the value of a ring with no measured harmonics.

    The free fit reports harmonics only for stop codes 0 and 2 with a relative
    gradient error within ``maxgerr``; otherwise they were normalized by a
    gradient the fit could not measure, and the renderer would draw them.
    In-loop ISOFIT writes them on each improving iteration, so they are cleared
    at the end of ``fit_isophote``. Forced photometry does not use this: it reports
    the measured value, or NaN where the gradient or the solve failed.
    """
    for n in harmonic_orders:
        for key in (f"a{n}", f"b{n}", f"a{n}_err", f"b{n}_err"):
            geometry[key] = 0.0


def _compute_posthoc_harmonics(
    best_geometry, angles, intens, gradient, sma, harmonic_orders, simultaneous_harmonics, variances=None
):
    """Measure the harmonic deviations of the reported ring and store them in best_geometry.

    Called once per ring, after the loop, for stop codes 0 and 2. The samples are
    those of the best iteration, the one whose geometry and intensity the ring
    reports, and ``gradient`` is the one :func:`compute_harmonic_gradient`
    measured on that same ellipse.

    Args:
        best_geometry: Dict to update with harmonic coefficients (mutated in place).
        angles: Best-iteration angles (psi in EA mode, phi otherwise).
        intens: Best-iteration intensities.
        gradient: Gradient of the harmonic normalization.
        sma: Semi-major axis length.
        harmonic_orders: List of harmonic orders to compute (e.g. [3, 4]).
        simultaneous_harmonics: Whether to fit all orders in one solve.
        variances: Best-iteration per-pixel variances (optional, for WLS).
    """
    if simultaneous_harmonics:
        sim_harmonics = fit_higher_harmonics_simultaneous(
            angles, intens, sma, gradient, harmonic_orders, variances=variances
        )
        for n in harmonic_orders:
            an, bn, an_err, bn_err = sim_harmonics.get(n, (0.0, 0.0, 0.0, 0.0))
            best_geometry[f"a{n}"] = an
            best_geometry[f"b{n}"] = bn
            best_geometry[f"a{n}_err"] = an_err
            best_geometry[f"b{n}_err"] = bn_err
    else:
        for n in harmonic_orders:
            an, bn, an_err, bn_err = compute_deviations(angles, intens, sma, gradient, n, variances=variances)
            best_geometry[f"a{n}"] = an
            best_geometry[f"b{n}"] = bn
            best_geometry[f"a{n}_err"] = an_err
            best_geometry[f"b{n}_err"] = bn_err


def _compiled_iteration_supports(array, shape=None):
    """True when ``array`` can be handed to the compiled ring iteration.

    Native float64 only: a float32 image read bilinearly comes back from SciPy
    rounded to float32, which the compiled read would not reproduce.
    """
    return (
        isinstance(array, np.ndarray)
        and array.ndim == 2
        and array.dtype == np.float64
        and array.dtype.isnative
        and (shape is None or array.shape == shape)
    )


def _compiled_read_supports(image, mask, variance_map, variance_map_prepared, interpolation_order):
    """True when the compiled ring reads can take these arrays (see :func:`_compiled_iteration_supports`).

    The mask must be absent or boolean, and a variance map must have been validated by
    ``fit_image`` (unusable entries NaN); both must have the image's shape.
    """
    return (
        interpolation_order in (1, 3)
        and _compiled_iteration_supports(image)
        and (mask is None or (isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == image.shape))
        and (
            variance_map is None or (variance_map_prepared and _compiled_iteration_supports(variance_map, image.shape))
        )
    )


def _store_ring_average(best_geometry, intens, variances, integrator, noise_floor):
    """Store the reported intensity and its error of the best iteration (:func:`_ring_average`).

    Called on every way out of :func:`fit_isophote` that returns the best iteration, like
    :func:`_store_geometry_errors`; ``intens`` is None when no iteration became the best.
    """
    if intens is not None:
        best_geometry["intens"], best_geometry["intens_err"] = _ring_average(
            intens, variances, integrator, best_geometry["rms"], noise_floor
        )


def _store_intensity_error_with_geometry(best_geometry, angles, intens, variances, integrator, design_orders, ring):
    """Store ``intens_err_with_geometry`` (and, in debug, ``intens_err_fixed_geometry``).

    Computed once per ring, like :func:`_store_ring_average`, for the iteration the ring
    reports: its ellipse, its samples after clipping, and the design of its harmonic fit
    (``design_orders``: the extra orders of an ISOFIT ``in_loop`` fit). ``ring`` holds
    what does not change between iterations (see :func:`fit_isophote`). See
    :mod:`isoster.intensity_error`. ``intens`` is None when no iteration became the best.
    """
    if intens is None:
        return
    error_fixed, error_with_geometry = intensity_error_with_geometry(
        ring["shape"],
        ring["order"],
        best_geometry,
        angles,
        intens,
        variances=variances,
        variance_map=ring["variance_map"],
        use_eccentric_anomaly=ring["use_eccentric_anomaly"],
        extra_orders=design_orders,
        integrator=integrator,
        free=ring["free"],
        noise_floor=ring["noise_floor"],
    )
    best_geometry["intens_err_with_geometry"] = error_with_geometry
    if ring["debug"]:
        best_geometry["intens_err_fixed_geometry"] = error_fixed


def _store_geometry_errors(best_geometry, best_error_inputs):
    """Compute the geometry errors of the best iteration and store them in best_geometry.

    ``fit_isophote`` saves the inputs of :func:`compute_parameter_errors` each time an
    iteration becomes the best one and calls this once on every way out that returns that
    iteration, instead of computing errors that a later iteration would overwrite.
    ``best_error_inputs`` is None when errors are switched off; the zeros stay.
    """
    if best_error_inputs is None:
        return
    error_arguments, error_options = best_error_inputs
    errors = compute_parameter_errors(*error_arguments, **error_options)
    for key, value in zip(("x0_err", "y0_err", "eps_err", "pa_err"), errors):
        best_geometry[key] = value


def fit_isophote(
    image,
    mask,
    sma,
    start_geometry,
    config,
    going_inwards=False,
    previous_geometry=None,
    variance_map=None,
    variance_map_prepared=False,
    sampling_image=None,
    interpolation_order=1,
):
    """
    Fit a single isophote with quality control.

    This function performs the iterative harmonic fitting for a single semi-major axis (SMA).

    Args:
        image (np.ndarray): Input image.
        mask (np.ndarray): Bad pixel mask.
        sma (float): Semi-major axis length to fit.
        start_geometry (dict): Initial guess for {'x0', 'y0', 'eps', 'pa'}.
        config (dict or IsosterConfig): Configuration object.
        going_inwards (bool): Flag indicating if the fitting is progressing inwards (affecting gradient checks).
        previous_geometry (dict): Previous isophote geometry for central-region
            regularization (optional). This is the *rolling* previous isophote
            used by compute_central_regularization_penalty.
        variance_map (np.ndarray, optional): 2D per-pixel variance map for WLS fitting.

    Returns:
        dict: The best fitted geometry and metadata for this isophote.
    """
    # The ring reads look the mask up directly, so it needs no float copy; the same
    # array serves aperture photometry (_attach_full_photometry).
    mask_bool = mask
    # Ring intensities are read from ``sampling_image`` (the raw image, or its cubic
    # spline coefficients from prepare_sampling_image); aperture photometry keeps
    # reading raw pixels from ``image``.
    if sampling_image is None:
        sampling_image = image

    # Normalize configuration
    if isinstance(config, IsosterConfig):
        cfg = config
    else:
        cfg = IsosterConfig(**(config or {}))

    # The innermost rings (sampling_cubic_min_sma) and the outermost rings
    # (sampling_cubic_max_sma) may fall back to bilinear reads.
    if interpolation_order != 1 and (sma < cfg.sampling_cubic_min_sma or 0 < cfg.sampling_cubic_max_sma < sma):
        sampling_image, interpolation_order = image, 1
    # What intens_err_with_geometry needs besides the best iteration's samples: how the
    # ring is read, and which geometry parameters the fit moves.
    error_ring = {
        "shape": sampling_image.shape,
        "order": interpolation_order,
        "variance_map": variance_map,
        "use_eccentric_anomaly": cfg.use_eccentric_anomaly,
        "free": (not cfg.fix_center, not cfg.fix_eps, not cfg.fix_pa),
        "noise_floor": cfg.sigma_bg,
        "debug": cfg.debug,
    }

    maxit = cfg.maxit
    conver = cfg.conver
    minit = cfg.minit
    astep = cfg.astep
    linear_growth = cfg.linear_growth
    fix_center = cfg.fix_center
    fix_pa = cfg.fix_pa
    fix_eps = cfg.fix_eps
    sclip = cfg.sclip
    nclip = cfg.nclip
    sclip_low = cfg.sclip_low
    sclip_high = cfg.sclip_high
    fflag = cfg.fflag
    maxgerr = cfg.maxgerr
    debug = cfg.debug
    full_photometry = cfg.full_photometry or debug
    use_eccentric_anomaly = cfg.use_eccentric_anomaly
    compute_errors = cfg.compute_errors
    compute_deviations_flag = cfg.compute_deviations
    integrator = cfg.integrator
    lsb_sma_threshold = cfg.lsb_sma_threshold
    simultaneous_harmonics = cfg.simultaneous_harmonics
    harmonic_orders = cfg.harmonic_orders
    permissive_geometry = cfg.permissive_geometry
    isofit_mode = cfg.isofit_mode
    geometry_update_mode = cfg.geometry_update_mode

    x0, y0, eps, pa = start_geometry["x0"], start_geometry["y0"], start_geometry["eps"], start_geometry["pa"]
    stop_code, niter, best_geometry = 0, 0, None
    converged = False
    min_amplitude, previous_gradient, lexceed = np.inf, None, False
    # Sample positions on the full ring (the sampler's rule); the usable fraction of a
    # ring is the samples left after masking, the image edge and clipping over this.
    n_samples = ring_sample_count(sma)
    actual_points = 0

    # Compute convergence scale factor once (sma is constant within the loop)
    if cfg.convergence_scaling == "sector_area":
        angular_width = 2 * np.pi / n_samples
        delta_sma = sma * astep if not linear_growth else astep
        convergence_scale = max(1.0, sma * delta_sma * angular_width)
    elif cfg.convergence_scaling == "sqrt_sma":
        convergence_scale = max(1.0, np.sqrt(sma))
    else:  # 'none'
        convergence_scale = 1.0

    # ISOFIT: minimum data points needed for full extended design matrix
    if simultaneous_harmonics:
        isofit_min_points = 1 + 2 * (2 + len(harmonic_orders))
    else:
        isofit_min_points = 6
    best_isofit_harmonics_stored = False
    # Inputs of the geometry-error computation for the best iteration so far. The
    # errors are computed once, after the loop, instead of on every improving iteration.
    best_error_inputs = None
    # Saved data from best-geometry iteration for post-hoc harmonic fitting
    best_angles = None
    best_intens = None
    best_integrator = integrator
    best_gradient_relative_error = None
    best_variances = None
    best_design_orders = ()

    # Geometry convergence tracking
    prev_geom = (x0, y0, eps, pa)
    stable_count = 0

    # Lazy gradient tracking
    cached_gradient = None
    cached_gradient_error = None
    no_improvement_count = 0

    # The read, clipping and five-term fit of an iteration run in one compiled call
    # (numba_kernels.ring_iteration) when the ring is sampled in polar angle and the
    # inputs are plain arrays; anything else keeps the separate functions below, which
    # are also the reference the compiled call is tested against.
    # fit_image hands every mask over as boolean and every integer image as float64. An
    # image that is float32 or not in native byte order when read bilinearly, and a
    # variance map not validated by fit_image, take the slower path: converting them
    # would change their fits at the level of rounding.
    compiled_iteration = (
        ring_iteration is not None
        and not use_eccentric_anomaly
        and not (simultaneous_harmonics and isofit_mode == "in_loop")
        and _compiled_read_supports(sampling_image, mask, variance_map, variance_map_prepared, interpolation_order)
    )
    if compiled_iteration:
        kernel_mask = mask if mask is not None else _NO_MASK
        kernel_variance = variance_map if variance_map is not None else sampling_image
        kernel_clip_low = float(sclip_low if sclip_low is not None else sclip)
        kernel_clip_high = float(sclip_high if sclip_high is not None else sclip)

    # Outer regularization (step damping) setup, read once per isophote. It acts
    # on outward rings only and is skipped by the joint ISOFIT solver
    # (simultaneous_harmonics=True; announced at config time). When it is off the
    # per-iteration update path is identical to the unregularized code.
    outer_damp_on = False
    outer_damp_lambda = 0.0
    if cfg.use_outer_center_regularization and not going_inwards and not simultaneous_harmonics:
        # Tolerances: the centre's is a fraction of sma; eps and PA are absolute.
        _tol = cfg.outer_reg_tolerance
        outer_damp_tau_center = float(_tol["center"]) * sma
        outer_damp_tau_eps = float(_tol["eps"])
        outer_damp_tau_pa = float(_tol["pa"])
        outer_damp_lambda = cfg.outer_reg_strength
        if cfg.outer_reg_sma_onset is not None:
            # Optional logistic ramp in sma; the width defaults to 0.4 * onset.
            _onset = cfg.outer_reg_sma_onset
            _width = cfg.outer_reg_sma_width if cfg.outer_reg_sma_width is not None else 0.4 * _onset
            outer_damp_lambda /= 1.0 + np.exp(-(sma - _onset) / _width)
        outer_damp_on = outer_damp_lambda >= 1e-6
    # The amplitude noise is only computed for fits that use a regularization.
    uses_amplitude_noise = outer_damp_on or cfg.use_central_regularization

    for i in range(maxit):
        niter = i + 1

        kernel_fit = None
        # An ellipticity outside [0, 1) is left to extract_isophote_data, which rejects it.
        if compiled_iteration and 0.0 <= eps < 1.0:
            kernel_fit = ring_iteration(
                sampling_image,
                interpolation_order,
                kernel_mask,
                mask is not None,
                kernel_variance,
                variance_map is not None,
                float(x0),
                float(y0),
                float(sma),
                float(eps),
                float(pa),
                kernel_clip_low,
                kernel_clip_high,
                nclip,
            )
            if not kernel_fit[7]:
                kernel_fit = None  # singular or nearly degenerate fit: the separate functions handle it
        if kernel_fit is not None:
            angles, intens, variances, total_points = kernel_fit[:4]
            phi = angles
            if variance_map is None:
                variances = None
        else:
            # Extract isophote data - returns named tuple
            # For EA mode: angles=ψ (for harmonics), phi=the corresponding polar
            # angles retained for aligned diagnostics and error bookkeeping.
            # For regular: angles=φ (for harmonics), phi=φ (same)
            data = extract_isophote_data(
                sampling_image,
                mask,
                x0,
                y0,
                sma,
                eps,
                pa,
                use_eccentric_anomaly=use_eccentric_anomaly,
                variance_map=variance_map,
                variance_map_prepared=variance_map_prepared,
                interpolation_order=interpolation_order,
            )

            angles = data.angles  # ψ for EA mode, φ for regular mode
            phi = data.phi  # Corresponding φ values; geometry uses the fitted ψ coefficients directly
            intens = data.intens
            variances = data.variances  # None when no variance_map

            total_points = len(angles)

            # Sigma clipping operates on (angle, intensity) pairs.
            # In EA mode, phi differs from angles (psi) and must be clipped with the same mask.
            # Variances (when present) must also be clipped with the same mask.
            extra = []
            if use_eccentric_anomaly:
                extra.append(phi)
            if variances is not None:
                extra.append(variances)

            if extra:
                result = sigma_clip(angles, intens, sclip, nclip, sclip_low, sclip_high, extra_arrays=extra)
                angles, intens, n_clipped = result[0], result[1], result[2]
                idx = 3
                if use_eccentric_anomaly:
                    phi = result[idx]
                    idx += 1
                else:
                    phi = angles
                if variances is not None:
                    variances = result[idx]
            else:
                angles, intens, n_clipped = sigma_clip(angles, intens, sclip, nclip, sclip_low, sclip_high)
                phi = angles  # In regular mode, angles and phi are identical
        actual_points = len(angles)

        if actual_points < (total_points * (1.0 - fflag)):
            if best_geometry is not None:
                if best_isofit_harmonics_stored:
                    _zero_harmonics(best_geometry, harmonic_orders)
                # This return leaves before the end of the function, so the geometry
                # errors of the best iteration and the (unmeasured) harmonic gradient
                # are filled in here.
                _store_geometry_errors(best_geometry, best_error_inputs)
                _store_ring_average(best_geometry, best_intens, best_variances, best_integrator, cfg.sigma_bg)
                _store_intensity_error_with_geometry(
                    best_geometry,
                    best_angles,
                    best_intens,
                    best_variances,
                    best_integrator,
                    best_design_orders,
                    error_ring,
                )
                if debug:
                    best_geometry["grad_harmonic"] = np.nan
                best_geometry["stop_code"], best_geometry["niter"] = 1, niter  # STOP_CODE 1: Too many flagged pixels
                return best_geometry
            else:
                res = {
                    "x0": x0,
                    "y0": y0,
                    "eps": eps,
                    "pa": pa,
                    "sma": sma,
                    "intens": np.nan,
                    "rms": np.nan,
                    "intens_err": np.nan,
                    "intens_err_with_geometry": np.nan,
                    "usable_fraction": actual_points / n_samples,
                    "stop_code": 1,
                    "niter": niter,  # STOP_CODE 1: Too many flagged pixels
                    "tflux_e": np.nan,
                    "tflux_c": np.nan,
                    "npix_e": 0,
                    "npix_c": 0,
                }
                if debug:
                    res.update(
                        {
                            "ndata": actual_points,
                            "nflag": total_points - actual_points,
                            "intens_err_fixed_geometry": np.nan,
                            "intens_fit_intercept": np.nan,
                            "grad": np.nan,
                            "grad_error": np.nan,
                            "grad_r_error": np.nan,
                            "grad_harmonic": np.nan,
                        }
                    )
                return res

        if len(intens) < MIN_RING_SAMPLES:
            stop_code = 3  # STOP_CODE 3: Too few points (need ≥6 for 5-parameter harmonic fit)
            break

        # ISOFIT per-iteration fallback: use full ISOFIT only when enough points
        use_isofit_this_iter = simultaneous_harmonics and actual_points >= isofit_min_points
        if simultaneous_harmonics and not use_isofit_this_iter and actual_points >= 6:
            if i == 0:
                warnings.warn(
                    f"ISOFIT: SMA={sma:.1f} has {actual_points} points, need "
                    f"{isofit_min_points} for orders {harmonic_orders}. "
                    f"Falling back to 5-param fit.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # Determine effective integrator for this isophote
        eff_integrator = integrator
        if integrator == "adaptive":
            if lsb_sma_threshold is not None and sma > lsb_sma_threshold:
                eff_integrator = "median"
            else:
                eff_integrator = "mean"

        # FIT HARMONICS in appropriate angle space
        # ISOFIT in_loop: fit all orders simultaneously in a single design matrix
        # ISOFIT original: always 5-param inside loop (post-hoc simultaneous after convergence)
        # Default path: fit only 1st and 2nd harmonics (5-param, numba-accelerated)
        use_isofit_in_loop = use_isofit_this_iter and isofit_mode == "in_loop"
        if use_isofit_in_loop:
            coeffs, cov_matrix = fit_all_harmonics(angles, intens, harmonic_orders, variances=variances)
            if cov_matrix is None:
                # The joint solve is singular and returned placeholder zeros, which
                # would pass the convergence test with intens 0. Fit the five terms
                # alone for this iteration, as when there are too few points.
                use_isofit_in_loop = False
        if use_isofit_in_loop:
            pass
        elif kernel_fit is not None:
            coeffs, cov_matrix = kernel_fit[4], kernel_fit[5]
        else:
            coeffs, cov_matrix = fit_first_and_second_harmonics(angles, intens, variances=variances)
        if cov_matrix is None:
            # The five-term solve itself is singular: its zero harmonics are a
            # placeholder, not a measurement, and must not count as converged. The
            # samples cannot constrain the model, the case of too few points.
            stop_code = 3
            break
        y0_fit = coeffs[0]
        A1, B1, A2, B2 = coeffs[1], coeffs[2], coeffs[3], coeffs[4]

        # GRADIENT computed from ring intensities at the current and neighboring
        # geometries; the angular values themselves do not enter the estimate.
        # Lazy Evaluation: reuse gradient unless convergence stalls
        if i == 0 or not cfg.use_lazy_gradient or no_improvement_count >= 3 or cached_gradient_error is None or lexceed:
            geometry = {"x0": x0, "y0": y0, "sma": sma, "eps": eps, "pa": pa}
            gradient_config = {
                "astep": astep,
                "linear_growth": linear_growth,
                "integrator": eff_integrator,
                "use_eccentric_anomaly": use_eccentric_anomaly,
                # The comparison rings are clipped as this ring was.
                "sclip": sclip,
                "nclip": nclip,
                "sclip_low": sclip_low,
                "sclip_high": sclip_high,
            }
            current_data_for_grad = (phi, intens, variances) if variances is not None else (phi, intens)
            gradient, gradient_error = compute_gradient(
                sampling_image,
                mask,
                geometry,
                gradient_config,
                previous_gradient=previous_gradient,
                current_data=current_data_for_grad,
                variance_map=variance_map,
                variance_map_prepared=variance_map_prepared,
                interpolation_order=interpolation_order,
            )
            cached_gradient = gradient
            cached_gradient_error = gradient_error
            if no_improvement_count >= 3:
                no_improvement_count = 0  # Reset after forced re-evaluation
        else:
            gradient = cached_gradient
            gradient_error = cached_gradient_error

        if gradient_error is not None:
            previous_gradient = gradient

        gradient_relative_error = (
            abs(gradient_error / gradient)
            if (gradient_error is not None and gradient is not None and gradient < 0)
            else None
        )
        if not going_inwards:
            # In permissive mode, skip the check if gradient_relative_error is None
            # This matches photutils's behavior which continues when gradient error can't be computed
            if permissive_geometry and gradient_relative_error is None:
                pass  # Accept fit, continue
            elif gradient_relative_error is None or gradient_relative_error > maxgerr or gradient >= 0:
                if lexceed:
                    stop_code = -1  # STOP_CODE -1: Gradient error (high relative error exceeded twice)
                    break
                else:
                    lexceed = True

        if gradient == 0:
            stop_code = -1  # STOP_CODE -1: Zero gradient (cannot compute corrections)
            break

        # Evaluate model in angle space used for fitting
        # ISOFIT in_loop: full model includes higher-order harmonics → cleaner RMS
        # ISOFIT original / default: 5-param model only
        if use_isofit_in_loop:
            model = evaluate_harmonic_model(angles, coeffs, harmonic_orders)
        elif kernel_fit is None:
            model = harmonic_function(angles, coeffs)
        rms = np.float64(kernel_fit[6]) if kernel_fit is not None else _std(intens - model)
        # 1-sigma error of a geometry harmonic amplitude on this ring (flux units):
        # root mean of the four geometry-harmonic variances. Both regularizations are
        # measured against it, which makes them independent of the image's flux units.
        sigma_amp = 0.0
        if uses_amplitude_noise:
            if cov_matrix is not None:
                sigma_amp = float(np.sqrt(np.mean(np.diagonal(cov_matrix)[1:5])))
                if variances is None:
                    sigma_amp *= rms  # OLS returns (A^T A)^-1, not yet a covariance
            else:
                sigma_amp = rms * np.sqrt(2.0 / max(len(intens), 1))
        harmonics = [A1, B1, A2, B2]
        if fix_center:
            harmonics[0] = harmonics[1] = 0
        if fix_pa:
            harmonics[2] = 0
        if fix_eps:
            harmonics[3] = 0

        max_idx = np.argmax(np.abs(harmonics))
        max_amp = harmonics[max_idx]

        # Central regularization: among the iterations of this ring, prefer one
        # whose geometry is close to the previous ring's. The penalty is in
        # amplitude-noise units, so multiply by sigma_amp to get flux units.
        current_geom = {"x0": x0, "y0": y0, "eps": eps, "pa": pa}
        reg_penalty = compute_central_regularization_penalty(current_geom, previous_geometry, sma, cfg)
        effective_amp = abs(max_amp) + sigma_amp * reg_penalty

        if effective_amp < min_amplitude:
            min_amplitude = effective_amp
            no_improvement_count = 0
            # The reported intensity is the average of the samples that survived
            # clipping (decision 1, 1.6.0; the constant term of the harmonic fit
            # before, kept as the debug column intens_fit_intercept). It is computed
            # once, for the iteration the ring reports (_store_ring_average), from
            # the best_intens / best_variances saved below.
            # Under OLS the solvers return (A^T A)^-1, which only becomes a
            # covariance once scaled by the residual variance of the fit. That
            # variance is computed once here, where `model` is still the exact
            # fitted model (5-parameter, or the full ISOFIT model under in_loop)
            # evaluated at `angles`, the coordinate the coefficients were fitted
            # in. Both the geometry errors below and the higher-order harmonic
            # errors further down consume this single value, floor included, so
            # one fit yields one error scale. Under WLS the covariance is
            # already exact and no scaling applies.
            wls_mode = variances is not None
            n_fitted_params = len(coeffs)
            if wls_mode:
                ols_var_residual = None
            elif len(intens) > n_fitted_params:
                if kernel_fit is not None:
                    # rms is the ddof=0 scatter of the same residuals.
                    ols_var_residual = float(rms * rms * len(intens) / (len(intens) - n_fitted_params))
                else:
                    ols_var_residual = float(_var(intens - model, ddof=n_fitted_params))
            else:
                # Exactly determined: the model passes through every point, so
                # the data carry no information about the noise level. Report
                # zero rather than letting a reduced model be rebuilt downstream,
                # which would manufacture an error out of the higher-order signal
                # the full model actually fitted. ISOFIT switches on at exactly
                # this boundary, since isofit_min_points == n_fitted_params.
                ols_var_residual = 0.0
            if ols_var_residual is not None and cfg.sigma_bg is not None:
                # The background-noise floor bounds the residual variance of the
                # fit, so it belongs here, once, rather than on one consumer.
                ols_var_residual = max(ols_var_residual, cfg.sigma_bg**2)

            # For ISOFIT in_loop, pass 5x5 sub-matrix and first 5 coefficients
            # so compute_parameter_errors uses correct dimensions
            # Filled in after the loop from best_error_inputs (zeros when errors are off).
            x0_err, y0_err, eps_err, pa_err = 0.0, 0.0, 0.0, 0.0
            if compute_errors:
                cov_5x5 = cov_matrix[:5, :5] if (use_isofit_in_loop and cov_matrix is not None) else cov_matrix
                best_error_inputs = (
                    (angles, intens, x0, y0, sma, eps, pa, gradient),
                    dict(
                        gradient_error=gradient_error if cfg.use_corrected_errors else None,
                        cov_matrix=cov_5x5,
                        coeffs=coeffs[:5],
                        # No var_residual_floor here: the sigma_bg floor is already
                        # baked into ols_var_residual above, so that the geometry and
                        # higher-order errors cannot drift onto different scales.
                        use_exact_covariance=wls_mode,
                        residual_variance=ols_var_residual,
                    ),
                )
            best_geometry = {
                "x0": x0,
                "y0": y0,
                "eps": eps,
                "pa": pa,
                "sma": sma,
                "intens": np.nan,  # filled by _store_ring_average
                "rms": rms,
                "intens_err": np.nan,
                "intens_err_with_geometry": np.nan,  # filled by _store_intensity_error_with_geometry
                "usable_fraction": actual_points / n_samples,
                "x0_err": x0_err,
                "y0_err": y0_err,
                "eps_err": eps_err,
                "pa_err": pa_err,
                "tflux_e": np.nan,
                "tflux_c": np.nan,
                "npix_e": 0,
                "npix_c": 0,
                "use_eccentric_anomaly": use_eccentric_anomaly,
            }
            # Initialize harmonics for all requested orders when deviations or ISOFIT active
            if compute_deviations_flag or simultaneous_harmonics:
                _zero_harmonics(best_geometry, harmonic_orders)
            # Save best-iteration data for post-hoc ISOFIT original mode
            best_angles = angles.copy()
            best_intens = intens.copy()
            best_integrator = eff_integrator
            best_gradient_relative_error = gradient_relative_error
            best_variances = variances.copy() if variances is not None else None
            best_design_orders = tuple(harmonic_orders) if use_isofit_in_loop else ()
            # ISOFIT in_loop: keep the raw higher-order amplitudes of the joint fit
            # (image flux units). They are divided by sma * |harmonic gradient|
            # once, after the loop.
            if use_isofit_in_loop:
                # WLS: cov_matrix is exact (A^T W A)^-1, no residual scaling
                # OLS: scale by the same residual variance the geometry
                # errors use, so one fit yields one error scale.
                if cov_matrix is not None:
                    var_residual = 1.0 if wls_mode else ols_var_residual
                for k, n_order in enumerate(harmonic_orders):
                    best_geometry[f"a{n_order}"] = coeffs[5 + 2 * k]
                    best_geometry[f"b{n_order}"] = coeffs[5 + 2 * k + 1]
                    if cov_matrix is not None:
                        for name, index in ((f"a{n_order}_err", 5 + 2 * k), (f"b{n_order}_err", 5 + 2 * k + 1)):
                            best_geometry[name] = (
                                np.sqrt(cov_matrix[index, index] * var_residual) if var_residual > 0 else 0.0
                            )
                best_isofit_harmonics_stored = True
            if debug:
                best_geometry.update(
                    {
                        "ndata": actual_points,
                        "nflag": total_points - actual_points,
                        "intens_err_fixed_geometry": np.nan,
                        "intens_fit_intercept": y0_fit,
                        "grad": gradient,
                        "grad_error": gradient_error if gradient_error is not None else np.nan,
                        "grad_r_error": gradient_relative_error if gradient_relative_error is not None else np.nan,
                    }
                )
        else:
            no_improvement_count += 1

        # sigma_bg floors the ring's scatter, the per-sample noise the amplitudes are
        # compared with. Before 1.6.0 the floor was sigma_bg / sqrt(N), an error of the
        # mean, which a per-sample scatter rarely falls below, so it rarely acted (C20).
        effective_rms = rms if cfg.sigma_bg is None else max(rms, cfg.sigma_bg)

        if abs(max_amp) < conver * convergence_scale * effective_rms and i >= minit:
            stop_code = 0  # STOP_CODE 0: Converged successfully
            converged = True

            # 6. FULL PHOTOMETRY (If requested)
            if full_photometry:
                _attach_full_photometry(best_geometry, image, mask_bool)
            break

        # Update geometry (apply damping to reduce oscillations at large SMA)
        damping = cfg.geometry_damping

        # New: Gradient SNR-based damping to stabilize outskirts (LSB)
        # If the gradient is noisy, we reduce the update step size.
        if gradient_error is not None and abs(gradient) > 0:
            grad_snr = abs(gradient / gradient_error)
            # Damping scales linearly with SNR below SNR=3, with a floor of 0.1
            snr_damping = np.clip(grad_snr / 3.0, 0.1, 1.0)
            damping *= snr_damping

        if outer_damp_on:
            # sigma_amp / tolerance: multiplied by a step-per-amplitude coefficient it
            # gives (1-sigma uncertainty of the parameter) / (its tolerance).
            reg_center = sigma_amp / outer_damp_tau_center
            reg_eps = sigma_amp / outer_damp_tau_eps
            reg_pa = sigma_amp / outer_damp_tau_pa

        if geometry_update_mode == "simultaneous":
            # Simultaneous: update ALL geometry parameters each iteration
            # Center corrections (minor/major axis)
            if not fix_center:
                coeff_c_minor = (1.0 - eps) / gradient
                coeff_c_major = 1.0 / gradient
                aux_minor = -harmonics[0] * coeff_c_minor * damping
                aux_major = -harmonics[1] * coeff_c_major * damping

                if outer_damp_on:
                    alpha_minor = _tikhonov_alpha(coeff_c_minor * reg_center, outer_damp_lambda)
                    alpha_major = _tikhonov_alpha(coeff_c_major * reg_center, outer_damp_lambda)
                    aux_minor = (1.0 - alpha_minor) * aux_minor
                    aux_major = (1.0 - alpha_major) * aux_major

                # Safety: Clip large jumps in a single iteration. The
                # simultaneous (both-axes) update clips the total shift
                # vector with a radius-scaled floor so outer isophotes are
                # not frozen by the absolute clip; the single-axis
                # ('largest') path below uses the plain clip_max_shift.
                if cfg.clip_max_shift is not None:
                    max_iter_shift = max(cfg.clip_max_shift, 0.05 * sma)
                    shift_len = np.sqrt(aux_minor**2 + aux_major**2)
                    if shift_len > max_iter_shift:
                        scale = max_iter_shift / shift_len
                        aux_minor *= scale
                        aux_major *= scale

                x0 += -aux_minor * np.sin(pa) + aux_major * np.cos(pa)
                y0 += aux_minor * np.cos(pa) + aux_major * np.sin(pa)
            # PA correction
            if not fix_pa:
                denom = (1.0 - eps) ** 2 - 1.0
                if abs(denom) < 1e-10:
                    denom = -1e-10
                coeff_pa = 2.0 * (1.0 - eps) / sma / gradient / denom
                pa_corr = harmonics[2] * coeff_pa * damping
                if outer_damp_on:
                    alpha_pa = _tikhonov_alpha(coeff_pa * reg_pa, outer_damp_lambda)
                    pa_corr = (1.0 - alpha_pa) * pa_corr
                if cfg.clip_max_pa is not None:
                    pa_corr = np.clip(pa_corr, -cfg.clip_max_pa, cfg.clip_max_pa)
                pa = (pa + pa_corr) % np.pi
            # Ellipticity correction
            if not fix_eps:
                coeff_eps = 2.0 * (1.0 - eps) / sma / gradient
                eps_corr = harmonics[3] * coeff_eps * damping
                if outer_damp_on:
                    alpha_eps = _tikhonov_alpha(coeff_eps * reg_eps, outer_damp_lambda)
                    eps_corr = (1.0 - alpha_eps) * eps_corr
                if cfg.clip_max_eps is not None:
                    eps_corr = np.clip(eps_corr, -cfg.clip_max_eps, cfg.clip_max_eps)
                eps = min(eps - eps_corr, 0.95)
                if eps < 0.0:
                    eps = min(-eps, 0.95)
                    pa = (pa + np.pi / 2) % np.pi
                if eps == 0.0:
                    eps = 0.05
        else:
            # Largest: update only the geometry parameter with the largest harmonic amplitude
            if max_idx == 0:  # A1: center shift (minor-axis direction)
                coeff = (1.0 - eps) / gradient
                aux = -max_amp * coeff * damping
                if outer_damp_on:
                    alpha = _tikhonov_alpha(coeff * reg_center, outer_damp_lambda)
                    aux = (1.0 - alpha) * aux
                if cfg.clip_max_shift is not None:
                    aux = np.clip(aux, -cfg.clip_max_shift, cfg.clip_max_shift)
                x0 -= aux * np.sin(pa)
                y0 += aux * np.cos(pa)
            elif max_idx == 1:  # B1: center shift (major-axis direction)
                coeff = 1.0 / gradient
                aux = -max_amp * coeff * damping
                if outer_damp_on:
                    alpha = _tikhonov_alpha(coeff * reg_center, outer_damp_lambda)
                    aux = (1.0 - alpha) * aux
                if cfg.clip_max_shift is not None:
                    aux = np.clip(aux, -cfg.clip_max_shift, cfg.clip_max_shift)
                x0 += aux * np.cos(pa)
                y0 += aux * np.sin(pa)
            elif max_idx == 2:  # A2: position angle
                denom = (1.0 - eps) ** 2 - 1.0
                if abs(denom) < 1e-10:
                    denom = -1e-10
                coeff = 2.0 * (1.0 - eps) / sma / gradient / denom
                pa_corr = max_amp * coeff * damping
                if outer_damp_on:
                    alpha = _tikhonov_alpha(coeff * reg_pa, outer_damp_lambda)
                    pa_corr = (1.0 - alpha) * pa_corr
                if cfg.clip_max_pa is not None:
                    pa_corr = np.clip(pa_corr, -cfg.clip_max_pa, cfg.clip_max_pa)
                pa = (pa + pa_corr) % np.pi
            elif max_idx == 3:  # B2: ellipticity
                coeff = 2.0 * (1.0 - eps) / sma / gradient
                eps_corr = max_amp * coeff * damping
                if outer_damp_on:
                    alpha = _tikhonov_alpha(coeff * reg_eps, outer_damp_lambda)
                    eps_corr = (1.0 - alpha) * eps_corr
                if cfg.clip_max_eps is not None:
                    eps_corr = np.clip(eps_corr, -cfg.clip_max_eps, cfg.clip_max_eps)
                eps = min(eps - eps_corr, 0.95)
                if eps < 0.0:
                    eps = min(-eps, 0.95)
                    pa = (pa + np.pi / 2) % np.pi
                if eps == 0.0:
                    eps = 0.05

        # Geometry-stability convergence check
        if cfg.geometry_convergence and i >= minit:
            gx0, gy0, geps, gpa = prev_geom
            delta_x0 = abs(x0 - gx0) / max(sma, 1.0)
            delta_y0 = abs(y0 - gy0) / max(sma, 1.0)
            delta_eps = abs(eps - geps)
            delta_pa_raw = abs(pa - gpa)
            delta_pa = min(delta_pa_raw, np.pi - delta_pa_raw) / np.pi
            max_delta = max(delta_x0, delta_y0, delta_eps, delta_pa)

            if max_delta < cfg.geometry_tolerance:
                stable_count += 1
            else:
                stable_count = 0

            if stable_count >= cfg.geometry_stable_iters:
                stop_code = 0
                converged = True
                if full_photometry:
                    _attach_full_photometry(best_geometry, image, mask_bool)
                break

        prev_geom = (x0, y0, eps, pa)

    if best_geometry is None:
        best_geometry = {
            "x0": x0,
            "y0": y0,
            "eps": eps,
            "pa": pa,
            "sma": sma,
            "intens": np.nan,
            "rms": np.nan,
            "intens_err": np.nan,
            "intens_err_with_geometry": np.nan,
            "usable_fraction": actual_points / n_samples,
            "x0_err": 0.0,
            "y0_err": 0.0,
            "eps_err": 0.0,
            "pa_err": 0.0,
            "tflux_e": np.nan,
            "tflux_c": np.nan,
            "npix_e": 0,
            "npix_c": 0,
            "use_eccentric_anomaly": use_eccentric_anomaly,
        }
        # Initialize harmonics when deviations or ISOFIT active
        if compute_deviations_flag or simultaneous_harmonics:
            _zero_harmonics(best_geometry, harmonic_orders)
        if debug:
            best_geometry.update(
                {
                    "ndata": 0,
                    "nflag": 0,
                    "intens_err_fixed_geometry": np.nan,
                    "intens_fit_intercept": np.nan,
                    "grad": np.nan,
                    "grad_error": np.nan,
                    "grad_r_error": np.nan,
                }
            )

    if niter >= maxit and stop_code == 0 and not converged:
        stop_code = 2  # STOP_CODE 2: Reached max iterations without convergence
        if full_photometry:
            _attach_full_photometry(best_geometry, image, mask_bool)

    _store_geometry_errors(best_geometry, best_error_inputs)
    _store_ring_average(best_geometry, best_intens, best_variances, best_integrator, cfg.sigma_bg)
    _store_intensity_error_with_geometry(
        best_geometry, best_angles, best_intens, best_variances, best_integrator, best_design_orders, error_ring
    )

    # Harmonics are kept only on converged rings (stop 0, 2) whose gradient passes the
    # fitter's own test. Permissive geometry, the one tolerated exceedance and inward
    # rings let a ring converge without it, and its a_n, b_n would then be divided by
    # a gradient the fit could not measure. They are normalized by a gradient measured
    # for that purpose on the reported ellipse (compute_harmonic_gradient); when that
    # one cannot be measured either, the harmonics are zero as well.
    harmonic_gradient = None
    if compute_deviations_flag or simultaneous_harmonics:
        gradient_measured = best_gradient_relative_error is not None and best_gradient_relative_error <= maxgerr
        if stop_code in (0, 2) and gradient_measured and best_angles is not None:
            harmonic_gradient = compute_harmonic_gradient(
                sampling_image,
                mask,
                best_geometry,
                {
                    "astep": astep,
                    "linear_growth": linear_growth,
                    "integrator": best_integrator,
                    "use_eccentric_anomaly": use_eccentric_anomaly,
                    "sclip": sclip,
                    "nclip": nclip,
                    "sclip_low": sclip_low,
                    "sclip_high": sclip_high,
                },
                variance_map=variance_map,
                variance_map_prepared=variance_map_prepared,
                interpolation_order=interpolation_order,
            )
        if harmonic_gradient is None:
            _zero_harmonics(best_geometry, harmonic_orders)
        elif best_isofit_harmonics_stored:
            factor = sma * abs(harmonic_gradient)
            for n in harmonic_orders:
                for key in (f"a{n}", f"b{n}", f"a{n}_err", f"b{n}_err"):
                    best_geometry[key] /= factor
        elif compute_deviations_flag:
            _compute_posthoc_harmonics(
                best_geometry,
                best_angles,
                best_intens,
                harmonic_gradient,
                sma,
                harmonic_orders,
                simultaneous_harmonics,
                variances=best_variances,
            )
    if debug:
        best_geometry["grad_harmonic"] = harmonic_gradient if harmonic_gradient is not None else np.nan
    best_geometry["stop_code"], best_geometry["niter"] = stop_code, niter
    return best_geometry
