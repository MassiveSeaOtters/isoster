"""A data-based error for a ring's reported intensity (1.6.0): ``intens_err_with_geometry``.

``intens_err`` keeps the photutils convention, ``rms / sqrt(N)`` (or ``1 / sqrt(sum 1/v_i)``
with a variance map). It treats the ring's samples as independent and its ellipse as
known. Neither holds, and on noise draws it reads 0.4 of the actual scatter of the
intensity at fixed sma on complete rings and 0.06 on half-masked ones (research note
``outputs/research_intens_err/note-intensity-error.md``). Two things are missing:

1. **Shared pixels.** Each sample is a linear combination of pixels, ``s_i = sum_p K_ip I_p``
   (bilinear: 2x2 weights; cubic: the cardinal cubic spline, the prefilter and B-spline
   seen from the pixels, truncated to the 4x4 taps of the read; indices mirrored at the
   edge as the read does). Neighbouring samples share pixels, so their noise is
   correlated: ``Cov(s) = sigma2 * G`` with ``G = K S K^T``, ``S`` the variance map
   (``sigma2 = 1``) or 1 (white noise of unknown ``sigma2``).
2. **The geometry refit.** The fit moves the centre, ellipticity and PA until the first and
   second harmonics of the samples vanish, so noise with such a component moves the
   ellipse, and at fixed sma the average moves with it on a sloping profile.

Both are linear in the noise. With ``w`` the averaging weights of the reported number,
``P`` the harmonic rows of the fit's linear map ``M A^T F`` (``M = (A^T F A)^-1``, ``F``
the fit weights) for the parameters the fit moved, and ``D`` the change of each sample's
elliptical radius per unit change of those parameters, linearising ``P s(theta) = 0``
about the converged ellipse gives the average's noise as ``u^T n`` with

    u = w - P^T b,   b = (P D)^-T D^T w,

so ``Var = sigma2 * u^T G u = V_fixed + V_geometry``:

    V_fixed    = sigma2 * w^T G w
    V_geometry = sigma2 * (b^T P G P^T b - 2 b^T P G w).

The radial gradient cancels: the noise that moves the ellipse by ``dtheta`` moves each
sample by ``g D dtheta``, and ``dtheta`` itself is ``-(g P D)^-1 P n``.

Without a variance map ``sigma2`` comes from the residual sum of squares of the fit,
``RSS / (trace G - trace(M A^T G A))``: ``E[RSS] = sigma2 * trace((1 - H) G)`` for
correlated samples, H the fit's hat matrix. It is floored at ``sigma_bg**2``.

**Median.** The median is not linear in the samples, but for Gaussian noise its
asymptotic (Bahadur) form is: it moves by the samples' signs weighted by their densities
at the median, which gives ``V_fixed = sigma2 * sum_ij arcsin(rho_ij) / (N^2 mean(G_ii^-1/2)^2)``
(Sheppard's formula for the sign correlations; ``pi/2 * sigma^2/N`` for independent
samples), and a linear response to the signal and covariance with the noise both with the
weights ``w_i ~ G_ii^-1/2``. The geometry term uses those weights (the research note's
prototype used the mean's ``1/N``; the two agree on rings of uniform sample variance).

**What it assumes.** The geometry is free and converged (stop code 0; 2 approximately):
only the parameters the fit moved enter (none in forced photometry, with all of
``fix_center``, ``fix_eps``, ``fix_pa``, or on LSB-locked rings), and a parameter that
does not move the samples off the ellipse (the PA of a circle) is left out. The pixel
noise is uncorrelated (resampled coadds are not: see the documents). Without a map,
everything in the residuals that is not noise (unresolved structure, a steep core read
bilinearly) counts as noise, which makes the error larger, not smaller. Errors of
neighbouring rings are treated as independent.

``intensity_error_numpy`` is the reference form, built on a sparse ``K``; the compiled
``numba_kernels.ring_intensity_error`` computes the same numbers without forming ``K``:
over the pairs of samples that share pixels, or, on small densely sampled rings, through
a buffer of the pixels the ring touches. :func:`intensity_error_with_geometry` chooses.
"""

import numpy as np
from scipy import sparse

from .numba_kernels import _solve_small, ring_intensity_error

_SQRT3 = np.sqrt(3.0)


def _cardinal_cubic_weights(offsets):
    """Cardinal cubic spline eta(t) (truncated at |t| = 2): see ``numba_kernels``."""
    distance = np.abs(offsets)
    inner = 1.0 + distance**2 * (-3.0 * (_SQRT3 - 1.0) + (3.0 * _SQRT3 - 4.0) * distance)
    s = distance - 1.0
    outer = s * (s - 1.0) * ((6.0 - 3.0 * _SQRT3) - (9.0 * _SQRT3 - 15.0) * s)
    return np.where(distance < 1.0, inner, np.where(distance < 2.0, outer, 0.0))


def _axis_taps(coordinate, order, length):
    """Mirrored pixel indices and weights of every sample along one axis, shape (n, taps)."""
    floor_index = np.floor(coordinate).astype(np.int64)
    if order == 1:
        indices = floor_index[:, None] + np.arange(2)
        fraction = coordinate - floor_index
        weights = np.column_stack([1.0 - fraction, fraction])
    else:
        indices = floor_index[:, None] - 1 + np.arange(4)
        weights = _cardinal_cubic_weights(coordinate[:, None] - indices)
    indices = np.where(indices < 0, -indices, np.where(indices > length - 1, 2 * (length - 1) - indices, indices))
    return np.maximum(indices, 0), weights


def ring_sample_positions(angles, x0, y0, sma, eps, pa, use_eccentric_anomaly=False):
    """Image positions and ellipse-frame offsets of a ring's samples, as the sampler places them.

    Returns ``(x, y, major, minor)``; ``angles`` are the fit's angles (psi under
    eccentric-anomaly sampling, the polar angle otherwise).
    """
    axis_ratio = 1.0 - eps
    if use_eccentric_anomaly:
        phi = np.arctan2(axis_ratio * np.sin(angles), np.cos(angles)) % (2.0 * np.pi)
    else:
        phi = angles
    radius = sma * axis_ratio / np.sqrt((axis_ratio * np.cos(phi)) ** 2 + np.sin(phi) ** 2)
    major, minor = radius * np.cos(phi), radius * np.sin(phi)
    x = x0 + major * np.cos(pa) - minor * np.sin(pa)
    y = y0 + major * np.sin(pa) + minor * np.cos(pa)
    return x, y, major, minor


def geometry_derivatives(major, minor, sma, eps, pa):
    """Change of each sample's elliptical radius per unit change of (x0, y0, eps, pa), (n, 4).

    ``major``, ``minor`` are the samples' offsets from the centre along the ellipse's axes.
    The elliptical radius is measured in the family of ellipses the samples sit on;
    sliding a sample along its ellipse does not change it to first order, so the same
    columns hold for polar-angle and eccentric-anomaly sampling.
    """
    q = 1.0 - eps
    d_x0 = major / sma * np.cos(pa) - minor / (sma * q * q) * np.sin(pa)
    d_y0 = major / sma * np.sin(pa) + minor / (sma * q * q) * np.cos(pa)
    d_eps = -(minor**2) / (q**3 * sma)
    d_pa = major * minor * (1.0 / q**2 - 1.0) / sma
    return np.column_stack([d_x0, d_y0, d_eps, d_pa])


def harmonic_design(angles, extra_orders=()):
    """Design matrix of the fit: [1, sin, cos, sin 2, cos 2, then sin n, cos n of extra orders]."""
    columns = [np.ones_like(angles), np.sin(angles), np.cos(angles), np.sin(2.0 * angles), np.cos(2.0 * angles)]
    for order in extra_orders:
        columns += [np.sin(order * angles), np.cos(order * angles)]
    return np.column_stack(columns)


def sample_covariance_matrix(x, y, shape, order, variance_map=None, fallback_variance=None):
    """Sparse ``G = K S K^T``: the samples' covariance per unit pixel variance or under the map.

    A pixel of the map that is not a usable variance (not finite or not > 0) counts with
    ``fallback_variance`` (the ring's mean sampled variance): such a pixel can sit in the
    outer taps of a cubic read whose own bilinear support is valid.
    """
    height, width = shape
    index_y, weight_y = _axis_taps(y, order, height)
    index_x, weight_x = _axis_taps(x, order, width)
    n, taps = index_y.shape
    pixels = (index_y[:, :, None] * width + index_x[:, None, :]).reshape(-1)
    values = (weight_y[:, :, None] * weight_x[:, None, :]).reshape(-1)
    touched, column = np.unique(pixels, return_inverse=True)
    rows = np.repeat(np.arange(n), taps * taps)
    kernel = sparse.csr_matrix((values, (rows, column.reshape(-1))), shape=(n, touched.size))
    if variance_map is None:
        return (kernel @ kernel.T).tocsr()
    pixel_variance = np.asarray(variance_map, dtype=np.float64).reshape(-1)[touched]
    usable = np.isfinite(pixel_variance) & (pixel_variance > 0.0)
    pixel_variance = np.where(usable, pixel_variance, fallback_variance)
    return (kernel @ sparse.diags(pixel_variance) @ kernel.T).tocsr()


def intensity_error_numpy(
    shape,
    order,
    x0,
    y0,
    sma,
    eps,
    pa,
    angles,
    intens,
    variances=None,
    variance_map=None,
    use_eccentric_anomaly=False,
    extra_orders=(),
    median=False,
    free_center=True,
    free_eps=True,
    free_pa=True,
    noise_floor_variance=0.0,
):
    """Variance of a ring's reported average at fixed geometry and with the geometry refitted.

    Args:
        shape: Image shape (height, width).
        order: 1 (bilinear read) or 3 (cubic read of the prefiltered image).
        x0, y0, sma, eps, pa: The ellipse the samples were read on.
        angles, intens: The samples behind the reported number (after masking and
            clipping), in the fit's angle (psi under eccentric-anomaly sampling).
        variances: Their bilinear-sampled variances when a variance map is used: the fit
            weights and the weights of the mean. None without a map.
        variance_map: The variance map (with ``variances``), else None.
        use_eccentric_anomaly: Whether ``angles`` are eccentric anomalies.
        extra_orders: Higher harmonic orders in the fit's design (ISOFIT ``in_loop``).
        median: The reported number is the median (else the (weighted) mean).
        free_center, free_eps, free_pa: The parameters the fit moved.
        noise_floor_variance: ``sigma_bg**2`` (0 for none); floors the no-map noise.

    Returns:
        ``(variance_fixed_geometry, variance_with_geometry)``; NaN with fewer than six
        samples, and the second NaN when the fit cannot zero the harmonics of its free
        parameters (``P D`` singular). ``numpy.linalg.LinAlgError`` for a singular fit.
    """
    angles = np.asarray(angles, dtype=np.float64)
    intens = np.asarray(intens, dtype=np.float64)
    n = angles.size
    if n < 6:
        return np.nan, np.nan
    use_variance = variances is not None
    x, y, major, minor = ring_sample_positions(angles, x0, y0, sma, eps, pa, use_eccentric_anomaly)
    design = harmonic_design(angles, extra_orders)
    fit_weights = 1.0 / np.asarray(variances, dtype=np.float64) if use_variance else np.ones(n)
    weighted_design = design * fit_weights[:, None]
    fit_covariance = np.linalg.inv(weighted_design.T @ design)
    average_weights = fit_weights / fit_weights.sum()

    covariance = sample_covariance_matrix(
        x, y, shape, order, variance_map if use_variance else None, float(np.mean(variances)) if use_variance else None
    )
    diagonal = covariance.diagonal()
    product = np.asarray(covariance @ weighted_design)
    design_covariance = weighted_design.T @ product

    if use_variance:
        noise_variance = 1.0
    else:
        coefficients = fit_covariance @ (design.T @ intens)
        residual_sum = float(np.sum((intens - design @ coefficients) ** 2))
        denominator = float(diagonal.sum() - np.sum(fit_covariance * design_covariance.T))
        if not denominator > 0.0:
            return np.nan, np.nan
        noise_variance = max(residual_sum / denominator, noise_floor_variance)

    if median:
        inverse_sd = 1.0 / np.sqrt(diagonal)
        entries = covariance.tocoo()
        off_diagonal = entries.row != entries.col
        correlation = entries.data[off_diagonal] * inverse_sd[entries.row[off_diagonal]]
        correlation = np.clip(correlation * inverse_sd[entries.col[off_diagonal]], -1.0, 1.0)
        # The diagonal is exactly pi/2 each: arcsin of a correlation rounded to 1 - 1e-16
        # would be pi/2 - 1.4e-8, arcsin being that steep at 1.
        arcsin_sum = n * np.pi / 2.0 + float(np.sum(np.arcsin(correlation)))
        variance_fixed = noise_variance * arcsin_sum / (n**2 * np.mean(inverse_sd) ** 2)
        average_weights = inverse_sd / inverse_sd.sum()
    else:
        variance_fixed = noise_variance * float(average_weights @ (covariance @ average_weights))

    free = np.array([free_center, free_center, free_eps, free_pa])
    derivatives = geometry_derivatives(major, minor, sma, eps, pa)
    scale = np.sqrt(np.mean(derivatives**2, axis=0))
    keep = free & (scale > 1e-8 * max(sma, 1.0))
    if not keep.any():
        return variance_fixed, variance_fixed
    derivatives = derivatives[:, keep] / scale[keep]
    harmonic_rows = np.array([1, 2, 4, 3])[keep]
    rows = fit_covariance[harmonic_rows]  # P = rows @ (F A)^T
    response = rows @ (weighted_design.T @ derivatives)
    coupling, solved = _solve_small(np.ascontiguousarray(response.T), derivatives.T @ average_weights)
    if not solved:
        return variance_fixed, np.nan
    harmonic_average = rows @ (product.T @ average_weights)
    harmonic_covariance = rows @ design_covariance @ rows.T
    variance_geometry = noise_variance * (coupling @ harmonic_covariance @ coupling - 2.0 * coupling @ harmonic_average)
    return variance_fixed, max(variance_fixed + variance_geometry, 0.0)


_EMPTY_ORDERS = np.empty(0, dtype=np.int64)
_NO_MAP = np.zeros((1, 1))


def intensity_error_with_geometry(
    shape,
    order,
    geometry,
    angles,
    intens,
    variances=None,
    variance_map=None,
    use_eccentric_anomaly=False,
    extra_orders=(),
    integrator="mean",
    free=(True, True, True),
    noise_floor=None,
    compiled=None,
):
    """``(intens_err_fixed_geometry, intens_err_with_geometry)`` of one ring; NaN where undefined.

    ``geometry`` holds x0, y0, sma, eps, pa of the ellipse the samples were read on;
    ``free`` says whether the fit moved (centre, eps, PA); ``noise_floor`` is ``sigma_bg``.
    The other arguments are those of :func:`intensity_error_numpy`. The compiled kernel is
    used when numba is available (``compiled=False`` forces the NumPy reference).
    """
    use_compiled = ring_intensity_error is not None if compiled is None else compiled
    median = integrator == "median"
    floor_variance = float(noise_floor) ** 2 if noise_floor is not None else 0.0
    x0, y0, sma, eps, pa = (float(geometry[key]) for key in ("x0", "y0", "sma", "eps", "pa"))
    use_variance = variances is not None
    if use_compiled and use_variance:
        variance_map = np.asarray(variance_map)
        use_compiled = variance_map.ndim == 2 and variance_map.dtype == np.float64 and variance_map.dtype.isnative
    try:
        if use_compiled:
            variance_fixed, variance_total = ring_intensity_error(
                int(shape[0]),
                int(shape[1]),
                int(order),
                x0,
                y0,
                sma,
                eps,
                pa,
                np.ascontiguousarray(angles, dtype=np.float64),
                np.ascontiguousarray(intens, dtype=np.float64),
                np.ascontiguousarray(variances, dtype=np.float64) if use_variance else _NO_MAP[0],
                use_variance,
                variance_map if use_variance else _NO_MAP,
                bool(use_eccentric_anomaly),
                np.asarray(extra_orders, dtype=np.int64) if len(extra_orders) else _EMPTY_ORDERS,
                median,
                bool(free[0]),
                bool(free[1]),
                bool(free[2]),
                floor_variance,
            )
        else:
            variance_fixed, variance_total = intensity_error_numpy(
                shape,
                order,
                x0,
                y0,
                sma,
                eps,
                pa,
                angles,
                intens,
                variances=variances,
                variance_map=variance_map,
                use_eccentric_anomaly=use_eccentric_anomaly,
                extra_orders=extra_orders,
                median=median,
                free_center=free[0],
                free_eps=free[1],
                free_pa=free[2],
                noise_floor_variance=floor_variance,
            )
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    return float(np.sqrt(variance_fixed)), float(np.sqrt(variance_total))
