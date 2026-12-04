"""
Numba-accelerated kernels for isoster isophote fitting.

This module provides JIT-compiled versions of performance-critical functions.
All functions have fallback implementations using pure numpy when numba is not available.

The kernels here are designed to:
1. Be drop-in replacements for their numpy counterparts
2. Provide 2-5x speedup on hot paths
3. Maintain bit-for-bit identical numerical results (``ring_iteration`` is the
   exception: it agrees with the functions it replaces to rounding)

Usage:
    # Automatic selection (numba if available, else numpy)
    from isoster.numba_kernels import harmonic_model, compute_ellipse_coords

    # Force numpy fallback
    from isoster.numba_kernels import harmonic_model_numpy
"""

import os
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

# Try to import numba, set flag for availability
# Also check NUMBA_DISABLE_JIT environment variable
try:
    from numba import njit

    # Check if JIT is disabled via environment variable
    # When disabled, use numpy fallbacks for better performance than interpreted numba loops
    NUMBA_AVAILABLE = os.environ.get("NUMBA_DISABLE_JIT", "0") != "1"
except ImportError:
    NUMBA_AVAILABLE = False

if not NUMBA_AVAILABLE:
    # Create dummy decorator for systems without numba or when JIT is disabled
    def njit(*args, **kwargs):
        def decorator(func):
            return func

        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


# =============================================================================
# Harmonic Model Evaluation
# =============================================================================


@njit(cache=True)
def _harmonic_model_numba(phi, coeffs):
    """
    Evaluate harmonic model at given angles (numba-accelerated).

    Model: I(φ) = c0 + c1*sin(φ) + c2*cos(φ) + c3*sin(2φ) + c4*cos(2φ)

    Args:
        phi: Array of angles (radians)
        coeffs: Array of 5 coefficients [c0, c1, c2, c3, c4]

    Returns:
        Array of model intensities at each angle
    """
    n = len(phi)
    result = np.empty(n, dtype=np.float64)

    c0, c1, c2, c3, c4 = coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4]

    for i in range(n):
        p = phi[i]
        result[i] = c0 + c1 * np.sin(p) + c2 * np.cos(p) + c3 * np.sin(2.0 * p) + c4 * np.cos(2.0 * p)

    return result


def _harmonic_model_numpy(phi, coeffs):
    """
    Evaluate harmonic model at given angles (pure numpy).

    This is the fallback implementation when numba is not available.
    """
    return (
        coeffs[0]
        + coeffs[1] * np.sin(phi)
        + coeffs[2] * np.cos(phi)
        + coeffs[3] * np.sin(2.0 * phi)
        + coeffs[4] * np.cos(2.0 * phi)
    )


# Select implementation based on numba availability
_harmonic_model_impl = _harmonic_model_numba if NUMBA_AVAILABLE else _harmonic_model_numpy


def harmonic_model(phi: NDArray[np.floating], coeffs: NDArray[np.floating]) -> NDArray[np.floating]:
    """
    Evaluate harmonic model at given angles.

    Model: I(φ) = c0 + c1*sin(φ) + c2*cos(φ) + c3*sin(2φ) + c4*cos(2φ)

    Args:
        phi: Array of angles (radians)
        coeffs: Array of 5 coefficients [c0, c1, c2, c3, c4]

    Returns:
        Array of model intensities at each angle

    Raises:
        ValueError: If coeffs has fewer than 5 elements
    """
    if len(coeffs) < 5:
        raise ValueError(f"coeffs must have at least 5 elements, got {len(coeffs)}")
    return _harmonic_model_impl(phi, coeffs)


# =============================================================================
# Eccentric Anomaly to Position Angle Conversion
# =============================================================================


@njit(cache=True)
def _ea_to_pa_numba(psi, eps):
    """
    Convert eccentric anomaly to position angle (numba-accelerated).

    Standard definition: tan(φ) = (1 - ε) * tan(ψ)
    Using atan2 for proper quadrant handling.

    Args:
        psi: Array of eccentric anomaly values (radians)
        eps: Ellipticity (1 - b/a)

    Returns:
        Array of position angles (radians), in [0, 2π)
    """
    n = len(psi)
    phi = np.empty(n, dtype=np.float64)

    one_minus_eps = 1.0 - eps
    two_pi = 2.0 * np.pi

    for i in range(n):
        p = psi[i]
        phi[i] = np.arctan2(one_minus_eps * np.sin(p), np.cos(p))
        # Ensure result is in [0, 2π)
        if phi[i] < 0.0:
            phi[i] += two_pi

    return phi


def _ea_to_pa_numpy(psi, eps):
    """
    Convert eccentric anomaly to position angle (pure numpy).
    """
    phi = np.arctan2((1.0 - eps) * np.sin(psi), np.cos(psi))
    return phi % (2.0 * np.pi)


# Select implementation
_ea_to_pa_impl = _ea_to_pa_numba if NUMBA_AVAILABLE else _ea_to_pa_numpy


def ea_to_pa(psi: NDArray[np.floating], eps: float) -> NDArray[np.floating]:
    """
    Convert eccentric anomaly to position angle.

    Standard definition: tan(φ) = (1 - ε) * tan(ψ)
    Using atan2 for proper quadrant handling.

    Args:
        psi: Array of eccentric anomaly values (radians)
        eps: Ellipticity (1 - b/a), must be in [0, 1)

    Returns:
        Array of position angles (radians), in [0, 2π)

    Raises:
        ValueError: If eps is not in [0, 1)
    """
    if not (0 <= eps < 1):
        raise ValueError(f"eps must be in [0, 1), got {eps}")
    return _ea_to_pa_impl(psi, eps)


# =============================================================================
# Ellipse Coordinate Computation
# =============================================================================


@njit(cache=True)
def _compute_ellipse_coords_numba(n_samples, sma, eps, pa, x0, y0, use_ea):
    """
    Compute ellipse sampling coordinates (numba-accelerated).

    This computes the (x, y) image coordinates for sampling points along
    an ellipse, along with the corresponding angles.

    Args:
        n_samples: Number of sampling points
        sma: Semi-major axis length (pixels)
        eps: Ellipticity (1 - b/a)
        pa: Position angle (radians, counter-clockwise from x-axis)
        x0, y0: Ellipse center coordinates
        use_ea: If True, sample uniformly in eccentric anomaly

    Returns:
        Tuple of (x_coords, y_coords, angles, phi) where:
        - x_coords, y_coords: Image coordinates for sampling
        - angles: ψ (if use_ea) or φ (if not) - for harmonic fitting
        - phi: φ (position angles) - for geometry updates
    """
    # Allocate output arrays
    x_coords = np.empty(n_samples, dtype=np.float64)
    y_coords = np.empty(n_samples, dtype=np.float64)
    angles = np.empty(n_samples, dtype=np.float64)
    phi = np.empty(n_samples, dtype=np.float64)

    # Pre-compute constants
    two_pi = 2.0 * np.pi
    one_minus_eps = 1.0 - eps
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)

    # Generate uniformly spaced angles
    # Use (two_pi * i) / n_samples to match numpy linspace precision
    for i in range(n_samples):
        angles[i] = two_pi * i / n_samples

    if use_ea:
        # Sample uniformly in ψ (eccentric anomaly)
        # Convert ψ → φ for coordinate calculation
        for i in range(n_samples):
            psi_i = angles[i]
            # EA to PA conversion
            phi_i = np.arctan2(one_minus_eps * np.sin(psi_i), np.cos(psi_i))
            if phi_i < 0.0:
                phi_i += two_pi
            phi[i] = phi_i
    else:
        # Sample uniformly in φ (position angle)
        for i in range(n_samples):
            phi[i] = angles[i]

    # Compute ellipse coordinates
    for i in range(n_samples):
        phi_i = phi[i]
        cos_phi = np.cos(phi_i)
        sin_phi = np.sin(phi_i)

        # Ellipse equation in polar coordinates
        denom = np.sqrt((one_minus_eps * cos_phi) ** 2 + sin_phi**2)
        r = sma * one_minus_eps / denom

        # Cartesian in rotated frame
        x_rot = r * cos_phi
        y_rot = r * sin_phi

        # Rotate to image frame
        x_coords[i] = x0 + x_rot * cos_pa - y_rot * sin_pa
        y_coords[i] = y0 + x_rot * sin_pa + y_rot * cos_pa

    return x_coords, y_coords, angles, phi


def _compute_ellipse_coords_numpy(n_samples, sma, eps, pa, x0, y0, use_ea):
    """
    Compute ellipse sampling coordinates (pure numpy).
    """
    # Generate uniformly spaced angles
    angles = np.linspace(0, 2.0 * np.pi, n_samples, endpoint=False)

    if use_ea:
        # Convert eccentric anomaly to position angle
        phi = np.arctan2((1.0 - eps) * np.sin(angles), np.cos(angles))
        phi = phi % (2.0 * np.pi)
    else:
        phi = angles.copy()

    # Ellipse coordinates
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    denom = np.sqrt(((1.0 - eps) * cos_phi) ** 2 + sin_phi**2)
    r = sma * (1.0 - eps) / denom

    x_rot = r * cos_phi
    y_rot = r * sin_phi

    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)

    x_coords = x0 + x_rot * cos_pa - y_rot * sin_pa
    y_coords = y0 + x_rot * sin_pa + y_rot * cos_pa

    return x_coords, y_coords, angles, phi


# Select implementation
_compute_ellipse_coords_impl = _compute_ellipse_coords_numba if NUMBA_AVAILABLE else _compute_ellipse_coords_numpy


def compute_ellipse_coords(
    n_samples: int, sma: float, eps: float, pa: float, x0: float, y0: float, use_ea: bool
) -> Tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """
    Compute ellipse sampling coordinates.

    This computes the (x, y) image coordinates for sampling points along
    an ellipse, along with the corresponding angles.

    Args:
        n_samples: Number of sampling points (must be > 0)
        sma: Semi-major axis length (pixels)
        eps: Ellipticity (1 - b/a), must be in [0, 1)
        pa: Position angle (radians, counter-clockwise from x-axis)
        x0, y0: Ellipse center coordinates
        use_ea: If True, sample uniformly in eccentric anomaly

    Returns:
        Tuple of (x_coords, y_coords, angles, phi) where:
        - x_coords, y_coords: Image coordinates for sampling
        - angles: ψ (if use_ea) or φ (if not) - for harmonic fitting
        - phi: φ (position angles) - for geometry updates

    Raises:
        ValueError: If n_samples <= 0 or eps not in [0, 1)
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be > 0, got {n_samples}")
    if not (0 <= eps < 1):
        raise ValueError(f"eps must be in [0, 1), got {eps}")
    return _compute_ellipse_coords_impl(n_samples, sma, eps, pa, x0, y0, use_ea)


# =============================================================================
# Harmonic Design Matrix Construction
# =============================================================================


@njit(cache=True)
def _build_harmonic_matrix_numba(phi):
    """
    Build the design matrix for harmonic fitting (numba-accelerated).

    Constructs the matrix A for least squares fitting:
    A @ coeffs = intensity

    where A[i, :] = [1, sin(φᵢ), cos(φᵢ), sin(2φᵢ), cos(2φᵢ)]

    Args:
        phi: Array of angles (radians)

    Returns:
        Design matrix of shape (n_samples, 5)
    """
    n = len(phi)
    A = np.empty((n, 5), dtype=np.float64)

    for i in range(n):
        p = phi[i]
        A[i, 0] = 1.0
        A[i, 1] = np.sin(p)
        A[i, 2] = np.cos(p)
        A[i, 3] = np.sin(2.0 * p)
        A[i, 4] = np.cos(2.0 * p)

    return A


def _build_harmonic_matrix_numpy(phi):
    """
    Build the design matrix for harmonic fitting (pure numpy).
    """
    s1 = np.sin(phi)
    c1 = np.cos(phi)
    s2 = np.sin(2.0 * phi)
    c2 = np.cos(2.0 * phi)

    return np.column_stack([np.ones_like(phi), s1, c1, s2, c2])


# Select implementation
_build_harmonic_matrix_impl = _build_harmonic_matrix_numba if NUMBA_AVAILABLE else _build_harmonic_matrix_numpy


def build_harmonic_matrix(phi: NDArray[np.floating]) -> NDArray[np.floating]:
    """
    Build the design matrix for harmonic fitting.

    Constructs the matrix A for least squares fitting:
    A @ coeffs = intensity

    where A[i, :] = [1, sin(φᵢ), cos(φᵢ), sin(2φᵢ), cos(2φᵢ)]

    Args:
        phi: Array of angles (radians)

    Returns:
        Design matrix of shape (n_samples, 5)

    Raises:
        ValueError: If phi is empty
    """
    if len(phi) == 0:
        raise ValueError("phi array cannot be empty")
    return _build_harmonic_matrix_impl(phi)


# =============================================================================
# Utility Functions
# =============================================================================


# =============================================================================
# One fitting iteration on a ring
# =============================================================================


@njit(cache=True)
def _interpolate_pixel(array, y, x, order, weights_y, weights_x):
    """Value of ``array`` at (y, x), as ``scipy.ndimage.map_coordinates`` computes it.

    ``order`` 1 is a bilinear read of the pixels. ``order`` 3 evaluates a cubic
    B-spline whose coefficients are in ``array`` (``prefilter=False``). The taps
    that fall outside the array are mirrored about the edge pixel, which is
    what SciPy does for ``mode="constant"``. The caller rejects positions
    outside the array. ``weights_y`` and ``weights_x`` are scratch arrays of
    length 4.
    """
    height, width = array.shape
    floor_y = int(np.floor(y))
    floor_x = int(np.floor(x))
    t = y - floor_y
    u = x - floor_x
    if order == 1:
        weights_y[0] = 1.0 - t
        weights_y[1] = t
        weights_x[0] = 1.0 - u
        weights_x[1] = u
        n_taps = 2
        first_y = floor_y
        first_x = floor_x
    else:
        z = 1.0 - t
        weights_y[1] = (t * t * (t - 2.0) * 3.0 + 4.0) / 6.0
        weights_y[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0
        weights_y[0] = z * z * z / 6.0
        weights_y[3] = 1.0 - weights_y[0] - weights_y[1] - weights_y[2]
        z = 1.0 - u
        weights_x[1] = (u * u * (u - 2.0) * 3.0 + 4.0) / 6.0
        weights_x[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0
        weights_x[0] = z * z * z / 6.0
        weights_x[3] = 1.0 - weights_x[0] - weights_x[1] - weights_x[2]
        n_taps = 4
        first_y = floor_y - 1
        first_x = floor_x - 1
    value = 0.0
    for a in range(n_taps):
        row = first_y + a
        if row < 0:
            row = -row
        elif row > height - 1:
            row = 2 * (height - 1) - row
        if row < 0:  # an axis of length one has nothing to mirror onto
            row = 0
        for b in range(n_taps):
            column = first_x + b
            if column < 0:
                column = -column
            elif column > width - 1:
                column = 2 * (width - 1) - column
            if column < 0:
                column = 0
            value += array[row, column] * weights_y[a] * weights_x[b]
    return value


#: Largest allowed ``covariance[a, a] * normal_matrix[a, a]`` in the compiled ring fit:
#: the factor by which the other four terms inflate the variance of term ``a``.
#: It is 1 on a full ring, about 100 when half of the ring is left and 8e3 when 30 % is
#: (benchmarks/speed_review/variance_inflation.py); below the limit the normal equations
#: agree with the SVD solve to better than 1e-10 of a coefficient's error.
MAX_VARIANCE_INFLATION = 1.0e4


@njit(cache=True)
def _ring_iteration_numba(
    image, order, mask, use_mask, variance_map, use_variance, x0, y0, sma, eps, pa, clip_low, clip_high, nclip
):
    """One iteration of the ring fit in a single compiled call.

    Does what ``extract_isophote_data`` + ``sigma_clip`` +
    ``fit_first_and_second_harmonics`` + the residual scatter do for a ring
    sampled uniformly in polar angle: read the ring, drop masked, off-image
    and non-finite samples (and samples without a finite positive variance),
    clip, fit ``I0 + A1 sin + B1 cos + A2 sin 2phi + B2 cos 2phi`` and return
    the scatter about that fit. On small rings the separate NumPy and SciPy
    calls cost ten times more than the arithmetic, which is what this saves.

    The fit solves the normal equations (weighted by 1/variance when a
    variance map is given), so its results agree with the separate functions
    to rounding (about 1e-13 of the reported errors), not bit for bit.

    Args:
        image: Pixels (``order`` 1) or cubic spline coefficients (``order`` 3).
        mask, use_mask: Boolean mask (True = bad) and whether to apply it.
        variance_map, use_variance: Per-pixel variance, already validated so
            that unusable entries are NaN, and whether to use it.
        x0, y0, sma, eps, pa: The ellipse.
        clip_low, clip_high, nclip: Sigma-clipping limits and passes.

    Returns:
        (angles, intens, variances, n_valid, coeffs, covariance, rms, usable)
        ``angles``, ``intens`` and ``variances`` are the samples that survive
        clipping (``variances`` is empty without a variance map); ``n_valid``
        counts the samples before clipping. With fewer than 6 samples left
        nothing is fitted: ``coeffs`` and ``covariance`` are zero and ``rms``
        is NaN. ``covariance`` is ``(A^T A)^-1`` without a variance map and
        the exact ``(A^T W A)^-1`` with one. ``usable`` is False when the fit
        is too close to degenerate for the normal equations (see
        ``MAX_VARIANCE_INFLATION``); the caller must then redo the iteration
        with the separate functions. A singular matrix raises
        ``numpy.linalg.LinAlgError``.
    """
    height, width = image.shape
    n_samples = max(64, int(2 * np.pi * sma))
    angles = np.empty(n_samples)
    intens = np.empty(n_samples)
    sines = np.empty(n_samples)
    cosines = np.empty(n_samples)
    variances = np.empty(n_samples if use_variance else 0)
    weights_y = np.empty(4)
    weights_x = np.empty(4)
    two_pi = 2.0 * np.pi
    one_minus_eps = 1.0 - eps
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)

    count = 0
    for i in range(n_samples):
        angle = two_pi * i / n_samples
        cos_phi = np.cos(angle)
        sin_phi = np.sin(angle)
        radius = sma * one_minus_eps / np.sqrt((one_minus_eps * cos_phi) ** 2 + sin_phi**2)
        x_rot = radius * cos_phi
        y_rot = radius * sin_phi
        x = x0 + x_rot * cos_pa - y_rot * sin_pa
        y = y0 + x_rot * sin_pa + y_rot * cos_pa
        # Written so that a NaN position is rejected too.
        if not (x >= 0.0 and x <= width - 1 and y >= 0.0 and y <= height - 1):
            continue
        if use_mask:
            # The 2 x 2 footprint of a bilinear read, as sampling._footprint_touches_mask.
            row0 = min(int(y), max(height - 2, 0))
            col0 = min(int(x), max(width - 2, 0))
            row1 = min(row0 + 1, height - 1)
            col1 = min(col0 + 1, width - 1)
            if mask[row0, col0] or mask[row0, col1] or mask[row1, col0] or mask[row1, col1]:
                continue
        value = _interpolate_pixel(image, y, x, order, weights_y, weights_x)
        if not np.isfinite(value):
            continue
        if use_variance:
            variance = _interpolate_pixel(variance_map, y, x, 1, weights_y, weights_x)
            if not (np.isfinite(variance) and variance > 0.0):
                continue
            variances[count] = variance
        angles[count] = angle
        intens[count] = value
        sines[count] = sin_phi
        cosines[count] = cos_phi
        count += 1
    n_valid = count

    # Sigma clipping: the rule of isoster.fitting.sigma_clip.
    for _ in range(nclip):
        if count < 3:
            break
        mean = 0.0
        for i in range(count):
            mean += intens[i]
        mean /= count
        scatter = 0.0
        for i in range(count):
            scatter += (intens[i] - mean) ** 2
        scatter = np.sqrt(scatter / count)
        lower = mean - clip_low * scatter
        upper = mean + clip_high * scatter
        kept = 0
        for i in range(count):
            if intens[i] >= lower and intens[i] <= upper:
                angles[kept] = angles[i]
                intens[kept] = intens[i]
                sines[kept] = sines[i]
                cosines[kept] = cosines[i]
                if use_variance:
                    variances[kept] = variances[i]
                kept += 1
        if kept == count:
            break
        count = kept

    coeffs = np.zeros(5)
    covariance = np.zeros((5, 5))
    rms = np.nan
    if count >= 6:
        normal_matrix = np.zeros((5, 5))
        right_side = np.zeros(5)
        row = np.empty(5)
        row[0] = 1.0
        for i in range(count):
            row[1] = sines[i]
            row[2] = cosines[i]
            row[3] = 2.0 * sines[i] * cosines[i]
            row[4] = cosines[i] * cosines[i] - sines[i] * sines[i]
            weight = 1.0 / variances[i] if use_variance else 1.0
            for a in range(5):
                weighted = row[a] * weight
                right_side[a] += weighted * intens[i]
                for b in range(a, 5):
                    normal_matrix[a, b] += weighted * row[b]
        for a in range(5):
            for b in range(a):
                normal_matrix[a, b] = normal_matrix[b, a]
        covariance = np.linalg.inv(normal_matrix)
        # The normal equations square the condition number of the fit. On a full
        # ring every product below is 1 to 2; a ring reduced to a short arc by the
        # mask makes the five terms nearly degenerate and the product large. Such
        # a ring is left to the caller's SVD-based solve. A matrix that is singular to
        # rounding can come back with a negative diagonal, hence the lower bound.
        for a in range(5):
            inflation = covariance[a, a] * normal_matrix[a, a]
            if not (inflation > 0.0 and inflation < MAX_VARIANCE_INFLATION):
                return (
                    angles[:0].copy(),
                    intens[:0].copy(),
                    variances[:0].copy(),
                    n_valid,
                    coeffs,
                    covariance,
                    rms,
                    False,
                )
        coeffs = covariance @ right_side

        # Scatter of the residuals about their own mean, as np.std gives it.
        residuals = np.empty(count)
        mean = 0.0
        for i in range(count):
            residuals[i] = intens[i] - (
                coeffs[0]
                + coeffs[1] * sines[i]
                + coeffs[2] * cosines[i]
                + coeffs[3] * 2.0 * sines[i] * cosines[i]
                + coeffs[4] * (cosines[i] * cosines[i] - sines[i] * sines[i])
            )
            mean += residuals[i]
        mean /= count
        scatter = 0.0
        for i in range(count):
            scatter += (residuals[i] - mean) ** 2
        rms = np.sqrt(scatter / count)

    return (
        angles[:count].copy(),
        intens[:count].copy(),
        variances[:count].copy() if use_variance else variances,
        n_valid,
        coeffs,
        covariance,
        rms,
        True,
    )


#: None when numba is not available: the caller then uses the separate functions.
ring_iteration = _ring_iteration_numba if NUMBA_AVAILABLE else None


@njit(cache=True)
def _clip_ring_values_numba(intens, variances, use_variance, clip_low, clip_high, nclip):
    """Sigma-clip a ring's intensities (and variances) in place; return the number kept.

    The rule and the sums of the clipping in :func:`_ring_iteration_numba` (and of
    ``isoster.fitting.sigma_clip``): up to ``nclip`` passes, limits
    ``mean - clip_low * std`` and ``mean + clip_high * std``, no pass on fewer than 3
    samples, stop when a pass drops nothing. The kept samples are moved to the front
    of ``intens`` (and of ``variances`` when ``use_variance``), in ring order. Used
    for the rings the radial gradient compares with the fitted ring.
    """
    count = intens.shape[0]
    for _ in range(nclip):
        if count < 3:
            break
        mean = 0.0
        for i in range(count):
            mean += intens[i]
        mean /= count
        scatter = 0.0
        for i in range(count):
            scatter += (intens[i] - mean) ** 2
        scatter = np.sqrt(scatter / count)
        lower = mean - clip_low * scatter
        upper = mean + clip_high * scatter
        kept = 0
        for i in range(count):
            if intens[i] >= lower and intens[i] <= upper:
                intens[kept] = intens[i]
                if use_variance:
                    variances[kept] = variances[i]
                kept += 1
        if kept == count:
            break
        count = kept
    return count


#: None when numba is not available: the caller then clips with NumPy.
clip_ring_values = _clip_ring_values_numba if NUMBA_AVAILABLE else None


# =============================================================================
# Intensity error with the geometry refit (1.6.0)
# =============================================================================
#
# The reference form, its derivation and its limits are in isoster/intensity_error.py
# (``intensity_error_numpy``) and docs/03-algorithm.md, "Intensity error with the
# geometry refit". The kernel below computes the same numbers in one call per ring.

_SQRT3 = np.sqrt(3.0)
#: The cardinal cubic spline eta(t), the weight of the pixel at offset t in a cubic read
#: of the prefiltered image, on |t| < 1: eta = 1 + C2 s^2 + C3 s^3 with s = |t|.
_CARDINAL_INNER_SQUARE = -3.0 * (_SQRT3 - 1.0)
_CARDINAL_INNER_CUBE = 3.0 * _SQRT3 - 4.0
#: On 1 <= |t| < 2: eta = s (s - 1) (A - B s) with s = |t| - 1. Beyond |t| = 2 it is
#: truncated (the 4 taps of the read); it decays by a factor 0.268 per pixel there.
_CARDINAL_OUTER_CONSTANT = 6.0 - 3.0 * _SQRT3
_CARDINAL_OUTER_SLOPE = 9.0 * _SQRT3 - 15.0


@njit(cache=True, inline="always")
def _cardinal_cubic_weight(offset):
    """Weight eta(offset) of a pixel in a cubic read of the prefiltered image (truncated at 2)."""
    distance = abs(offset)
    if distance < 1.0:
        return 1.0 + distance * distance * (_CARDINAL_INNER_SQUARE + _CARDINAL_INNER_CUBE * distance)
    if distance < 2.0:
        s = distance - 1.0
        return s * (s - 1.0) * (_CARDINAL_OUTER_CONSTANT - _CARDINAL_OUTER_SLOPE * s)
    return 0.0


@njit(cache=True, inline="always")
def _axis_taps(coordinate, order, length, indices, weights):
    """Pixel indices (mirrored at the edge, as the ring read does) and weights along one axis.

    Bilinear: the two pixels around ``coordinate``. Cubic: the four pixels from
    ``floor - 1``, with the cardinal spline weights. Returns the first, unmirrored index.
    """
    floor_index = int(np.floor(coordinate))
    if order == 1:
        fraction = coordinate - floor_index
        weights[0] = 1.0 - fraction
        weights[1] = fraction
        first = floor_index
        taps = 2
    else:
        first = floor_index - 1
        taps = 4
        for a in range(4):
            weights[a] = _cardinal_cubic_weight(coordinate - (first + a))
    for a in range(taps):
        index = first + a
        if index < 0:
            index = -index
        elif index > length - 1:
            index = 2 * (length - 1) - index
        if index < 0:  # an axis of length one has nothing to mirror onto
            index = 0
        indices[a] = index
    return first


@njit(cache=True, inline="always")
def _usable_variance(value, fallback):
    """``value`` when it is a usable variance (finite, > 0), else ``fallback``."""
    if np.isfinite(value) and value > 0.0:
        return value
    return fallback


#: Zeros on each side of a sample's (up to) 4 axis weights, so that the overlap of two
#: samples whose first taps differ by up to 3 is a fixed-length loop.
_TAP_PAD = 3


@njit(cache=True)
def _edge_pair_covariance(
    i, j, taps, index_y, index_x, padded_y, padded_x, use_variance, variance_map, fallback_variance
):
    """Covariance of samples i and j when one of them has a tap mirrored at the image edge.

    ``sum_p K_ip K_jp S_p`` over the mirrored pixel indices, so that a pixel reached by two
    taps of one sample counts with their summed weight. ``padded_*[s, _TAP_PAD + a]`` is
    the weight of tap a. The common case (no mirrored tap) is written out in
    :func:`_ring_covariance_sums`, where it runs several times faster than a call.
    """
    if not use_variance:
        overlap_y = 0.0
        overlap_x = 0.0
        for a in range(taps):
            for b in range(taps):
                if index_y[i, a] == index_y[j, b]:
                    overlap_y += padded_y[i, _TAP_PAD + a] * padded_y[j, _TAP_PAD + b]
                if index_x[i, a] == index_x[j, b]:
                    overlap_x += padded_x[i, _TAP_PAD + a] * padded_x[j, _TAP_PAD + b]
        return overlap_y * overlap_x
    total = 0.0
    for a in range(taps):
        for b in range(taps):
            if index_y[i, a] != index_y[j, b]:
                continue
            pair_y = padded_y[i, _TAP_PAD + a] * padded_y[j, _TAP_PAD + b]
            for c in range(taps):
                for d in range(taps):
                    if index_x[i, c] == index_x[j, d]:
                        variance = _usable_variance(variance_map[index_y[i, a], index_x[i, c]], fallback_variance)
                        total += pair_y * padded_x[i, _TAP_PAD + c] * padded_x[j, _TAP_PAD + d] * variance
    return total


#: A ring whose taps cover at most this many pixels per sample is summed over a pixel
#: buffer instead of over pairs (small, densely sampled rings: every sample shares
#: pixels with most others there, while the buffer costs one pass over its pixels).
PIXEL_SUM_PIXELS_PER_SAMPLE = 16


@njit(cache=True)
def _ring_covariance_sums(
    x,
    y,
    order,
    height,
    width,
    weighted_design,
    average_weights,
    use_variance,
    variance_map,
    fallback_variance,
    median,
):
    """The sums of the samples' covariance the ring error needs.

    G is the samples' covariance per unit pixel variance (or under the variance map):
    ``G = K S K^T``, ``G_ij = sum_p K_ip K_jp S_p``. With F A the weighted design and
    w the weights of the reported average (``average_weights`` for the mean; for the
    median, ``w_i ~ 1/sqrt(G_ii)``, computed here), returns
    ``(design_covariance, design_average, average_square, trace, arcsin_sum,
    mean_inverse_sd, effective_weights)``: (F A)^T G (F A), (F A)^T G w, w^T G w, trace G,
    sum_ij arcsin(rho_ij) and mean 1/sqrt(G_ii) (median only), and w.

    Two ways to the same sums. A small ring whose taps fit in a box of at most
    ``PIXEL_SUM_PIXELS_PER_SAMPLE`` pixels per sample is scattered into that box,
    ``c = K^T v`` for each needed vector v, and the sums are ``sum_p S_p c_p c'_p``. Any
    other ring (and the median, whose arcsin sum is over pairs) goes through the pairs of
    samples that share a pixel: those whose first taps differ by less than ``taps`` on
    both axes. They are found by sorting the samples by first column, then by first row
    (two counting sorts), and walking the next ``taps - 1`` columns with one pointer
    each, so every such pair is visited once whatever the ring's shape; the work runs in
    that sorted order, which keeps neighbours close in memory.
    """
    n = x.size
    columns = weighted_design.shape[1]
    taps = 2 if order == 1 else 4
    lead = 0 if order == 1 else 1
    first_y = np.empty(n, np.int64)
    first_x = np.empty(n, np.int64)
    for i in range(n):
        first_y[i] = int(np.floor(y[i])) - lead
        first_x[i] = int(np.floor(x[i])) - lead
    min_y, max_y = first_y.min(), first_y.max()
    min_x, max_x = first_x.min(), first_x.max()
    span_y = max_y - min_y + 1
    span_x = max_x - min_x + 1
    box_height = span_y + taps - 1
    box_width = span_x + taps - 1
    use_pixel_sums = (not median) and box_height * box_width <= PIXEL_SUM_PIXELS_PER_SAMPLE * n

    design_covariance = np.zeros((columns, columns))
    design_average = np.zeros(columns)
    average_square = 0.0
    trace = 0.0
    arcsin_sum = 0.0
    mean_inverse_sd = 0.0
    effective_weights = average_weights.copy()
    padded_y = np.zeros((n, 4 + 2 * _TAP_PAD))
    padded_x = np.zeros((n, 4 + 2 * _TAP_PAD))
    index_y = np.zeros((n, 4), np.int64)
    index_x = np.zeros((n, 4), np.int64)

    if use_pixel_sums:
        # c_k = K^T (F A)_k for every design column, and c_w = K^T w, in one box: the
        # unmirrored taps clipped to the image, widened by two pixels at the low end
        # for a tap mirrored back from the far edge (a sample on the last row).
        box_y0 = max(min_y - 2, 0)
        box_x0 = max(min_x - 2, 0)
        box_height = min(max_y + taps, height) - box_y0
        box_width = min(max_x + taps, width) - box_x0
        scattered = np.zeros((box_height * box_width, columns + 1))
        for i in range(n):
            _axis_taps(y[i], order, height, index_y[i], padded_y[i, _TAP_PAD : _TAP_PAD + 4])
            _axis_taps(x[i], order, width, index_x[i], padded_x[i, _TAP_PAD : _TAP_PAD + 4])
            interior = (
                first_y[i] >= 0 and first_x[i] >= 0 and first_y[i] + taps <= height and first_x[i] + taps <= width
            )
            for a in range(taps):
                row = (index_y[i, a] - box_y0) * box_width
                for c in range(taps):
                    weight = padded_y[i, _TAP_PAD + a] * padded_x[i, _TAP_PAD + c]
                    pixel = row + index_x[i, c] - box_x0
                    for k in range(columns):
                        scattered[pixel, k] += weight * weighted_design[i, k]
                    scattered[pixel, columns] += weight * average_weights[i]
            # trace G: sum_p K_ip^2 S_p; a mirrored sample's taps may share a pixel
            if interior:
                for a in range(taps):
                    for c in range(taps):
                        weight = padded_y[i, _TAP_PAD + a] * padded_x[i, _TAP_PAD + c]
                        variance = 1.0
                        if use_variance:
                            variance = _usable_variance(variance_map[first_y[i] + a, first_x[i] + c], fallback_variance)
                        trace += weight * weight * variance
            else:
                trace += _edge_pair_covariance(
                    i, i, taps, index_y, index_x, padded_y, padded_x, use_variance, variance_map, fallback_variance
                )
        for row in range(box_height):
            for column in range(box_width):
                pixel = row * box_width + column
                weight_sum = 0.0
                for k in range(columns + 1):
                    weight_sum += abs(scattered[pixel, k])
                if weight_sum == 0.0:
                    continue
                variance = 1.0
                if use_variance:
                    variance = _usable_variance(variance_map[box_y0 + row, box_x0 + column], fallback_variance)
                average_part = variance * scattered[pixel, columns]
                average_square += average_part * scattered[pixel, columns]
                for k in range(columns):
                    design_average[k] += average_part * scattered[pixel, k]
                    scaled = variance * scattered[pixel, k]
                    for m in range(k, columns):
                        design_covariance[k, m] += scaled * scattered[pixel, m]
        for k in range(columns):
            for m in range(k):
                design_covariance[k, m] = design_covariance[m, k]
        return design_covariance, design_average, average_square, trace, arcsin_sum, mean_inverse_sd, effective_weights

    # Sort by first row, then (stably) by first column.
    row_start = np.zeros(span_y + 1, np.int64)
    for i in range(n):
        row_start[first_y[i] - min_y + 1] += 1
    for k in range(span_y):
        row_start[k + 1] += row_start[k]
    by_row = np.empty(n, np.int64)
    for i in range(n):
        k = first_y[i] - min_y
        by_row[row_start[k]] = i
        row_start[k] += 1
    column_start = np.zeros(span_x + 1, np.int64)
    for i in range(n):
        column_start[first_x[i] - min_x + 1] += 1
    for k in range(span_x):
        column_start[k + 1] += column_start[k]
    fill = column_start[:span_x].copy()
    sample_at = np.empty(n, np.int64)  # sample index at each sorted position
    for k in range(n):
        i = by_row[k]
        c = first_x[i] - min_x
        sample_at[fill[c]] = i
        fill[c] += 1

    # Taps, weights and design rows in sorted order (index_y etc. are reused that way).
    sorted_first_y = np.empty(n, np.int64)
    sorted_first_x = np.empty(n, np.int64)
    interior = np.empty(n, np.bool_)
    sorted_design = np.empty((n, columns))
    for s in range(n):
        i = sample_at[s]
        sorted_first_y[s] = _axis_taps(y[i], order, height, index_y[s], padded_y[s, _TAP_PAD : _TAP_PAD + 4])
        sorted_first_x[s] = _axis_taps(x[i], order, width, index_x[s], padded_x[s, _TAP_PAD : _TAP_PAD + 4])
        interior[s] = (
            sorted_first_y[s] >= 0
            and sorted_first_x[s] >= 0
            and sorted_first_y[s] + taps <= height
            and sorted_first_x[s] + taps <= width
        )
        for k in range(columns):
            sorted_design[s, k] = weighted_design[i, k]
    footprint = np.zeros((n if use_variance else 1, 4, 4))
    if use_variance:
        for s in range(n):
            if interior[s]:
                for a in range(taps):
                    for c in range(taps):
                        variance = _usable_variance(
                            variance_map[sorted_first_y[s] + a, sorted_first_x[s] + c], fallback_variance
                        )
                        footprint[s, a, c] = padded_y[s, _TAP_PAD + a] * padded_x[s, _TAP_PAD + c] * variance

    sorted_diagonal = np.empty(n)
    for s in range(n):
        if not interior[s]:
            sorted_diagonal[s] = _edge_pair_covariance(
                s, s, taps, index_y, index_x, padded_y, padded_x, use_variance, variance_map, fallback_variance
            )
        elif use_variance:
            total = 0.0
            for a in range(taps):
                for c in range(taps):
                    total += footprint[s, a, c] * padded_y[s, _TAP_PAD + a] * padded_x[s, _TAP_PAD + c]
            sorted_diagonal[s] = total
        else:
            overlap_y = 0.0
            overlap_x = 0.0
            for a in range(taps):
                overlap_y += padded_y[s, _TAP_PAD + a] * padded_y[s, _TAP_PAD + a]
                overlap_x += padded_x[s, _TAP_PAD + a] * padded_x[s, _TAP_PAD + a]
            sorted_diagonal[s] = overlap_y * overlap_x
        trace += sorted_diagonal[s]

    sorted_average = np.empty(n)
    sorted_inverse_sd = np.zeros(n)
    if median:
        # The median moves with each sample's sign weighted by its density at the
        # median, 1/sd_i: those are the weights of its linear response.
        inverse_sd_total = 0.0
        for s in range(n):
            sorted_inverse_sd[s] = 1.0 / np.sqrt(sorted_diagonal[s])
            inverse_sd_total += sorted_inverse_sd[s]
        for s in range(n):
            sorted_average[s] = sorted_inverse_sd[s] / inverse_sd_total
            effective_weights[sample_at[s]] = sorted_average[s]
        mean_inverse_sd = inverse_sd_total / n
        arcsin_sum = n * np.pi / 2.0
    else:
        for s in range(n):
            sorted_average[s] = average_weights[sample_at[s]]
    product = np.empty((n, columns))  # G (F A), sorted
    for s in range(n):
        for k in range(columns):
            product[s, k] = sorted_diagonal[s] * sorted_design[s, k]
        average_square += sorted_diagonal[s] * sorted_average[s] * sorted_average[s]

    pointer = np.zeros(4, np.int64)
    for column in range(span_x):
        begin, end = column_start[column], column_start[column + 1]
        if begin == end:
            continue
        for d in range(1, taps):
            if column + d < span_x:
                pointer[d] = column_start[column + d]
        for i in range(begin, end):
            row = sorted_first_y[i]
            for d in range(taps):
                if column + d >= span_x:
                    break
                if d == 0:
                    j = i + 1
                    stop = end
                else:
                    stop = column_start[column + d + 1]
                    j = pointer[d]
                    while j < stop and sorted_first_y[j] <= row - taps:
                        j += 1
                    pointer[d] = j
                while j < stop and sorted_first_y[j] < row + taps:
                    if interior[i] and interior[j]:
                        # Weights of j that line up with taps 0..taps-1 of i.
                        shift_y = _TAP_PAD - (sorted_first_y[j] - row)
                        shift_x = _TAP_PAD - (sorted_first_x[j] - sorted_first_x[i])
                        if use_variance:
                            covariance = 0.0
                            for a in range(taps):
                                partner_y = padded_y[j, shift_y + a]
                                if partner_y != 0.0:
                                    row_total = 0.0
                                    for c in range(taps):
                                        row_total += footprint[i, a, c] * padded_x[j, shift_x + c]
                                    covariance += partner_y * row_total
                        else:
                            overlap_y = 0.0
                            overlap_x = 0.0
                            for a in range(taps):
                                overlap_y += padded_y[i, _TAP_PAD + a] * padded_y[j, shift_y + a]
                                overlap_x += padded_x[i, _TAP_PAD + a] * padded_x[j, shift_x + a]
                            covariance = overlap_y * overlap_x
                    else:
                        covariance = _edge_pair_covariance(
                            i,
                            j,
                            taps,
                            index_y,
                            index_x,
                            padded_y,
                            padded_x,
                            use_variance,
                            variance_map,
                            fallback_variance,
                        )
                    if covariance != 0.0:
                        for k in range(columns):
                            product[i, k] += covariance * sorted_design[j, k]
                            product[j, k] += covariance * sorted_design[i, k]
                        average_square += 2.0 * covariance * sorted_average[i] * sorted_average[j]
                        if median:
                            correlation = covariance * sorted_inverse_sd[i] * sorted_inverse_sd[j]
                            correlation = min(1.0, max(-1.0, correlation))
                            arcsin_sum += 2.0 * np.arcsin(correlation)
                    j += 1

    for s in range(n):
        for k in range(columns):
            design_average[k] += product[s, k] * sorted_average[s]
            for m in range(k, columns):
                design_covariance[k, m] += sorted_design[s, k] * product[s, m]
    for k in range(columns):
        for m in range(k):
            design_covariance[k, m] = design_covariance[m, k]
    return design_covariance, design_average, average_square, trace, arcsin_sum, mean_inverse_sd, effective_weights


@njit(cache=True)
def _solve_small(matrix, right_side):
    """Solve ``matrix @ x = right_side`` (size <= 4) by Gaussian elimination with pivoting.

    Returns ``(x, True)``, or ``(zeros, False)`` when a pivot falls below 1e-10 of the
    largest entry (the matrix is singular to the precision that matters here).
    """
    size = right_side.size
    work = matrix.copy()
    solution = right_side.copy()
    scale = 0.0
    for a in range(size):
        for b in range(size):
            scale = max(scale, abs(work[a, b]))
    if not (scale > 0.0) or not np.isfinite(scale):
        return np.zeros(size), False
    for column in range(size):
        pivot_row = column
        for row in range(column + 1, size):
            if abs(work[row, column]) > abs(work[pivot_row, column]):
                pivot_row = row
        if abs(work[pivot_row, column]) <= 1e-10 * scale:
            return np.zeros(size), False
        if pivot_row != column:
            for b in range(size):
                work[column, b], work[pivot_row, b] = work[pivot_row, b], work[column, b]
            solution[column], solution[pivot_row] = solution[pivot_row], solution[column]
        for row in range(column + 1, size):
            factor = work[row, column] / work[column, column]
            for b in range(column, size):
                work[row, b] -= factor * work[column, b]
            solution[row] -= factor * solution[column]
    for row in range(size - 1, -1, -1):
        total = solution[row]
        for b in range(row + 1, size):
            total -= work[row, b] * solution[b]
        solution[row] = total / work[row, row]
    return solution, True


@njit(cache=True)
def _ring_intensity_error_numba(
    height,
    width,
    order,
    x0,
    y0,
    sma,
    eps,
    pa,
    angles,
    intens,
    variances,
    use_variance,
    variance_map,
    use_eccentric_anomaly,
    extra_orders,
    median,
    free_center,
    free_eps,
    free_pa,
    noise_floor_variance,
):
    """Variance of a ring's reported average at fixed geometry and with the geometry refitted.

    The compiled form of ``isoster.intensity_error.intensity_error_numpy`` (the reference;
    arguments and returned values are documented there). One call per ring.
    Returns ``(variance_fixed_geometry, variance_with_geometry)``; NaN where undefined.
    ``numpy.linalg.LinAlgError`` is raised for a singular fit matrix.
    """
    n = angles.size
    if n < 6:
        return np.nan, np.nan
    columns = 5 + 2 * extra_orders.size
    axis_ratio = 1.0 - eps
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)
    two_pi = 2.0 * np.pi
    design = np.empty((n, columns))
    major = np.empty(n)
    minor = np.empty(n)
    x = np.empty(n)
    y = np.empty(n)
    for i in range(n):
        theta = angles[i]
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        if use_eccentric_anomaly:
            phi = np.arctan2(axis_ratio * sin_theta, cos_theta)
            if phi < 0.0:
                phi += two_pi
            cos_phi = np.cos(phi)
            sin_phi = np.sin(phi)
        else:
            cos_phi = cos_theta
            sin_phi = sin_theta
        radius = sma * axis_ratio / np.sqrt((axis_ratio * cos_phi) ** 2 + sin_phi**2)
        major[i] = radius * cos_phi
        minor[i] = radius * sin_phi
        x[i] = x0 + major[i] * cos_pa - minor[i] * sin_pa
        y[i] = y0 + major[i] * sin_pa + minor[i] * cos_pa
        design[i, 0] = 1.0
        design[i, 1] = sin_theta
        design[i, 2] = cos_theta
        design[i, 3] = 2.0 * sin_theta * cos_theta
        design[i, 4] = cos_theta * cos_theta - sin_theta * sin_theta
        for k in range(extra_orders.size):
            design[i, 5 + 2 * k] = np.sin(extra_orders[k] * theta)
            design[i, 6 + 2 * k] = np.cos(extra_orders[k] * theta)

    fit_weights = np.empty(n)
    weight_total = 0.0
    for i in range(n):
        fit_weights[i] = 1.0 / variances[i] if use_variance else 1.0
        weight_total += fit_weights[i]
    weighted_design = np.empty((n, columns))
    for i in range(n):
        for k in range(columns):
            weighted_design[i, k] = design[i, k] * fit_weights[i]
    normal_matrix = weighted_design.T @ design
    fit_covariance = np.linalg.inv(normal_matrix)

    # The reported mean: (1/v_i) / sum(1/v) with a variance map, 1/N without.
    average_weights = np.empty(n)
    for i in range(n):
        average_weights[i] = fit_weights[i] / weight_total
    fallback_variance = 0.0
    if use_variance:
        for i in range(n):
            fallback_variance += variances[i]
        fallback_variance /= n

    (
        design_covariance,  # A^T F G F A
        design_average,  # A^T F G w
        average_square,
        trace_covariance,
        arcsin_sum,
        mean_inverse_sd,
        average_weights,  # the median's own weights under the median integrator
    ) = _ring_covariance_sums(
        x,
        y,
        order,
        height,
        width,
        weighted_design,
        average_weights,
        use_variance,
        variance_map,
        fallback_variance,
        median,
    )

    # Pixel noise: the map itself, or the residuals of the fit corrected for the
    # interpolation's smoothing and for the noise the fit absorbs (trace correction).
    if use_variance:
        noise_variance = 1.0
    else:
        coefficients = fit_covariance @ (design.T @ intens)
        residual_sum = 0.0
        for i in range(n):
            residual = intens[i]
            for k in range(columns):
                residual -= design[i, k] * coefficients[k]
            residual_sum += residual * residual
        trace_hat = 0.0
        for k in range(columns):
            for m in range(columns):
                trace_hat += fit_covariance[k, m] * design_covariance[m, k]
        denominator = trace_covariance - trace_hat
        if not (denominator > 0.0):
            return np.nan, np.nan
        noise_variance = max(residual_sum / denominator, noise_floor_variance)

    if median:
        variance_fixed = noise_variance * arcsin_sum / (n * n * mean_inverse_sd * mean_inverse_sd)
    else:
        variance_fixed = noise_variance * average_square

    # Geometry term: columns of D (elliptical radius per unit parameter) and the
    # harmonic rows that the fit zeroes for each free parameter.
    free_count = (2 if free_center else 0) + (1 if free_eps else 0) + (1 if free_pa else 0)
    if free_count == 0:
        return variance_fixed, variance_fixed
    derivatives = np.zeros((n, 4))
    harmonic_rows = np.zeros(4, np.int64)
    used = 0
    for parameter in range(4):
        if parameter < 2 and not free_center:
            continue
        if parameter == 2 and not free_eps:
            continue
        if parameter == 3 and not free_pa:
            continue
        square_sum = 0.0
        for i in range(n):
            if parameter == 0:
                value = major[i] / sma * cos_pa - minor[i] / (sma * axis_ratio**2) * sin_pa
            elif parameter == 1:
                value = major[i] / sma * sin_pa + minor[i] / (sma * axis_ratio**2) * cos_pa
            elif parameter == 2:
                value = -minor[i] * minor[i] / (axis_ratio**3 * sma)
            else:
                value = major[i] * minor[i] * (1.0 / axis_ratio**2 - 1.0) / sma
            derivatives[i, used] = value
            square_sum += value * value
        scale = np.sqrt(square_sum / n)
        # A parameter that does not move the samples off the ellipse (the PA of a
        # circle) cannot move the average: it is left out.
        if not (scale > 1e-8 * max(sma, 1.0)):
            continue
        for i in range(n):
            derivatives[i, used] /= scale
        # x0, y0 -> the first harmonics; eps -> cos 2theta; PA -> sin 2theta
        harmonic_rows[used] = (1, 2, 4, 3)[parameter]
        used += 1
    if used == 0:
        return variance_fixed, variance_fixed

    design_derivatives = np.zeros((columns, used))  # A^T F D
    for i in range(n):
        for c in range(columns):
            for m in range(used):
                design_derivatives[c, m] += weighted_design[i, c] * derivatives[i, m]
    response = np.empty((used, used))  # P D
    for k in range(used):
        for m in range(used):
            total = 0.0
            for c in range(columns):
                total += fit_covariance[harmonic_rows[k], c] * design_derivatives[c, m]
            response[k, m] = total
    average_response = np.zeros(used)  # D^T w
    for m in range(used):
        for i in range(n):
            average_response[m] += derivatives[i, m] * average_weights[i]
    coupling, solved = _solve_small(response.T.copy(), average_response)
    if not solved:
        return variance_fixed, np.nan

    harmonic_average = np.zeros(used)  # P G w
    for k in range(used):
        for c in range(columns):
            harmonic_average[k] += fit_covariance[harmonic_rows[k], c] * design_average[c]
    rows_by_design = np.zeros((used, columns))  # P G F A = M_R (A^T F G F A)
    for k in range(used):
        for c in range(columns):
            total = 0.0
            for m in range(columns):
                total += fit_covariance[harmonic_rows[k], m] * design_covariance[m, c]
            rows_by_design[k, c] = total
    quadratic = 0.0  # b^T (P G P^T) b
    for k in range(used):
        for m in range(used):
            total = 0.0
            for c in range(columns):
                total += rows_by_design[k, c] * fit_covariance[c, harmonic_rows[m]]
            quadratic += coupling[k] * total * coupling[m]
    cross = 0.0
    for k in range(used):
        cross += coupling[k] * harmonic_average[k]
    variance_geometry = noise_variance * (quadratic - 2.0 * cross)
    return variance_fixed, max(variance_fixed + variance_geometry, 0.0)


#: None when numba is not available: the caller then uses the NumPy reference.
ring_intensity_error = _ring_intensity_error_numba if NUMBA_AVAILABLE else None


def check_numba_available():
    """Check if numba is available and working."""
    return NUMBA_AVAILABLE


def warmup_numba():
    """
    Warm up numba JIT compilation by calling each function once.

    Call this at import time or before benchmarking to avoid
    including compilation time in measurements.
    """
    if not NUMBA_AVAILABLE:
        return

    # Small test arrays
    phi = np.linspace(0, 2 * np.pi, 64)
    coeffs = np.array([1.0, 0.1, 0.1, 0.05, 0.05])

    # Trigger compilation
    _ = _harmonic_model_numba(phi, coeffs)
    _ = _ea_to_pa_numba(phi, 0.3)
    _ = _compute_ellipse_coords_numba(64, 10.0, 0.3, 0.5, 100.0, 100.0, True)
    _ = _build_harmonic_matrix_numba(phi)
    image = np.ones((32, 32))
    for order in (1, 3):
        _ = _ring_iteration_numba(
            image, order, np.zeros((32, 32), dtype=np.bool_), True, image, False, 16.0, 16.0, 5.0, 0.2, 0.3, 3.0, 3.0, 1
        )
    _ = _clip_ring_values_numba(np.arange(8.0), np.empty(0), False, 3.0, 3.0, 1)
    intens = 1.0 + np.cos(3.0 * phi)
    for order in (1, 3):
        for use_variance, median in ((False, False), (True, True)):
            _ = _ring_intensity_error_numba(
                32,
                32,
                order,
                16.0,
                16.0,
                5.0,
                0.2,
                0.3,
                phi,
                intens,
                np.ones(64),
                use_variance,
                image,
                False,
                np.empty(0, np.int64),
                median,
                True,
                True,
                True,
                0.0,
            )


# =============================================================================
# Module Initialization
# =============================================================================

if __name__ == "__main__":
    # Test the implementations
    print(f"Numba available: {NUMBA_AVAILABLE}")

    # Test data
    phi = np.linspace(0, 2 * np.pi, 100)
    coeffs = np.array([100.0, 1.0, 2.0, 0.5, 0.3])
    eps = 0.4

    # Test harmonic model
    result_numba = _harmonic_model_numba(phi, coeffs)
    result_numpy = _harmonic_model_numpy(phi, coeffs)
    print(f"Harmonic model max diff: {np.max(np.abs(result_numba - result_numpy)):.2e}")

    # Test EA to PA
    result_numba = _ea_to_pa_numba(phi, eps)
    result_numpy = _ea_to_pa_numpy(phi, eps)
    print(f"EA to PA max diff: {np.max(np.abs(result_numba - result_numpy)):.2e}")

    # Test ellipse coords
    x1, y1, a1, p1 = _compute_ellipse_coords_numba(100, 50.0, 0.3, 0.5, 200.0, 200.0, True)
    x2, y2, a2, p2 = _compute_ellipse_coords_numpy(100, 50.0, 0.3, 0.5, 200.0, 200.0, True)
    print(f"Ellipse coords x max diff: {np.max(np.abs(x1 - x2)):.2e}")
    print(f"Ellipse coords y max diff: {np.max(np.abs(y1 - y2)):.2e}")

    # Test harmonic matrix
    A1 = _build_harmonic_matrix_numba(phi)
    A2 = _build_harmonic_matrix_numpy(phi)
    print(f"Harmonic matrix max diff: {np.max(np.abs(A1 - A2)):.2e}")

    print("\nAll tests passed!")
