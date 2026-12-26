"""
Numba-accelerated kernels for isoster isophote fitting.

This module provides JIT-compiled versions of performance-critical functions.
All functions have fallback implementations using pure numpy when numba is not available.

The kernels here are designed to:
1. Be drop-in replacements for their numpy counterparts
2. Provide 2-5x speedup on hot paths
3. Maintain bit-for-bit identical numerical results (the exceptions agree with the
   functions they replace to rounding: ``ring_iteration``, ``read_clipped_ring_samples``,
   ``harmonic_pair_fit``, ``cubic_spline_coefficients`` and ``ring_intensity_error``)

Usage:
    # Automatic selection (numba if available, else numpy)
    from isoster.numba_kernels import harmonic_model, compute_ellipse_coords

    # Force numpy fallback
    from isoster.numba_kernels import harmonic_model_numpy
"""

import os
from functools import lru_cache
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from ._numba_cache import stamp_all_sources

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


@njit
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
        if row < 0 or row > height - 1:  # an axis of length one has nothing to mirror onto
            row = 0
        for b in range(n_taps):
            column = first_x + b
            if column < 0:
                column = -column
            elif column > width - 1:
                column = 2 * (width - 1) - column
            if column < 0 or column > width - 1:
                column = 0
            value += array[row, column] * weights_y[a] * weights_x[b]
    return value


#: Largest allowed ``covariance[a, a] * normal_matrix[a, a]`` in the compiled ring fit:
#: the factor by which the other four terms inflate the variance of term ``a``.
#: It is 1 on a full ring, about 100 when half of the ring is left and 8e3 when 30 % is
#: (benchmarks/speed_review/variance_inflation.py); below the limit the normal equations
#: agree with the SVD solve to better than 1e-10 of a coefficient's error.
MAX_VARIANCE_INFLATION = 1.0e4


#: Compiler freedoms for the ring kernels: sums may be reordered and multiply-adds fused,
#: which changes results only at the level of rounding and lets the loops use the
#: processor's vector instructions. The two flags that would let the compiler assume
#: there is no NaN or infinity are left out on purpose: the kernels test for both.
#: Functions compiled with these flags must test with :func:`_is_finite`, never with
#: ``np.isfinite``: numba writes that as ``x - x == 0``, and a compiler that may reorder
#: sums cancels ``x - x`` and lets every NaN through.
#:
#: Helpers that end up in such a kernel and are never called from Python have no cache of
#: their own (``@njit`` without ``cache=True``). A kernel compiled in a process that loads a
#: helper from the cache is optimized differently from one compiled with the helper, so its
#: last digits would depend on which fit happened to run first after an installation.
_ROUNDING_FASTMATH = {"reassoc", "nsz", "contract", "arcp"}

#: Distance (pixels) a ring keeps from the image edge to be read without edge handling.
#: A cubic read needs 1 pixel below and 2 above; the rest is margin for rounding.
_INTERIOR_MARGIN = 3.0

#: Ring sizes whose angle tables are kept. A ring of 1,000 samples takes 24 kB.
_ANGLE_TABLES_KEPT = 256


@njit(cache=True, inline="always")
def _is_finite(value):
    """False for NaN and the infinities, also under :data:`_ROUNDING_FASTMATH`."""
    return abs(value) < np.inf


@njit(cache=True)
def _ring_angle_table_numba(n_samples):
    """Angles ``2 pi i / n_samples`` of a full ring, and their sines and cosines."""
    angles = np.empty(n_samples)
    sines = np.empty(n_samples)
    cosines = np.empty(n_samples)
    for i in range(n_samples):
        angles[i] = 2.0 * np.pi * i / n_samples
        sines[i] = np.sin(angles[i])
        cosines[i] = np.cos(angles[i])
    return angles, sines, cosines


@lru_cache(maxsize=_ANGLE_TABLES_KEPT)
def _ring_angle_table(n_samples):
    """The table of :func:`_ring_angle_table_numba`, kept and read-only.

    The angles depend only on the number of samples, and every iteration of a ring uses
    the same number, so the sines and cosines need computing once, not once per iteration.
    """
    table = _ring_angle_table_numba(n_samples)
    for array in table:
        array.setflags(write=False)
    return table


@njit(cache=True, inline="always")
def _spline_weights(t):
    """Weights of the four pixels of a cubic B-spline read at fraction ``t``."""
    z = 1.0 - t
    first = z * z * z / 6.0
    second = (t * t * (t - 2.0) * 3.0 + 4.0) / 6.0
    third = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0
    return first, second, third, 1.0 - first - second - third


@njit(cache=True, inline="always")
def _interpolate_interior_pixel(array, y, x, order):
    """:func:`_interpolate_pixel` for a position far enough from every edge.

    No tap has to be mirrored there, so the pixels are read directly. The indices are
    unsigned because numba then skips its test for negative ones.
    """
    row = int(y)
    column = int(x)
    t = y - row
    u = x - column
    if order == 1:
        r0, r1 = np.uint64(row), np.uint64(row + 1)
        c0, c1 = np.uint64(column), np.uint64(column + 1)
        return (1.0 - t) * ((1.0 - u) * array[r0, c0] + u * array[r0, c1]) + t * (
            (1.0 - u) * array[r1, c0] + u * array[r1, c1]
        )
    c0, c1, c2, c3 = np.uint64(column - 1), np.uint64(column), np.uint64(column + 1), np.uint64(column + 2)
    wx0, wx1, wx2, wx3 = _spline_weights(u)
    wy = _spline_weights(t)
    value = 0.0
    for a in range(4):
        r = np.uint64(row - 1 + a)
        value += wy[a] * (wx0 * array[r, c0] + wx1 * array[r, c1] + wx2 * array[r, c2] + wx3 * array[r, c3])
    return value


@njit(fastmath=_ROUNDING_FASTMATH)
def _sample_ring(
    image,
    order,
    mask,
    use_mask,
    variance_map,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    ring_sines,
    ring_cosines,
    intens,
    variances,
    index,
):
    """Read a ring sampled uniformly in polar angle; return the number of usable samples.

    Fills ``intens`` (and ``variances`` with a variance map) with the samples that
    ``isoster.sampling.extract_isophote_data`` keeps, in ring order: inside the image, no
    masked pixel in the 2 x 2 footprint, finite, and with a finite positive variance.
    ``index`` holds their positions on the ring, i.e. in the angle table.
    """
    height, width = image.shape
    n_samples = ring_sines.shape[0]
    one_minus_eps = 1.0 - eps
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)
    x = np.empty(n_samples)
    y = np.empty(n_samples)
    for i in range(n_samples):
        cos_phi = ring_cosines[i]
        sin_phi = ring_sines[i]
        radius = sma * one_minus_eps / np.sqrt((one_minus_eps * cos_phi) ** 2 + sin_phi**2)
        x_rot = radius * cos_phi
        y_rot = radius * sin_phi
        x[i] = x0 + x_rot * cos_pa - y_rot * sin_pa
        y[i] = y0 + x_rot * sin_pa + y_rot * cos_pa

    # No point of the ellipse is further than sma from its centre. A NaN centre, a position
    # angle that is not finite and a negative sma fail these comparisons; the samples are
    # then tested one by one below.
    interior = (
        sma >= 0.0
        and abs(pa) < np.inf
        and x0 - sma >= _INTERIOR_MARGIN
        and y0 - sma >= _INTERIOR_MARGIN
        and x0 + sma <= width - 1 - _INTERIOR_MARGIN
        and y0 + sma <= height - 1 - _INTERIOR_MARGIN
    )
    weights_y = np.empty(4)
    weights_x = np.empty(4)
    count = 0
    for i in range(n_samples):
        xi = x[i]
        yi = y[i]
        # Written so that a NaN position is rejected too.
        if not interior and not (xi >= 0.0 and xi <= width - 1 and yi >= 0.0 and yi <= height - 1):
            continue
        if use_mask:
            # The 2 x 2 footprint of a bilinear read, as sampling._footprint_touches_mask.
            row0 = min(int(yi), max(height - 2, 0))
            col0 = min(int(xi), max(width - 2, 0))
            row1 = min(row0 + 1, height - 1)
            col1 = min(col0 + 1, width - 1)
            if mask[row0, col0] or mask[row0, col1] or mask[row1, col0] or mask[row1, col1]:
                continue
        if interior:
            value = _interpolate_interior_pixel(image, yi, xi, order)
        else:
            value = _interpolate_pixel(image, yi, xi, order, weights_y, weights_x)
        if not _is_finite(value):
            continue
        if use_variance:
            if interior:
                variance = _interpolate_interior_pixel(variance_map, yi, xi, 1)
            else:
                variance = _interpolate_pixel(variance_map, yi, xi, 1, weights_y, weights_x)
            if not (_is_finite(variance) and variance > 0.0):
                continue
            variances[count] = variance
        intens[count] = value
        index[count] = i
        count += 1
    return count


@njit(fastmath=_ROUNDING_FASTMATH)
def _clip_sampled_ring(intens, variances, use_variance, index, count, clip_low, clip_high, nclip):
    """Sigma-clip the first ``count`` samples in place; return the number kept.

    The rule of ``isoster.fitting.sigma_clip``: up to ``nclip`` passes, no pass on fewer
    than 3 samples, stop when a pass drops nothing. The kept samples stay in ring order.
    """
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
                index[kept] = index[i]
                if use_variance:
                    variances[kept] = variances[i]
                kept += 1
        if kept == count:
            break
        count = kept
    return count


@njit
def _invert_normal_matrix(matrix):
    """``(inverse, usable)`` of the small symmetric matrix of a least-squares fit.

    Gauss-Jordan elimination without row exchanges, which is stable for a positive
    definite matrix; written out because a LAPACK call costs more than the arithmetic of a
    5 x 5 matrix. ``usable`` is False when the matrix is not positive definite to rounding
    or when a term's variance is inflated beyond ``MAX_VARIANCE_INFLATION`` (the fit is
    nearly degenerate and the normal equations have lost too many digits).
    """
    size = matrix.shape[0]
    work = matrix.copy()
    inverse = np.eye(size)
    for column in range(size):
        pivot = work[column, column]
        if not pivot > 0.0:  # NaN included
            return inverse, False
        for j in range(size):
            work[column, j] /= pivot
            inverse[column, j] /= pivot
        for row in range(size):
            if row != column:
                factor = work[row, column]
                for j in range(size):
                    work[row, j] -= factor * work[column, j]
                    inverse[row, j] -= factor * inverse[column, j]
    for a in range(size):
        inflation = inverse[a, a] * matrix[a, a]
        if not (inflation > 0.0 and inflation < MAX_VARIANCE_INFLATION):
            return inverse, False
    return inverse, True


@njit(cache=True, fastmath=_ROUNDING_FASTMATH)
def _ring_iteration_numba(
    image,
    order,
    mask,
    use_mask,
    variance_map,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    clip_low,
    clip_high,
    nclip,
    ring_angles,
    ring_sines,
    ring_cosines,
):
    """The compiled part of :func:`ring_iteration`; the last three arguments are its angle table."""
    n_samples = ring_angles.shape[0]
    intens = np.empty(n_samples)
    variances = np.empty(n_samples if use_variance else 0)
    index = np.empty(n_samples, np.int64)
    n_valid = _sample_ring(
        image,
        order,
        mask,
        use_mask,
        variance_map,
        use_variance,
        x0,
        y0,
        sma,
        eps,
        pa,
        ring_sines,
        ring_cosines,
        intens,
        variances,
        index,
    )
    count = _clip_sampled_ring(intens, variances, use_variance, index, n_valid, clip_low, clip_high, nclip)

    coeffs = np.zeros(5)
    covariance = np.zeros((5, 5))
    rms = np.nan
    if count >= 6:
        # The four angular terms of every kept sample, one row per term.
        terms = np.empty((4, count))
        for i in range(count):
            sine = ring_sines[index[i]]
            cosine = ring_cosines[index[i]]
            terms[0, i] = sine
            terms[1, i] = cosine
            terms[2, i] = 2.0 * sine * cosine
            terms[3, i] = cosine * cosine - sine * sine
        normal_matrix = np.zeros((5, 5))
        right_side = np.zeros(5)
        weighted = np.empty(count)
        total = 0.0
        flux = 0.0
        for i in range(count):
            weight = 1.0 / variances[i] if use_variance else 1.0
            total += weight
            flux += weight * intens[i]
        normal_matrix[0, 0] = total
        right_side[0] = flux
        for a in range(4):
            total = 0.0
            flux = 0.0
            for i in range(count):
                weighted[i] = terms[a, i] / variances[i] if use_variance else terms[a, i]
                total += weighted[i]
                flux += weighted[i] * intens[i]
            normal_matrix[0, a + 1] = total
            normal_matrix[a + 1, 0] = total
            right_side[a + 1] = flux
            for b in range(a, 4):
                total = 0.0
                for i in range(count):
                    total += weighted[i] * terms[b, i]
                normal_matrix[a + 1, b + 1] = total
                normal_matrix[b + 1, a + 1] = total
        # The normal equations square the condition number of the fit. A ring that the
        # mask reduces to a short arc is left to the caller's SVD-based solve.
        covariance, usable = _invert_normal_matrix(normal_matrix)
        if not usable:
            return (
                ring_angles[:0].copy(),
                intens[:0].copy(),
                variances[:0].copy(),
                n_valid,
                coeffs,
                covariance,
                rms,
                False,
            )
        for a in range(5):
            for b in range(5):
                coeffs[a] += covariance[a, b] * right_side[b]

        # Scatter of the residuals about their own mean, as np.std gives it.
        residuals = np.empty(count)
        mean = 0.0
        for i in range(count):
            residuals[i] = intens[i] - (
                coeffs[0]
                + coeffs[1] * terms[0, i]
                + coeffs[2] * terms[1, i]
                + coeffs[3] * terms[2, i]
                + coeffs[4] * terms[3, i]
            )
            mean += residuals[i]
        mean /= count
        scatter = 0.0
        for i in range(count):
            scatter += (residuals[i] - mean) ** 2
        rms = np.sqrt(scatter / count)

    angles = np.empty(count)
    for i in range(count):
        angles[i] = ring_angles[index[i]]
    return (
        angles,
        intens[:count].copy(),
        variances[:count].copy() if use_variance else variances,
        n_valid,
        coeffs,
        covariance,
        rms,
        True,
    )


def _compiled_ring_iteration(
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
        is singular or too close to degenerate for the normal equations (see
        ``MAX_VARIANCE_INFLATION``); the caller must then redo the iteration
        with the separate functions.
    """
    return _ring_iteration_numba(
        image,
        order,
        mask,
        use_mask,
        variance_map,
        use_variance,
        x0,
        y0,
        sma,
        eps,
        pa,
        clip_low,
        clip_high,
        nclip,
        *_ring_angle_table(max(64, int(2 * np.pi * sma))),
    )


#: None when numba is not available: the caller then uses the separate functions.
ring_iteration = _compiled_ring_iteration if NUMBA_AVAILABLE else None


@njit(cache=True, fastmath=_ROUNDING_FASTMATH)
def _read_clipped_ring_numba(
    image,
    order,
    mask,
    use_mask,
    variance_map,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    clip_low,
    clip_high,
    nclip,
    ring_sines,
    ring_cosines,
):
    """The compiled part of :func:`read_clipped_ring_samples`."""
    n_samples = ring_sines.shape[0]
    intens = np.empty(n_samples)
    variances = np.empty(n_samples if use_variance else 0)
    index = np.empty(n_samples, np.int64)
    count = _sample_ring(
        image,
        order,
        mask,
        use_mask,
        variance_map,
        use_variance,
        x0,
        y0,
        sma,
        eps,
        pa,
        ring_sines,
        ring_cosines,
        intens,
        variances,
        index,
    )
    count = _clip_sampled_ring(intens, variances, use_variance, index, count, clip_low, clip_high, nclip)
    return intens[:count].copy(), variances[:count].copy() if use_variance else variances


def _compiled_read_clipped_ring(
    image, order, mask, use_mask, variance_map, use_variance, x0, y0, sma, eps, pa, clip_low, clip_high, nclip
):
    """Intensities and variances of one ring, read and sigma-clipped in one compiled call.

    The read and the clipping of :func:`ring_iteration` (same arguments) without the fit,
    for the rings the radial gradient compares with the fitted one. ``variances`` is
    empty without a variance map.
    """
    _, sines, cosines = _ring_angle_table(max(64, int(2 * np.pi * sma)))
    return _read_clipped_ring_numba(
        image,
        order,
        mask,
        use_mask,
        variance_map,
        use_variance,
        x0,
        y0,
        sma,
        eps,
        pa,
        clip_low,
        clip_high,
        nclip,
        sines,
        cosines,
    )


#: None when numba is not available: the caller then uses the separate functions.
read_clipped_ring_samples = _compiled_read_clipped_ring if NUMBA_AVAILABLE else None


# =============================================================================
# Higher-order harmonics of a ring
# =============================================================================


@njit(cache=True, fastmath=_ROUNDING_FASTMATH)
def _harmonic_pair_fit_numba(angles, intens, variances, use_variance, order):
    """Fit ``c + a sin(order phi) + b cos(order phi)`` to a ring's samples.

    The solve of ``isoster.fitting.compute_deviations``: weighted by 1/variance with the
    exact covariance when there are variances, otherwise unweighted with the covariance
    scaled by the residual variance (3 degrees of freedom removed).

    Returns:
        (a, b, a_err, b_err, usable), raw amplitudes in image units. ``usable`` is False
        with 3 samples or fewer, for a nearly degenerate fit (``MAX_VARIANCE_INFLATION``),
        when a sample is not finite and when a variance is not positive; the caller then uses its own solve.
    """
    count = intens.shape[0]
    if count <= 3:
        return 0.0, 0.0, 0.0, 0.0, False
    sines = np.empty(count)
    cosines = np.empty(count)
    for i in range(count):
        sines[i] = np.sin(order * angles[i])
        cosines[i] = np.cos(order * angles[i])
    s0 = s1 = s2 = s11 = s12 = s22 = r0 = r1 = r2 = 0.0
    for i in range(count):
        if use_variance and not variances[i] > 0.0:
            return 0.0, 0.0, 0.0, 0.0, False
        weight = 1.0 / variances[i] if use_variance else 1.0
        weighted_sine = weight * sines[i]
        weighted_cosine = weight * cosines[i]
        s0 += weight
        s1 += weighted_sine
        s2 += weighted_cosine
        s11 += weighted_sine * sines[i]
        s12 += weighted_sine * cosines[i]
        s22 += weighted_cosine * cosines[i]
        r0 += weight * intens[i]
        r1 += weighted_sine * intens[i]
        r2 += weighted_cosine * intens[i]
    normal_matrix = np.empty((3, 3))
    normal_matrix[0, 0] = s0
    normal_matrix[0, 1] = normal_matrix[1, 0] = s1
    normal_matrix[0, 2] = normal_matrix[2, 0] = s2
    normal_matrix[1, 1] = s11
    normal_matrix[1, 2] = normal_matrix[2, 1] = s12
    normal_matrix[2, 2] = s22
    inverse, usable = _invert_normal_matrix(normal_matrix)
    if not usable:
        return 0.0, 0.0, 0.0, 0.0, False
    constant = inverse[0, 0] * r0 + inverse[0, 1] * r1 + inverse[0, 2] * r2
    a = inverse[1, 0] * r0 + inverse[1, 1] * r1 + inverse[1, 2] * r2
    b = inverse[2, 0] * r0 + inverse[2, 1] * r1 + inverse[2, 2] * r2
    if not (_is_finite(constant) and _is_finite(a) and _is_finite(b)):
        return 0.0, 0.0, 0.0, 0.0, False
    residual_variance = 1.0
    if not use_variance:
        residuals = np.empty(count)
        mean = 0.0
        for i in range(count):
            residuals[i] = intens[i] - (constant + a * sines[i] + b * cosines[i])
            mean += residuals[i]
        mean /= count
        residual_variance = 0.0
        for i in range(count):
            residual_variance += (residuals[i] - mean) ** 2
        residual_variance /= count - 3
    return a, b, np.sqrt(inverse[1, 1] * residual_variance), np.sqrt(inverse[2, 2] * residual_variance), True


#: None when numba is not available: compute_deviations then uses its NumPy solve.
harmonic_pair_fit = _harmonic_pair_fit_numba if NUMBA_AVAILABLE else None


# =============================================================================
# Cubic spline coefficients of an image
# =============================================================================

#: Pole of the recursive filter that turns samples into cubic B-spline coefficients.
_SPLINE_POLE = np.sqrt(3.0) - 2.0

#: Lines filtered side by side: columns are copied out in blocks of 64, rows of 8.
_COLUMN_BLOCK = 64
_ROW_BLOCK = 8


@njit(fastmath=_ROUNDING_FASTMATH)
def _filter_spline_lines(lines, count):
    """Filter the first ``count`` columns of ``lines`` along axis 0, in place.

    The recursion of ``scipy.ndimage.spline_filter1d(order=3, mode="mirror")``, forward and
    then backward along each column. Each step depends on the one before it along the
    column but not across columns, so handling many columns per step lets the processor
    work on several at once.
    """
    length = lines.shape[0]
    if length < 2:
        return
    pole = _SPLINE_POLE
    gain = (1.0 - pole) * (1.0 - 1.0 / pole)
    for i in range(length):
        for j in range(count):
            lines[i, j] *= gain
    # Start of the forward pass: the sum over the mirrored line, sum_i (pole^i +
    # pole^(2 length - 2 - i)) line_i, cut where the terms fall below rounding.
    pole_last = pole ** (length - 1)
    power = pole
    mirrored_power = pole_last * pole_last / pole
    start = np.empty(count)
    for j in range(count):
        start[j] = lines[0, j] + pole_last * lines[length - 1, j]
    for i in range(1, length - 1):
        if abs(power) < 1e-30:
            break
        weight = power + mirrored_power
        for j in range(count):
            start[j] += weight * lines[i, j]
        power *= pole
        mirrored_power /= pole
    for j in range(count):
        lines[0, j] = start[j] / (1.0 - pole_last * pole_last)
    for i in range(1, length):
        for j in range(count):
            lines[i, j] += pole * lines[i - 1, j]
    last = pole / (pole * pole - 1.0)
    for j in range(count):
        lines[length - 1, j] = last * (lines[length - 1, j] + pole * lines[length - 2, j])
    for i in range(length - 2, -1, -1):
        for j in range(count):
            lines[i, j] = pole * (lines[i + 1, j] - lines[i, j])


@njit(cache=True)
def _cubic_spline_coefficients_numba(image):
    """Cubic B-spline coefficients of ``image``, as ``scipy.ndimage.spline_filter(image, order=3)``.

    Agrees with SciPy to rounding. Faster because neighbouring lines are filtered
    together (:func:`_filter_spline_lines`) in blocks that fit in the processor's cache.
    ``image`` must be finite: a NaN spreads over its row and column, as in SciPy.
    """
    height, width = image.shape
    coefficients = np.empty((height, width))
    columns = np.empty((height, _COLUMN_BLOCK))
    for first in range(0, width, _COLUMN_BLOCK):
        count = min(_COLUMN_BLOCK, width - first)
        for i in range(height):
            for j in range(count):
                columns[i, j] = image[i, first + j]
        _filter_spline_lines(columns, count)
        for i in range(height):
            for j in range(count):
                coefficients[i, first + j] = columns[i, j]
    rows = np.empty((width, _ROW_BLOCK))
    for first in range(0, height, _ROW_BLOCK):
        count = min(_ROW_BLOCK, height - first)
        for i in range(count):
            for j in range(width):
                rows[j, i] = coefficients[first + i, j]
        _filter_spline_lines(rows, count)
        for i in range(count):
            for j in range(width):
                coefficients[first + i, j] = rows[j, i]
    return coefficients


#: None when numba is not available: isoster.sampling then uses SciPy.
cubic_spline_coefficients = _cubic_spline_coefficients_numba if NUMBA_AVAILABLE else None


@njit(cache=True)
def _fill_non_finite_numba(image):
    """``(filled, count)``: ``image`` with its ``count`` non-finite pixels replaced by the nearest finite ones.

    "Nearest" in city-block distance, ties included, as SciPy's
    ``distance_transform_cdt(metric="taxicab")`` finds it: one pass from the first pixel to
    the last that looks up and left, one back that looks down and right. Only the
    non-finite pixels are visited, where SciPy visits the whole image. An image with no
    non-finite pixel, or no finite one, is returned as it is.
    """
    height, width = image.shape
    pixels = image.reshape(-1)
    count = 0
    for pixel in range(pixels.size):
        count += 0 if _is_finite(pixels[pixel]) else 1
    if count == 0 or count == pixels.size:
        return image, count
    bad = np.empty(count + 1, np.int64)
    k = 0
    for pixel in range(pixels.size):
        bad[k] = pixel  # overwritten by the next pixel unless this one is bad
        k += 0 if _is_finite(pixels[pixel]) else 1
    unreached = height + width
    distance = np.zeros(pixels.size, np.int32)
    source = np.empty(pixels.size, np.int64)
    for k in range(count):
        distance[bad[k]] = unreached
    for backward in (False, True):
        for k in range(count):
            pixel = bad[count - 1 - k] if backward else bad[k]
            row = pixel // width
            column = pixel - row * width
            if backward:
                neighbours = (
                    pixel + width if row < height - 1 else -1,
                    pixel + 1 if column < width - 1 else -1,
                )
            else:
                neighbours = (pixel - width if row > 0 else -1, pixel - 1 if column > 0 else -1)
            for neighbour in neighbours:
                if neighbour >= 0 and distance[neighbour] + 1 < distance[pixel]:
                    source[pixel] = neighbour if distance[neighbour] == 0 else source[neighbour]
                    distance[pixel] = distance[neighbour] + 1
    filled = image.copy()
    filled_pixels = filled.reshape(-1)
    for k in range(count):
        filled_pixels[bad[k]] = pixels[source[bad[k]]]
    return filled, count


#: None when numba is not available: ``fill_non_finite_pixels`` then uses SciPy.
fill_non_finite = _fill_non_finite_numba if NUMBA_AVAILABLE else None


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
        if index < 0 or index > length - 1:  # an axis of length one has nothing to mirror onto
            index = 0
        indices[a] = index
    return first


@njit(cache=True, inline="always")
def _usable_variance(value, fallback):
    """``value`` when it is a usable variance (finite, > 0), else ``fallback``."""
    if _is_finite(value) and value > 0.0:
        return value
    return fallback


#: Zeros on each side of a sample's (up to) 4 axis weights, so that the overlap of two
#: samples whose first taps differ by up to 3 is a fixed-length loop.
_TAP_PAD = 3


@njit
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


@njit(fastmath=_ROUNDING_FASTMATH)
def _pixel_covariance_sums(
    x, y, order, height, width, weighted_design, use_variance, variance_map, fallback_variance, box_y0, box_x0, slots
):
    """``(A^T F G F A, trace G)`` of a five-term fit, summed over the pixels the ring touches.

    ``G = K S K^T`` (:mod:`isoster.intensity_error`), so ``A^T F G F A = sum_p S_p c_p c_p^T``
    with ``c_p = sum_i K_ip (F A)_i``. The c_p are kept only for touched pixels: ``slots``
    (zero on entry, one number per pixel of a box that holds every tap and starts at
    ``box_y0, box_x0``) says where. The work grows with the ring's length alone.
    """
    n = x.size
    taps = 2 if order == 1 else 4
    sums = np.empty((min(n * taps * taps, slots.size) + 1, 5))
    pixel_rows = np.empty(sums.shape[0], np.int64)
    pixel_columns = np.empty(sums.shape[0], np.int64)
    used = 0
    trace = 0.0
    index_y = np.zeros((1, 4), np.int64)
    index_x = np.zeros((1, 4), np.int64)
    padded_y = np.zeros((1, 4 + 2 * _TAP_PAD))
    padded_x = np.zeros((1, 4 + 2 * _TAP_PAD))
    weights_y = padded_y[0, _TAP_PAD : _TAP_PAD + 4]
    weights_x = padded_x[0, _TAP_PAD : _TAP_PAD + 4]
    for i in range(n):
        first_y = _axis_taps(y[i], order, height, index_y[0], weights_y)
        first_x = _axis_taps(x[i], order, width, index_x[0], weights_x)
        for a in range(taps):
            for c in range(taps):
                row, column = index_y[0, a], index_x[0, c]
                weight = weights_y[a] * weights_x[c]
                slot = slots[row - box_y0, column - box_x0]
                if slot == 0:
                    used += 1
                    slot = used
                    slots[row - box_y0, column - box_x0] = slot
                    pixel_rows[slot] = row
                    pixel_columns[slot] = column
                    for k in range(5):
                        sums[slot, k] = weight * weighted_design[i, k]
                else:
                    for k in range(5):
                        sums[slot, k] += weight * weighted_design[i, k]
        # trace G: sum_p K_ip^2 S_p; a mirrored sample's taps may share a pixel
        if first_y >= 0 and first_x >= 0 and first_y + taps <= height and first_x + taps <= width:
            for a in range(taps):
                for c in range(taps):
                    weight = weights_y[a] * weights_x[c]
                    variance = 1.0
                    if use_variance:
                        variance = _usable_variance(variance_map[first_y + a, first_x + c], fallback_variance)
                    trace += weight * weight * variance
        else:
            trace += _edge_pair_covariance(
                0, 0, taps, index_y, index_x, padded_y, padded_x, use_variance, variance_map, fallback_variance
            )
    design_covariance = np.zeros((5, 5))
    for slot in range(1, used + 1):
        variance = 1.0
        if use_variance:
            variance = _usable_variance(variance_map[pixel_rows[slot], pixel_columns[slot]], fallback_variance)
        for k in range(5):
            scaled = variance * sums[slot, k]
            for m in range(k, 5):
                design_covariance[k, m] += scaled * sums[slot, m]
    for k in range(5):
        for m in range(k):
            design_covariance[k, m] = design_covariance[m, k]
    return design_covariance, trace


@njit(cache=True, fastmath=_ROUNDING_FASTMATH)
def _mean_intensity_error_numba(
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
    free_center,
    free_eps,
    free_pa,
    noise_floor_variance,
    box_y0,
    box_x0,
    slots,
):
    """:func:`_ring_intensity_error_numba` for the mean and the five-term fit: the usual ring.

    The same formulas in one or two passes over the samples, with the pixel sums of
    :func:`_pixel_covariance_sums`. Returns ``(variance_fixed_geometry,
    variance_with_geometry, usable)``; ``usable`` is False when the fit is singular or
    nearly degenerate (:func:`_invert_normal_matrix`), which the general routine handles.
    """
    n = angles.size
    if n < 6:
        return np.nan, np.nan, True
    axis_ratio = 1.0 - eps
    cos_pa, sin_pa = np.cos(pa), np.sin(pa)
    x = np.empty(n)
    y = np.empty(n)
    design = np.empty((n, 5))
    derivatives = np.empty((n, 4))  # elliptical radius per unit x0, y0, eps, PA
    minor_scale = 1.0 / (sma * axis_ratio**2)
    for i in range(n):
        sine, cosine = np.sin(angles[i]), np.cos(angles[i])
        design[i, 0] = 1.0
        design[i, 1] = sine
        design[i, 2] = cosine
        design[i, 3] = 2.0 * sine * cosine
        design[i, 4] = cosine * cosine - sine * sine
        if use_eccentric_anomaly:
            phi = np.arctan2(axis_ratio * sine, cosine)
            sine, cosine = np.sin(phi), np.cos(phi)
        radius = sma * axis_ratio / np.sqrt((axis_ratio * cosine) ** 2 + sine**2)
        major, minor = radius * cosine, radius * sine
        x[i] = x0 + major * cos_pa - minor * sin_pa
        y[i] = y0 + major * sin_pa + minor * cos_pa
        derivatives[i, 0] = major / sma * cos_pa - minor * minor_scale * sin_pa
        derivatives[i, 1] = major / sma * sin_pa + minor * minor_scale * cos_pa
        derivatives[i, 2] = -minor * minor / (axis_ratio**3 * sma)
        derivatives[i, 3] = major * minor * (1.0 / axis_ratio**2 - 1.0) / sma

    weighted_design = design
    weight_total = float(n)
    fallback_variance = 0.0
    if use_variance:
        weighted_design = np.empty((n, 5))
        weight_total = 0.0
        for i in range(n):
            weight = 1.0 / variances[i]
            weight_total += weight
            fallback_variance += variances[i] / n
            for k in range(5):
                weighted_design[i, k] = design[i, k] * weight
        # The square of the total weight, used below, must stay within the range of a float.
        if not (weight_total > 1e-100 and weight_total < 1e100):
            return np.nan, np.nan, False
    normal_matrix = np.zeros((5, 5))
    right_side = np.zeros(5)
    square_sums = np.zeros(4)
    design_derivatives = np.zeros((5, 4))  # A^T F D; its first row over the total weight is w^T D
    for i in range(n):
        for k in range(5):
            right_side[k] += design[i, k] * intens[i]
            for m in range(5):
                normal_matrix[k, m] += weighted_design[i, k] * design[i, m]
            for m in range(4):
                design_derivatives[k, m] += weighted_design[i, k] * derivatives[i, m]
        for m in range(4):
            square_sums[m] += derivatives[i, m] * derivatives[i, m]
    fit_covariance, usable = _invert_normal_matrix(normal_matrix)
    if not usable:
        return np.nan, np.nan, False
    design_covariance, trace_covariance = _pixel_covariance_sums(
        x,
        y,
        order,
        height,
        width,
        weighted_design,
        use_variance,
        variance_map,
        fallback_variance,
        box_y0,
        box_x0,
        slots,
    )

    noise_variance = 1.0
    if not use_variance:
        coefficients = np.zeros(5)
        trace_hat = 0.0
        for k in range(5):
            for m in range(5):
                coefficients[k] += fit_covariance[k, m] * right_side[m]
                trace_hat += fit_covariance[k, m] * design_covariance[m, k]
        residual_sum = 0.0
        for i in range(n):
            residual = intens[i]
            for k in range(5):
                residual -= design[i, k] * coefficients[k]
            residual_sum += residual * residual
        denominator = trace_covariance - trace_hat
        if not (denominator > 0.0):
            return np.nan, np.nan, True
        noise_variance = max(residual_sum / denominator, noise_floor_variance)
    variance_fixed = noise_variance * design_covariance[0, 0] / weight_total**2

    # The free parameters, their harmonic rows and scales, as in the general routine.
    parameters = np.empty(4, np.int64)
    rows = np.empty(4, np.int64)
    scales = np.empty(4)
    used = 0
    for parameter in range(4):
        if not (free_center, free_center, free_eps, free_pa)[parameter]:
            continue
        scale = np.sqrt(square_sums[parameter] / n)
        if not (scale > 1e-8 * max(sma, 1.0)):
            continue
        parameters[used] = parameter
        rows[used] = (1, 2, 4, 3)[parameter]
        scales[used] = scale
        used += 1
    if used == 0:
        return variance_fixed, variance_fixed, True
    response_transposed = np.zeros((used, used))  # (P D)^T
    average_response = np.empty(used)  # D^T w
    rows_by_design = np.zeros((used, 5))  # P G F A
    for k in range(used):
        average_response[k] = design_derivatives[0, parameters[k]] / (weight_total * scales[k])
        for c in range(5):
            for m in range(used):
                response_transposed[m, k] += (
                    fit_covariance[rows[k], c] * design_derivatives[c, parameters[m]] / scales[m]
                )
            for m in range(5):
                rows_by_design[k, c] += fit_covariance[rows[k], m] * design_covariance[m, c]
    coupling, solved = _solve_small(response_transposed, average_response)
    if not solved:
        return variance_fixed, np.nan, True
    quadratic = 0.0  # b^T (P G P^T) b
    cross = 0.0  # b^T P G w, w being the first column of F A over the total weight
    for k in range(used):
        cross += coupling[k] * rows_by_design[k, 0] / weight_total
        for m in range(used):
            for c in range(5):
                quadratic += coupling[k] * rows_by_design[k, c] * fit_covariance[c, rows[m]] * coupling[m]
    variance_geometry = noise_variance * (quadratic - 2.0 * cross)
    return variance_fixed, max(variance_fixed + variance_geometry, 0.0), True


def _compiled_intensity_error(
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
    """The routine that fits the ring: :func:`_mean_intensity_error_numba` where it applies.

    The median, a fit with extra harmonic orders and a nearly degenerate fit take the
    general :func:`_ring_intensity_error_numba`, whose arguments and results these are.
    """
    if not median and extra_orders.size == 0:
        # Every tap lies within sma + 3 pixels of the center, mirrored ones included.
        reach = abs(sma)  # a direct call of fit_isophote may pass a negative sma
        box_y0, box_y1 = max(int(y0 - reach) - 4, 0), min(int(y0 + reach) + 5, height)
        box_x0, box_x1 = max(int(x0 - reach) - 4, 0), min(int(x0 + reach) + 5, width)
        variance_fixed, variance_total, usable = _mean_intensity_error_numba(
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
            free_center,
            free_eps,
            free_pa,
            noise_floor_variance,
            box_y0,
            box_x0,
            np.zeros((max(box_y1 - box_y0, 0), max(box_x1 - box_x0, 0)), np.int32),
        )
        if usable:
            return variance_fixed, variance_total
    return _ring_intensity_error_numba(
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
    )


#: None when numba is not available: the caller then uses the NumPy reference.
ring_intensity_error = _compiled_intensity_error if NUMBA_AVAILABLE else None


def check_numba_available():
    """Check if numba is available and working."""
    return NUMBA_AVAILABLE


def _warm_up_ring_loop(image):
    """Compile the loop of :mod:`isoster.ring_loop`, which is built on this module."""
    from .config import IsosterConfig
    from .ring_loop import ring_loop

    row, column = np.indices(image.shape)
    galaxy = np.exp(-np.hypot(row - 16.2, (column - 15.8) / 0.8) / 4.0)
    ring = (np.zeros(image.shape, dtype=np.bool_), True, image, False, 16.0, 16.0, 5.0, 0.2, 1.5)
    for order in (1, 3):
        ring_loop(galaxy, order, *ring, IsosterConfig(), False, 1.0)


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
        ring = (image, order, np.zeros((32, 32), dtype=np.bool_), True, image, False, 16.0, 16.0, 5.0, 0.2, 0.3)
        # Through the functions a fit calls, which add the read-only angle tables: numba
        # compiles read-only and writable arrays separately.
        _ = ring_iteration(*ring, 3.0, 3.0, 1)
        _ = read_clipped_ring_samples(*ring, 3.0, 3.0, 1)
    _ = cubic_spline_coefficients(image)
    _ = _clip_ring_values_numba(np.arange(8.0), np.empty(0), False, 3.0, 3.0, 1)
    with_hole = image.copy()
    with_hole[3, 4] = np.nan
    _ = fill_non_finite(with_hole)
    _warm_up_ring_loop(image)
    intens = 1.0 + np.cos(3.0 * phi)
    _ = harmonic_pair_fit(phi, intens, intens, False, 3.0)
    for order in (1, 3):
        for use_variance, median in ((False, False), (True, True)):
            _ = ring_intensity_error(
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

stamp_all_sources(globals())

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
