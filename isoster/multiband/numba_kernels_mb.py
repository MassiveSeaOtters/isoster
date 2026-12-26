"""
Numba-accelerated kernels for multi-band joint design matrix construction.

This module provides JIT-compiled builders for the
``(B·N × (B + 4))``-shaped joint design matrix used by the multi-band
fitter, where ``B`` is the number of bands and ``N`` is the per-band
sample count. Rows are stacked band-by-band; the row corresponding to
band ``b`` and angle ``φᵢ`` has the structure

    row[b·N + i]  =  [δ_{0b}, δ_{1b}, …, δ_{(B-1)b},
                      sin(φᵢ), cos(φᵢ), sin(2φᵢ), cos(2φᵢ)]

where the per-band indicator block (``B`` columns) parameterizes
per-band nuisance background terms ``I0_b``, and the shared trailing
4-column block parameterizes the geometric harmonic coefficients
``(A1, B1, A2, B2)``.

The numba kernel writes the indicator block efficiently as a
band-diagonal pattern; the harmonic block is identical to the
single-band design matrix per row, repeated across bands.

Includes a NumPy fallback when numba is unavailable. Same pattern as
``isoster.numba_kernels``: a ``@njit`` decorator that becomes a no-op
when ``NUMBA_AVAILABLE = False`` or ``NUMBA_DISABLE_JIT=1``.
"""

import os
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .. import numba_kernels
from .._numba_cache import stamp_all_sources
from ..numba_kernels import _compute_ellipse_coords_numba

# Mirror the single-band kernel's numba availability detection.
try:
    from numba import njit  # type: ignore[import-not-found]

    NUMBA_AVAILABLE = os.environ.get("NUMBA_DISABLE_JIT", "0") != "1"
except ImportError:
    NUMBA_AVAILABLE = False

if not NUMBA_AVAILABLE:

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


# The single-band routine, compiled a second time. Sharing the compiled one would make the last
# digits of a single-band fit depend on whether a multi-band fit was compiled before it: see the
# note at ``numba_kernels._ROUNDING_FASTMATH``.
_invert_normal_matrix = numba_kernels._invert_normal_matrix
if NUMBA_AVAILABLE:
    _invert_normal_matrix = njit(_invert_normal_matrix.py_func)


@njit(cache=True)
def _build_joint_design_matrix_numba(phi, n_bands):
    """
    Build the (B·N × (B + 4)) joint design matrix (numba-accelerated).

    For each kept sample index `i` and band index `b`:
        row = b * N + i
        col 0..B-1 : indicator (1.0 if col == b, else 0.0)
        col B+0    : sin(φᵢ)
        col B+1    : cos(φᵢ)
        col B+2    : sin(2 φᵢ)
        col B+3    : cos(2 φᵢ)

    The right-hand side is constructed by the caller as the
    band-stacked intensity vector ``ravel`` over the same row order.

    Parameters
    ----------
    phi : ndarray
        Shape (N,). Angle in radians. The same shared ellipse path is
        used for every band, so phi has only one axis.
    n_bands : int
        Number of bands `B`.

    Returns
    -------
    ndarray
        Shape (B·N, B + 4). The constant-1 column from the single-band
        design matrix is replaced by `B` per-band indicator columns
        ``[I_0, I_1, …, I_{B-1}]``; the shared geometric block
        ``[sin φ, cos φ, sin 2φ, cos 2φ]`` sits in the trailing four
        columns ``[A1, B1, A2, B2]``.
    """
    n_samples = phi.shape[0]
    n_rows = n_bands * n_samples
    n_cols = n_bands + 4
    A = np.zeros((n_rows, n_cols), dtype=np.float64)

    for b in range(n_bands):
        for i in range(n_samples):
            row = b * n_samples + i
            A[row, b] = 1.0
            p = phi[i]
            A[row, n_bands + 0] = np.sin(p)
            A[row, n_bands + 1] = np.cos(p)
            A[row, n_bands + 2] = np.sin(2.0 * p)
            A[row, n_bands + 3] = np.cos(2.0 * p)

    return A


def _build_joint_design_matrix_numpy(phi, n_bands):
    """
    Build the (B*N × (B + 4)) joint design matrix (pure numpy).

    Vectorized: builds the per-band indicator block via ``np.eye``-style
    repeats and the geometric block via broadcasting.
    """
    n_samples = phi.shape[0]
    n_cols = n_bands + 4
    A = np.zeros((n_bands * n_samples, n_cols), dtype=np.float64)

    # Indicator block: a band-diagonal pattern of 1.0s. Row b*N + i
    # has a 1 at column b. Build by tiling np.eye(n_bands) up to n_samples.
    band_idx = np.repeat(np.arange(n_bands), n_samples)  # shape (B*N,)
    row_idx = np.arange(n_bands * n_samples)
    A[row_idx, band_idx] = 1.0

    # Geometric block: the same 4-column tile per band, stacked B times.
    sin1 = np.sin(phi)
    cos1 = np.cos(phi)
    sin2 = np.sin(2.0 * phi)
    cos2 = np.cos(2.0 * phi)
    geom = np.column_stack([sin1, cos1, sin2, cos2])  # (N, 4)
    A[:, n_bands:] = np.tile(geom, (n_bands, 1))

    return A


_build_joint_design_matrix_impl = (
    _build_joint_design_matrix_numba if NUMBA_AVAILABLE else _build_joint_design_matrix_numpy
)


def build_joint_design_matrix(phi: NDArray[np.floating], n_bands: int) -> NDArray[np.floating]:
    """
    Build the joint design matrix for multi-band harmonic fitting.

    Parameters
    ----------
    phi : ndarray
        Shape (N,). Angles in radians, shared across all bands.
    n_bands : int
        Number of bands `B`. Must be >= 1.

    Returns
    -------
    ndarray
        Shape (B * N, B + 4). Column order:
        ``[I_0, I_1, ..., I_{B-1}, A1, B1, A2, B2]`` where the leading
        `B` columns are per-band indicators (one row of 1.0 per band) and
        the trailing 4 columns are the shared geometric harmonic terms.

        The B=1 case reduces to a 5-column matrix
        ``[1, sin φ, cos φ, sin 2φ, cos 2φ]`` numerically identical to
        the single-band design matrix.

    Raises
    ------
    ValueError
        If ``phi`` is empty or ``n_bands < 1``.
    """
    if phi.size == 0:
        raise ValueError("phi array cannot be empty")
    if n_bands < 1:
        raise ValueError(f"n_bands must be >= 1, got {n_bands}")
    return _build_joint_design_matrix_impl(phi, n_bands)


@njit(cache=True)
def _bilinear_sample_stack_numba(
    stack: NDArray[np.float64],
    y_coords: NDArray[np.float64],
    x_coords: NDArray[np.float64],
    out: NDArray[np.float64],
) -> None:
    """Bilinear-interpolate ``stack[b, y, x]`` for every band b at every (y,x).

    Mirrors ``scipy.ndimage.map_coordinates(stack[b], coords, order=1,
    mode='constant', cval=np.nan)`` per band, in a single Python call
    that loops over (band, sample) in the JITted kernel. For B=5 with
    ~600 samples per ring, this trims the per-call scipy overhead
    (Python function entry, output allocation, dtype checking) — those
    fixed costs dominate over the interpolation work itself.
    Out-of-bounds samples are written as ``NaN`` so the downstream
    validity rule's ``~np.isnan`` filter still drops them.

    Parameters
    ----------
    stack : (B, H, W) float64
        Per-band 2-D images stacked along the leading axis.
    y_coords, x_coords : (N,) float64
        Shared sample coordinates (the ellipse path).
    out : (B, N) float64
        Pre-allocated output. Filled in place.
    """
    n_bands, h, w = stack.shape
    n_samples = y_coords.shape[0]
    h_max = h - 1
    w_max = w - 1
    for n in range(n_samples):
        y = y_coords[n]
        x = x_coords[n]
        if y < 0.0 or y > h_max or x < 0.0 or x > w_max:
            for b in range(n_bands):
                out[b, n] = np.nan
            continue
        y0 = int(np.floor(y))
        x0 = int(np.floor(x))
        y1 = y0 + 1 if y0 < h_max else y0
        x1 = x0 + 1 if x0 < w_max else x0
        wy = y - y0
        wx = x - x0
        c00 = (1.0 - wy) * (1.0 - wx)
        c01 = (1.0 - wy) * wx
        c10 = wy * (1.0 - wx)
        c11 = wy * wx
        for b in range(n_bands):
            out[b, n] = (
                c00 * stack[b, y0, x0] + c01 * stack[b, y0, x1] + c10 * stack[b, y1, x0] + c11 * stack[b, y1, x1]
            )


def _bilinear_sample_stack_numpy(
    stack: NDArray[np.float64],
    y_coords: NDArray[np.float64],
    x_coords: NDArray[np.float64],
    out: NDArray[np.float64],
) -> None:
    """Pure-NumPy fallback for the per-band sampler kernel.

    Uses the existing ``scipy.ndimage.map_coordinates`` per band, since
    the optimization is the JIT loop fusion (multiple per-call entries
    collapsed into one). Without numba the per-call overhead returns,
    so we fall back to the per-band scipy loop the caller would have
    used anyway.
    """
    from scipy.ndimage import map_coordinates  # local import — fallback only

    n_bands = stack.shape[0]
    coords = np.vstack([y_coords, x_coords]).astype(np.float64, copy=False)
    for b in range(n_bands):
        out[b] = map_coordinates(
            stack[b],
            coords,
            order=1,
            mode="constant",
            cval=np.nan,
        )


bilinear_sample_stack = _bilinear_sample_stack_numba if NUMBA_AVAILABLE else _bilinear_sample_stack_numpy


@njit(cache=True)
def _mirror_index(index: int, last: int) -> int:
    """Fold a spline-footprint index back into ``[0, last]`` the way scipy does.

    ``map_coordinates(mode="constant")`` returns ``cval`` only for sample points
    outside the image; for a point inside it, footprint taps that fall past the
    edge are mirrored about the edge pixel (``-1 -> 1``, ``last + 1 -> last - 1``).
    Reproducing that rule is what lets this kernel match the single-band scipy
    read to rounding; clamping or repeating the edge pixel differs by up to the
    pixel-to-pixel contrast one pixel in from the border.
    """
    if index < 0:
        index = -index
    elif index > last:
        index = 2 * last - index
    if index < 0:
        index = 0
    elif index > last:
        index = last
    return index


@njit(cache=True)
def _cubic_weights(t: float):
    """The four cubic B-spline weights for a fractional offset ``t`` in [0, 1)."""
    u = 1.0 - t
    return (
        u * u * u / 6.0,
        (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0,
        (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0,
        t * t * t / 6.0,
    )


@njit(cache=True)
def _cubic_sample_stack_numba(
    coeff_stack: NDArray[np.float64],
    raw_stack: NDArray[np.float64],
    y_coords: NDArray[np.float64],
    x_coords: NDArray[np.float64],
    out: NDArray[np.float64],
) -> None:
    """Cubic B-spline read of every band at every (y, x), matching scipy.

    ``coeff_stack`` holds the per-band spline coefficients from
    :func:`isoster.multiband.sampling_mb.prepare_sampling_stack`; the read
    reproduces ``map_coordinates(coeffs, order=3, mode="constant", cval=nan,
    prefilter=False)`` band by band, including scipy's mirrored footprint at
    the image edge, to rounding (about 1e-14 relative). ``raw_stack`` is the
    unfiltered image stack: a sample whose bilinear footprint touches a
    non-finite pixel is returned as NaN, exactly as the bilinear kernel
    returns it, because the coefficients were built with those pixels zeroed
    and would otherwise read a hole as flux.
    """
    n_bands, h, w = coeff_stack.shape
    n_samples = y_coords.shape[0]
    h_max = h - 1
    w_max = w - 1
    for n in range(n_samples):
        y = y_coords[n]
        x = x_coords[n]
        if y < 0.0 or y > h_max or x < 0.0 or x > w_max:
            for b in range(n_bands):
                out[b, n] = np.nan
            continue
        y0 = int(np.floor(y))
        x0 = int(np.floor(x))
        y1 = y0 + 1 if y0 < h_max else y0
        x1 = x0 + 1 if x0 < w_max else x0
        wy = _cubic_weights(y - y0)
        wx = _cubic_weights(x - x0)
        rows = (
            _mirror_index(y0 - 1, h_max),
            _mirror_index(y0, h_max),
            _mirror_index(y0 + 1, h_max),
            _mirror_index(y0 + 2, h_max),
        )
        cols = (
            _mirror_index(x0 - 1, w_max),
            _mirror_index(x0, w_max),
            _mirror_index(x0 + 1, w_max),
            _mirror_index(x0 + 2, w_max),
        )
        for b in range(n_bands):
            if (
                np.isnan(raw_stack[b, y0, x0])
                or np.isnan(raw_stack[b, y0, x1])
                or np.isnan(raw_stack[b, y1, x0])
                or np.isnan(raw_stack[b, y1, x1])
            ):
                out[b, n] = np.nan
                continue
            acc = 0.0
            for j in range(4):
                row = rows[j]
                row_acc = 0.0
                for i in range(4):
                    row_acc += wx[i] * coeff_stack[b, row, cols[i]]
                acc += wy[j] * row_acc
            out[b, n] = acc


def _cubic_sample_stack_numpy(
    coeff_stack: NDArray[np.float64],
    raw_stack: NDArray[np.float64],
    y_coords: NDArray[np.float64],
    x_coords: NDArray[np.float64],
    out: NDArray[np.float64],
) -> None:
    """Pure-scipy fallback for the cubic stack read (one call per band).

    The non-finite rule is applied through a bilinear read of the raw stack,
    which is NaN wherever the bilinear kernel would have been.
    """
    from scipy.ndimage import map_coordinates  # local import — fallback only

    coords = np.vstack([y_coords, x_coords]).astype(np.float64, copy=False)
    for b in range(coeff_stack.shape[0]):
        values = map_coordinates(coeff_stack[b], coords, order=3, mode="constant", cval=np.nan, prefilter=False)
        touched = map_coordinates(raw_stack[b], coords, order=1, mode="constant", cval=np.nan)
        values[~np.isfinite(touched)] = np.nan
        out[b] = values


cubic_sample_stack = _cubic_sample_stack_numba if NUMBA_AVAILABLE else _cubic_sample_stack_numpy


@njit(cache=True)
def _fill_ring_samples(
    sampling_stack,
    raw_stack,
    order,
    masks,
    n_masks,
    var_stack,
    use_variance,
    y_coords,
    x_coords,
    intens,
    variances,
    index,
):
    """The read of :func:`_read_ring_stack_numba` into the caller's arrays; returns the number kept.

    ``intens`` and ``variances`` are filled up to that number, and ``index`` holds the
    position of each kept sample on the ring. A cubic read of a ring that stays two pixels
    clear of the image edge takes a shorter path: no pixel of its footprints has to be
    mirrored. Its arithmetic is that of the general path, term for term.
    """
    n_bands, height, width = raw_stack.shape
    h_max = height - 1
    w_max = width - 1
    if order == 3 and height > 4 and width > 4:
        inside = True
        for n in range(y_coords.shape[0]):
            # Written so that a NaN position counts as outside.
            if not (y_coords[n] >= 1.0 and y_coords[n] < h_max - 1 and x_coords[n] >= 1.0 and x_coords[n] < w_max - 1):
                inside = False
        if inside:
            return _fill_inner_ring_samples(
                sampling_stack, raw_stack, masks, n_masks, var_stack, use_variance, y_coords, x_coords,
                intens, variances, index,
            )  # fmt: skip
    count = 0
    for n in range(y_coords.shape[0]):
        y = y_coords[n]
        x = x_coords[n]
        # Written so that a NaN position is rejected too.
        if not (y >= 0.0 and y <= h_max and x >= 0.0 and x <= w_max):
            continue
        masked = False
        for m in range(n_masks):
            if not (masks[m][int(y + 0.5), int(x + 0.5)] < 0.5):
                masked = True
                break
        if masked:
            continue
        y0 = int(np.floor(y))
        x0 = int(np.floor(x))
        y1 = y0 + 1 if y0 < h_max else y0
        x1 = x0 + 1 if x0 < w_max else x0
        wy = y - y0
        wx = x - x0
        c00 = (1.0 - wy) * (1.0 - wx)
        c01 = (1.0 - wy) * wx
        c10 = wy * (1.0 - wx)
        c11 = wy * wx
        if order == 3:
            weights_y = _cubic_weights(wy)
            weights_x = _cubic_weights(wx)
            rows = (
                _mirror_index(y0 - 1, h_max),
                _mirror_index(y0, h_max),
                _mirror_index(y0 + 1, h_max),
                _mirror_index(y0 + 2, h_max),
            )
            cols = (
                _mirror_index(x0 - 1, w_max),
                _mirror_index(x0, w_max),
                _mirror_index(x0 + 1, w_max),
                _mirror_index(x0 + 2, w_max),
            )
        usable = True
        for b in range(n_bands):
            if order == 3:
                if (
                    np.isnan(raw_stack[b, y0, x0])
                    or np.isnan(raw_stack[b, y0, x1])
                    or np.isnan(raw_stack[b, y1, x0])
                    or np.isnan(raw_stack[b, y1, x1])
                ):
                    usable = False
                    break
                value = 0.0
                for j in range(4):
                    row_sum = 0.0
                    for i in range(4):
                        row_sum += weights_x[i] * sampling_stack[b, rows[j], cols[i]]
                    value += weights_y[j] * row_sum
            else:
                value = (
                    c00 * raw_stack[b, y0, x0]
                    + c01 * raw_stack[b, y0, x1]
                    + c10 * raw_stack[b, y1, x0]
                    + c11 * raw_stack[b, y1, x1]
                )
            if np.isnan(value):
                usable = False
                break
            intens[b, count] = value
            if use_variance:
                variance = (
                    c00 * var_stack[b, y0, x0]
                    + c01 * var_stack[b, y0, x1]
                    + c10 * var_stack[b, y1, x0]
                    + c11 * var_stack[b, y1, x1]
                )
                if not (np.isfinite(variance) and variance > 0.0):
                    usable = False
                    break
                variances[b, count] = variance
        if not usable:
            continue
        index[count] = n
        count += 1
    return count


@njit(cache=True)
def _fill_inner_ring_samples(
    sampling_stack, raw_stack, masks, n_masks, var_stack, use_variance, y_coords, x_coords, intens, variances, index
):
    """:func:`_fill_ring_samples` for a cubic read whose footprints all lie inside the image.

    The indices are unsigned because numba then skips its test for negative ones.
    """
    n_bands = raw_stack.shape[0]
    count = 0
    for n in range(y_coords.shape[0]):
        y = y_coords[n]
        x = x_coords[n]
        masked = False
        for m in range(n_masks):
            if not (masks[m][np.uint64(int(y + 0.5)), np.uint64(int(x + 0.5))] < 0.5):
                masked = True
                break
        if masked:
            continue
        row = int(y)
        col = int(x)
        wy = y - row
        wx = x - col
        r0, r1, r2, r3 = np.uint64(row - 1), np.uint64(row), np.uint64(row + 1), np.uint64(row + 2)
        c0, c1, c2, c3 = np.uint64(col - 1), np.uint64(col), np.uint64(col + 1), np.uint64(col + 2)
        wy0, wy1, wy2, wy3 = _cubic_weights(wy)
        wx0, wx1, wx2, wx3 = _cubic_weights(wx)
        usable = True
        for band in range(n_bands):
            b = np.uint64(band)
            if (
                np.isnan(raw_stack[b, r1, c1])
                or np.isnan(raw_stack[b, r1, c2])
                or np.isnan(raw_stack[b, r2, c1])
                or np.isnan(raw_stack[b, r2, c2])
            ):
                usable = False
                break
            s = sampling_stack
            sum0 = wx0 * s[b, r0, c0] + wx1 * s[b, r0, c1] + wx2 * s[b, r0, c2] + wx3 * s[b, r0, c3]
            sum1 = wx0 * s[b, r1, c0] + wx1 * s[b, r1, c1] + wx2 * s[b, r1, c2] + wx3 * s[b, r1, c3]
            sum2 = wx0 * s[b, r2, c0] + wx1 * s[b, r2, c1] + wx2 * s[b, r2, c2] + wx3 * s[b, r2, c3]
            sum3 = wx0 * s[b, r3, c0] + wx1 * s[b, r3, c1] + wx2 * s[b, r3, c2] + wx3 * s[b, r3, c3]
            value = wy0 * sum0 + wy1 * sum1 + wy2 * sum2 + wy3 * sum3
            if np.isnan(value):
                usable = False
                break
            intens[b, count] = value
            if use_variance:
                variance = (
                    (1.0 - wy) * (1.0 - wx) * var_stack[b, r1, c1]
                    + (1.0 - wy) * wx * var_stack[b, r1, c2]
                    + wy * (1.0 - wx) * var_stack[b, r2, c1]
                    + wy * wx * var_stack[b, r2, c2]
                )
                if not (np.isfinite(variance) and variance > 0.0):
                    usable = False
                    break
                variances[b, count] = variance
        if not usable:
            continue
        index[count] = n
        count += 1
    return count


@njit(cache=True)
def _read_ring_stack_numba(
    sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance, y_coords, x_coords, angle_full, phi_full
):
    """Read a ring in every band and keep the samples that are usable in all of them.

    One call does what the shared-validity branch of
    ``sampling_mb._sample_along_ellipse`` does with separate calls: the image
    read (``bilinear_sample_stack`` or ``cubic_sample_stack``), the bilinear
    variance read, the nearest-pixel mask lookup, and the rule that drops a
    sample from every band when it is off the image, masked, NaN in any band,
    or without a finite positive variance in any band. The arithmetic of each
    read is that of the separate kernels, term for term, so the returned
    arrays are bit-for-bit those of the separate calls. On a ring of a few
    hundred samples the separate NumPy and SciPy calls cost three times more
    than the reads themselves, which is what this saves.

    Args:
        sampling_stack: (B, H, W) cubic spline coefficients; read when ``order`` is 3.
        raw_stack: (B, H, W) pixels; read bilinearly when ``order`` is 1, and
            under ``order`` 3 a sample whose bilinear footprint touches a NaN
            pixel is dropped, as ``cubic_sample_stack`` does.
        masks, n_masks: tuple of (H, W) float masks (bad where the value is
            not below 0.5) and how many of them to apply; a sample is dropped
            from every band when any of them flags it, so one mask shared by
            all bands is a tuple of one and per-band masks are the distinct
            arrays. With ``n_masks`` 0 the tuple holds a placeholder. The
            nearest pixel is ``int(coordinate + 0.5)``, the rule of
            ``scipy.ndimage.map_coordinates(order=0)`` inside the image.
        var_stack, use_variance: (B, H, W) variances, unusable entries NaN,
            and whether to read them.
        y_coords, x_coords: (N,) sample positions on the ellipse.
        angle_full, phi_full: (N,) the two angle arrays to filter alongside.

    Returns:
        (angles, phi, intens, variances): the kept samples; ``intens`` and
        ``variances`` are (B, n_kept), ``variances`` is (B, 0) without a
        variance map.
    """
    n_bands = raw_stack.shape[0]
    n_samples = y_coords.shape[0]
    intens = np.empty((n_bands, n_samples))
    variances = np.empty((n_bands, n_samples if use_variance else 0))
    index = np.empty(n_samples, dtype=np.int64)
    count = _fill_ring_samples(
        sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance, y_coords, x_coords,
        intens, variances, index,
    )  # fmt: skip
    kept = index[:count]
    return angle_full[kept], phi_full[kept], intens[:, :count].copy(), variances[:, :count].copy()


#: None when numba is not available: the sampler then uses the separate calls.
read_ring_stack = _read_ring_stack_numba if NUMBA_AVAILABLE else None


@njit(cache=True)
def _read_ring_stack_loose_numba(
    sampling_stack, raw_stack, order, band_masks, band_has_mask, var_stack, use_variance, y_coords, x_coords
):
    """Read a ring in every band and flag, band by band, the samples that band can use.

    The loose-validity counterpart of :func:`_read_ring_stack_numba`: nothing
    is dropped, each band gets its own flags. A sample is usable in band ``b``
    when it is on the image, band ``b``'s mask does not flag its nearest
    pixel, its value is not NaN (under a cubic read: no NaN pixel under its
    bilinear footprint) and, with a variance map, its variance is finite and
    positive. Same arithmetic as the separate kernels, so the usable values
    are theirs bit for bit; the entries of unusable samples are not defined.

    Args:
        band_masks, band_has_mask: tuple of ``B`` (H, W) float masks and (B,)
            flags; a band without a mask carries a placeholder and False.
        Other arguments as in :func:`_read_ring_stack_numba`.

    Returns:
        (intens, variances, usable): (B, N), (B, N) or (B, 0) without a
        variance map, and (B, N) booleans.
    """
    n_bands, height, width = raw_stack.shape
    n_samples = y_coords.shape[0]
    h_max = height - 1
    w_max = width - 1
    intens = np.empty((n_bands, n_samples))
    variances = np.empty((n_bands, n_samples if use_variance else 0))
    usable = np.zeros((n_bands, n_samples), dtype=np.bool_)
    for n in range(n_samples):
        y = y_coords[n]
        x = x_coords[n]
        if not (y >= 0.0 and y <= h_max and x >= 0.0 and x <= w_max):
            continue
        y0 = int(np.floor(y))
        x0 = int(np.floor(x))
        y1 = y0 + 1 if y0 < h_max else y0
        x1 = x0 + 1 if x0 < w_max else x0
        nearest_y = int(y + 0.5)
        nearest_x = int(x + 0.5)
        wy = y - y0
        wx = x - x0
        c00 = (1.0 - wy) * (1.0 - wx)
        c01 = (1.0 - wy) * wx
        c10 = wy * (1.0 - wx)
        c11 = wy * wx
        if order == 3:
            weights_y = _cubic_weights(wy)
            weights_x = _cubic_weights(wx)
            rows = (
                _mirror_index(y0 - 1, h_max),
                _mirror_index(y0, h_max),
                _mirror_index(y0 + 1, h_max),
                _mirror_index(y0 + 2, h_max),
            )
            cols = (
                _mirror_index(x0 - 1, w_max),
                _mirror_index(x0, w_max),
                _mirror_index(x0 + 1, w_max),
                _mirror_index(x0 + 2, w_max),
            )
        for b in range(n_bands):
            if band_has_mask[b] and not (band_masks[b][nearest_y, nearest_x] < 0.5):
                continue
            if order == 3:
                if (
                    np.isnan(raw_stack[b, y0, x0])
                    or np.isnan(raw_stack[b, y0, x1])
                    or np.isnan(raw_stack[b, y1, x0])
                    or np.isnan(raw_stack[b, y1, x1])
                ):
                    continue
                value = 0.0
                for j in range(4):
                    row_sum = 0.0
                    for i in range(4):
                        row_sum += weights_x[i] * sampling_stack[b, rows[j], cols[i]]
                    value += weights_y[j] * row_sum
            else:
                value = (
                    c00 * raw_stack[b, y0, x0]
                    + c01 * raw_stack[b, y0, x1]
                    + c10 * raw_stack[b, y1, x0]
                    + c11 * raw_stack[b, y1, x1]
                )
            if np.isnan(value):
                continue
            if use_variance:
                variance = (
                    c00 * var_stack[b, y0, x0]
                    + c01 * var_stack[b, y0, x1]
                    + c10 * var_stack[b, y1, x0]
                    + c11 * var_stack[b, y1, x1]
                )
                if not (np.isfinite(variance) and variance > 0.0):
                    continue
                variances[b, n] = variance
            intens[b, n] = value
            usable[b, n] = True
    return intens, variances, usable


#: None when numba is not available: the sampler then uses the separate calls.
read_ring_stack_loose = _read_ring_stack_loose_numba if NUMBA_AVAILABLE else None


@njit(cache=True)
def _block_sum(values, start, n):
    """Sum of at most 128 numbers the way NumPy adds them; see :func:`_pairwise_sum`."""
    if n < 8:
        total = 0.0
        for i in range(n):
            total += values[start + i]
        return total
    r0 = values[start]
    r1 = values[start + 1]
    r2 = values[start + 2]
    r3 = values[start + 3]
    r4 = values[start + 4]
    r5 = values[start + 5]
    r6 = values[start + 6]
    r7 = values[start + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        r0 += values[start + i]
        r1 += values[start + i + 1]
        r2 += values[start + i + 2]
        r3 += values[start + i + 3]
        r4 += values[start + i + 4]
        r5 += values[start + i + 5]
        r6 += values[start + i + 6]
        r7 += values[start + i + 7]
        i += 8
    total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        total += values[start + i]
        i += 1
    return total


@njit(cache=True)
def _pairwise_sum(values, start, n):
    """Sum of ``values[start:start + n]`` in the order NumPy adds a contiguous float64 array.

    ``numpy.add.reduce`` (hence ``sum``, ``mean``, ``var``, ``std``) adds
    fewer than 8 numbers in turn, up to 128 numbers with eight running sums
    that are combined in pairs at the end, and a longer run as the sum of its
    two halves (the first half rounded down to a multiple of 8), each summed
    by the same rule. Adding in the same order gives the same last bit, which
    is what lets the compiled clipping and ring means reproduce the NumPy code
    exactly instead of to rounding. (One difference without numerical effect:
    eight or more zeros that are all ``-0.0`` sum to ``-0.0`` here and to
    ``0.0`` in NumPy.) The halving is done with an explicit stack:
    a compiled function that calls itself crashed when loaded from numba's
    cache.
    """
    if n <= 128:
        return _block_sum(values, start, n)
    # Depth is log2(n / 128) + 1; 64 levels cover any array.
    pending_start = np.empty(64, dtype=np.int64)
    pending_n = np.empty(64, dtype=np.int64)
    halves_done = np.empty(64, dtype=np.bool_)
    sums = np.empty(64)
    pending_start[0] = start
    pending_n[0] = n
    halves_done[0] = False
    top = 0
    n_sums = 0
    while top >= 0:
        segment_start = pending_start[top]
        segment_n = pending_n[top]
        if segment_n <= 128:
            sums[n_sums] = _block_sum(values, segment_start, segment_n)
            n_sums += 1
            top -= 1
        elif not halves_done[top]:
            halves_done[top] = True
            half = segment_n // 2
            half -= half % 8
            # The second half goes on first so that the first half is summed first.
            pending_start[top + 1] = segment_start + half
            pending_n[top + 1] = segment_n - half
            halves_done[top + 1] = False
            pending_start[top + 2] = segment_start
            pending_n[top + 2] = half
            halves_done[top + 2] = False
            top += 2
        else:
            sums[n_sums - 2] = sums[n_sums - 2] + sums[n_sums - 1]
            n_sums -= 1
            top -= 1
    return sums[0]


@njit(cache=True)
def _mean_and_variance(values, n, scratch):
    """Mean and population variance of ``values[:n]``, bit for bit those of ``_shared._var``."""
    mean = _pairwise_sum(values, 0, n) / n
    for i in range(n):
        deviation = values[i] - mean
        scratch[i] = deviation * deviation
    return mean, _pairwise_sum(scratch, 0, n) / n


@njit(cache=True)
def _clip_ring(angles, intens, variances, use_variance, count, clip_low, clip_high, nclip):
    """Sigma-clip a ring in place and return the number of samples left.

    The rule of ``fitting_mb._per_band_sigma_clip``: each band is clipped on
    its own samples (``isoster.fitting.sigma_clip``: up to ``nclip`` passes,
    limits ``mean - clip_low * std`` and ``mean + clip_high * std``, no pass on
    fewer than 3 samples, stop when a pass drops nothing) and a sample is kept
    if every band keeps it. Means and scatters are summed as NumPy sums them,
    so the limits, and with them the kept samples, are those of that code.
    """
    n_bands = intens.shape[0]
    if nclip <= 0 or count == 0:
        return count
    keep = np.ones(count, dtype=np.bool_)
    values = np.empty(count)
    scratch = np.empty(count)
    index = np.empty(count, dtype=np.int64)
    survives = np.empty(count, dtype=np.bool_)
    for b in range(n_bands):
        n = count
        for i in range(count):
            values[i] = intens[b, i]
            index[i] = i
        for _ in range(nclip):
            if n < 3:
                break
            mean, variance = _mean_and_variance(values, n, scratch)
            scatter = np.sqrt(variance)
            lower = mean - clip_low * scatter
            upper = mean + clip_high * scatter
            kept = 0
            for i in range(n):
                if values[i] >= lower and values[i] <= upper:
                    values[kept] = values[i]
                    index[kept] = index[i]
                    kept += 1
            if kept == n:
                break
            n = kept
        survives[:] = False
        for i in range(n):
            survives[index[i]] = True
        for i in range(count):
            keep[i] = keep[i] and survives[i]
    kept = 0
    for i in range(count):
        if keep[i]:
            angles[kept] = angles[i]
            for b in range(n_bands):
                intens[b, kept] = intens[b, i]
                if use_variance:
                    variances[b, kept] = variances[b, i]
            kept += 1
    return kept


@njit(cache=True)
def _harmonic_table_numba(n_samples):
    """``(angles, terms)`` of a full ring: ``terms`` holds sin, cos, sin 2x and cos 2x as rows."""
    angles = np.empty(n_samples)
    terms = np.empty((4, n_samples))
    for i in range(n_samples):
        angle = 2.0 * np.pi * i / n_samples
        angles[i] = angle
        terms[0, i] = np.sin(angle)
        terms[1, i] = np.cos(angle)
        terms[2, i] = np.sin(2.0 * angle)
        terms[3, i] = np.cos(2.0 * angle)
    return angles, terms


@lru_cache(maxsize=256)
def harmonic_table(sma):
    """The table of :func:`_harmonic_table_numba` for a ring at ``sma``, kept and read-only.

    The sample angles depend only on the number of samples, so every iteration of a ring,
    and every ring of the same length, uses the same table.
    """
    return _table_of_samples(max(64, int(2.0 * np.pi * sma)))


@lru_cache(maxsize=256)
def _table_of_samples(n_samples):
    table = _harmonic_table_numba(n_samples)
    for array in table:
        array.setflags(write=False)
    return table


@njit(cache=True)
def _ring_positions(sma, eps, pa, x0, y0, use_eccentric_anomaly, terms):
    """``(x, y)`` of a ring's samples: those of ``_compute_ellipse_coords_numba``, bit for bit."""
    n_samples = terms.shape[1]
    if use_eccentric_anomaly:
        x_coords, y_coords, _, _ = _compute_ellipse_coords_numba(n_samples, sma, eps, pa, x0, y0, True)
        return x_coords, y_coords
    x_coords = np.empty(n_samples)
    y_coords = np.empty(n_samples)
    one_minus_eps = 1.0 - eps
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)
    for i in range(n_samples):
        sine = terms[0, i]
        cosine = terms[1, i]
        radius = sma * one_minus_eps / np.sqrt((one_minus_eps * cosine) ** 2 + sine**2)
        x_rotated = radius * cosine
        y_rotated = radius * sine
        x_coords[i] = x0 + x_rotated * cos_pa - y_rotated * sin_pa
        y_coords[i] = y0 + x_rotated * sin_pa + y_rotated * cos_pa
    return x_coords, y_coords


@njit(cache=True)
def _clipped_ring_samples(
    sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance, x0, y0, sma, eps, pa,
    use_eccentric_anomaly, clip_low, clip_high, nclip, terms,
):  # fmt: skip
    """``(index, intens, variances, n_valid)`` of a ring, read in every band and clipped.

    The samples of :func:`_read_ring_stack_numba` and :func:`_clip_ring`; ``index`` gives
    their positions on the ring and ``n_valid`` their number before clipping.
    """
    n_bands = raw_stack.shape[0]
    n_samples = terms.shape[1]
    x_coords, y_coords = _ring_positions(sma, eps, pa, x0, y0, use_eccentric_anomaly, terms)
    intens = np.empty((n_bands, n_samples))
    variances = np.empty((n_bands, n_samples if use_variance else 0))
    index = np.empty(n_samples, dtype=np.int64)
    n_valid = _fill_ring_samples(
        sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance, y_coords, x_coords,
        intens, variances, index,
    )  # fmt: skip
    count = _clip_ring(index, intens, variances, use_variance, n_valid, clip_low, clip_high, nclip)
    return index[:count].copy(), intens[:, :count].copy(), variances[:, :count].copy(), n_valid


@njit(cache=True)
def _solve_joint_ring(terms, intens, variances, use_variance, band_weights, shared_scale):
    """Weighted joint fit of a ring's samples: ``(coeffs, covariance, rms, weighted_rms, band_rms)``.

    The model and the outputs are those of :func:`_joint_ring_iteration_numba`; ``terms``
    holds the four harmonic terms at the samples. The sums over the shared terms are taken
    once for all bands: with ``w`` the weight of a sample and ``s_b`` the band's factor, the
    normal matrix needs ``sum_b w s_b**2`` and ``sum_b w s_b I_b`` at each angle only.
    """
    n_bands, count = intens.shape
    n_terms = n_bands + 4
    normal_matrix = np.zeros((n_terms, n_terms))
    right_side = np.zeros(n_terms)
    pooled_weight = np.zeros(count)
    pooled_flux = np.zeros(count)
    for b in range(n_bands):
        band_weight = band_weights[b]
        scale = shared_scale[b]
        total = flux = sum0 = sum1 = sum2 = sum3 = 0.0
        for i in range(count):
            weight = band_weight / variances[b, i] if use_variance else band_weight
            weighted_value = weight * intens[b, i]
            total += weight
            flux += weighted_value
            sum0 += weight * terms[0, i]
            sum1 += weight * terms[1, i]
            sum2 += weight * terms[2, i]
            sum3 += weight * terms[3, i]
            pooled_weight[i] += scale * scale * weight
            pooled_flux[i] += scale * weighted_value
        normal_matrix[b, b] = total
        right_side[b] = flux
        normal_matrix[b, n_bands] = scale * sum0
        normal_matrix[b, n_bands + 1] = scale * sum1
        normal_matrix[b, n_bands + 2] = scale * sum2
        normal_matrix[b, n_bands + 3] = scale * sum3
    for k in range(4):
        total = sum0 = sum1 = sum2 = sum3 = 0.0
        for i in range(count):
            term = terms[k, i]
            weighted_term = term * pooled_weight[i]
            total += term * pooled_flux[i]
            sum0 += weighted_term * terms[0, i]
            sum1 += weighted_term * terms[1, i]
            sum2 += weighted_term * terms[2, i]
            sum3 += weighted_term * terms[3, i]
        right_side[n_bands + k] = total
        row = normal_matrix[n_bands + k]
        row[n_bands], row[n_bands + 1], row[n_bands + 2], row[n_bands + 3] = sum0, sum1, sum2, sum3
    for a in range(n_terms):
        for c in range(a):
            normal_matrix[a, c] = normal_matrix[c, a]
    covariance, usable = _invert_normal_matrix(normal_matrix)
    if usable:
        coeffs = np.zeros(n_terms)
        for a in range(n_terms):
            for c in range(n_terms):
                coeffs[a] += covariance[a, c] * right_side[c]
    else:  # a nearly degenerate ring; a singular one raises here
        coeffs = np.linalg.solve(normal_matrix, right_side)
        covariance = np.linalg.inv(normal_matrix)

    band_rms = np.empty(n_bands)
    all_sum = all_squares = weight_sum = weighted_squares = 0.0
    a1, b1, a2, b2 = coeffs[n_bands], coeffs[n_bands + 1], coeffs[n_bands + 2], coeffs[n_bands + 3]
    for b in range(n_bands):
        band_sum = band_squares = 0.0
        for i in range(count):
            shared = a1 * terms[0, i] + b1 * terms[1, i] + a2 * terms[2, i] + b2 * terms[3, i]
            residual = intens[b, i] - (coeffs[b] + shared_scale[b] * shared)
            band_sum += residual
            band_squares += residual * residual
            if use_variance:
                weight = band_weights[b] / variances[b, i]
                weight_sum += weight
                weighted_squares += weight * residual * residual
        # The fitted intercepts keep the mean residual small against the scatter, so
        # nothing cancels here.
        band_rms[b] = np.sqrt(max(band_squares / count - (band_sum / count) ** 2, 0.0))
        all_sum += band_sum
        all_squares += band_squares
    n_values = count * n_bands
    rms = np.sqrt(max(all_squares / n_values - (all_sum / n_values) ** 2, 0.0))
    weighted_rms = np.nan
    if use_variance and np.isfinite(weight_sum) and weight_sum > 0.0:
        weighted_rms = np.sqrt(weighted_squares / weight_sum)
    return coeffs, covariance, rms, weighted_rms, band_rms


@njit(cache=True)
def _terms_at(terms, index):
    """The harmonic terms at the kept samples of a ring."""
    kept = np.empty((4, index.shape[0]))
    for k in range(4):
        for i in range(index.shape[0]):
            kept[k, i] = terms[k, index[i]]
    return kept


@njit(cache=True)
def _joint_ring_iteration_numba(
    sampling_stack,
    raw_stack,
    order,
    masks,
    n_masks,
    var_stack,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    use_eccentric_anomaly,
    clip_low,
    clip_high,
    nclip,
    band_weights,
    shared_scale,
    table,
):
    """One iteration of the joint multi-band ring fit in a single compiled call.

    Does what ``extract_isophote_data_multi_prepared`` + ``_per_band_sigma_clip``
    + ``fit_first_and_second_harmonics_joint`` + ``evaluate_joint_model`` and the
    two residual scatters do under shared validity with one mask for all bands:
    read the ring in every band (:func:`_read_ring_stack_numba`, same samples),
    clip each band on its own and keep the samples that survive in all of them,
    solve::

        I_b(phi) = I0_b + s_b * (A1 sin + B1 cos + A2 sin 2phi + B2 cos 2phi)

    for the ``B`` intercepts and the four shared terms, and return the scatter
    about that fit. ``s_b`` (``shared_scale``) is 1 for the amplitude form and the
    band's radial gradient for the geometry-step form. On a ring of a few
    hundred samples the separate NumPy calls cost six times more than the
    arithmetic, which is what this saves.

    The fit solves the same normal equations as the separate function, with
    the sums taken in another order, so its results agree with it to rounding,
    not bit for bit: about 1e-12 of the reported errors without variance maps,
    1e-11 with them, and up to 1e-9 when the bands' flux scales differ by
    several orders of magnitude. The samples are the same, always: the read
    is that of the separate kernels and the clipping limits are summed as
    NumPy sums them (:func:`_clip_ring`).

    Args:
        sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance:
            as in :func:`_read_ring_stack_numba`.
        x0, y0, sma, eps, pa: the ellipse. ``eps`` must be in [0, 1).
        use_eccentric_anomaly: sample and fit in eccentric anomaly.
        clip_low, clip_high, nclip: sigma-clipping limits and passes.
        band_weights: (B,) weight of each band in the fit.
        shared_scale: (B,) factor ``s_b`` of the shared terms.
        table: :func:`harmonic_table` of ``sma``.

    Returns:
        (angles, intens, variances, n_valid, coeffs, covariance, rms, weighted_rms, band_rms)
        ``angles`` (n,), ``intens`` and ``variances`` (B, n) are the samples
        that survive clipping (``variances`` is (B, 0) without a variance
        map); ``n_valid`` counts the samples before clipping. ``coeffs`` is
        ``[I0_0 .. I0_{B-1}, A1, B1, A2, B2]`` in the units of the solve and
        ``covariance`` the inverse of the normal matrix (``(A^T W A)^-1``).
        ``rms`` is the scatter of all residuals about their mean and
        ``weighted_rms`` is ``sqrt(sum(w r^2) / sum(w))`` with the weights of
        the fit (NaN without a variance map). ``band_rms`` (B,) is the scatter
        of each band's residuals about their mean. With fewer than ``6 + B``
        samples left nothing is fitted: ``coeffs`` and ``covariance`` are
        zero and all scatters NaN. A singular matrix, or one with a
        non-finite entry (an infinite pixel, a NaN factor), raises
        ``numpy.linalg.LinAlgError``; the caller then redoes the iteration
        with the separate functions.
    """
    n_bands = raw_stack.shape[0]
    angle_full, terms = table
    index, intens, variances, n_valid = _clipped_ring_samples(
        sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance, x0, y0, sma, eps, pa,
        use_eccentric_anomaly, clip_low, clip_high, nclip, terms,
    )  # fmt: skip
    angles = angle_full[index]
    if index.shape[0] < 6 + n_bands:
        n_terms = n_bands + 4
        return (
            angles, intens, variances, n_valid,
            np.zeros(n_terms), np.zeros((n_terms, n_terms)), np.nan, np.nan, np.full(n_bands, np.nan),
        )  # fmt: skip
    coeffs, covariance, rms, weighted_rms, band_rms = _solve_joint_ring(
        _terms_at(terms, index), intens, variances, use_variance, band_weights, shared_scale
    )
    return angles, intens, variances, n_valid, coeffs, covariance, rms, weighted_rms, band_rms


def _joint_ring_iteration(*arguments):
    """:func:`_joint_ring_iteration_numba` with the angle table of the ring."""
    return _joint_ring_iteration_numba(*arguments, harmonic_table(arguments[9]))


#: None when numba is not available: the fit then uses the separate functions.
joint_ring_iteration = _joint_ring_iteration if NUMBA_AVAILABLE else None


@njit(cache=True)
def _sample_statistics(intens, variances, use_variance):
    """``(means, mean_variances, scatters)`` of each band's samples; see :func:`_ring_statistics_numba`."""
    n_bands, count = intens.shape
    means = np.full(n_bands, np.nan)
    mean_variances = np.full(n_bands, np.nan)
    scatters = np.full(n_bands, np.nan)
    if count > 0:
        values = np.empty(count)
        scratch = np.empty(count)
        for b in range(n_bands):
            for i in range(count):
                values[i] = intens[b, i]
            mean, variance = _mean_and_variance(values, count, scratch)
            means[b] = mean
            scatters[b] = np.sqrt(variance)
            if use_variance:
                for i in range(count):
                    values[i] = variances[b, i]
                mean_variances[b] = _pairwise_sum(values, 0, count) / (count * count)
    return means, mean_variances, scatters


@njit(cache=True)
def _ring_statistics_numba(
    sampling_stack,
    raw_stack,
    order,
    masks,
    n_masks,
    var_stack,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    use_eccentric_anomaly,
    clip_low,
    clip_high,
    nclip,
    table,
):
    """Mean of each band on a ring, and the variance of that mean, in one compiled call.

    What the two gradients need from a ring: ``compute_joint_gradient`` and
    ``compute_harmonic_gradient_mb`` both clip it as the fit does (the former
    read it unclipped, ``nclip`` 0, until 1.6.0). The samples are those of :func:`_read_ring_stack_numba`
    and :func:`_clip_ring`, and the sums are taken as NumPy takes them, so the
    values are bit for bit those of ``_shared._ring_statistic_and_variance``
    with the mean integrator: the plain mean and, with a variance map, the
    variance of that mean, ``sum(variance) / n**2``. Without a variance map
    that function returns ``std**2 / n``; the scatter ``std`` is returned
    here and the caller squares it, because NumPy squares a scalar with the
    C library's ``pow``, whose last bit a compiled ``std * std`` does not
    always reproduce.

    Returns:
        (n_kept, means, mean_variances, scatters): three (B,) arrays, NaN
        when no sample is left; ``mean_variances`` is NaN without a variance
        map.
    """
    index, intens, variances, _ = _clipped_ring_samples(
        sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance, x0, y0, sma, eps, pa,
        use_eccentric_anomaly, clip_low, clip_high, nclip, table[1],
    )  # fmt: skip
    means, mean_variances, scatters = _sample_statistics(intens, variances, use_variance)
    return index.shape[0], means, mean_variances, scatters


def _ring_statistics(*arguments):
    """:func:`_ring_statistics_numba` with the angle table of the ring."""
    return _ring_statistics_numba(*arguments, harmonic_table(arguments[9]))


#: None when numba is not available: the gradients then use the separate functions.
ring_statistics = _ring_statistics if NUMBA_AVAILABLE else None


@njit(cache=True)
def _loose_ring_samples_numba(
    sampling_stack,
    raw_stack,
    order,
    band_masks,
    band_has_mask,
    var_stack,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    use_eccentric_anomaly,
    clip_low,
    clip_high,
    nclip,
):
    """Read a ring under loose validity and clip each band on its own samples, in one compiled call.

    Does what the loose-validity branch of ``sampling_mb._sample_along_ellipse``
    followed by ``fitting_mb._per_band_sigma_clip_loose`` does with separate
    calls. Each band keeps, in ring order, the samples it can use
    (:func:`_read_ring_stack_loose_numba`) and is then clipped on those samples
    alone: :func:`_clip_ring` is called with one band at a time, so no band's
    clipping removes a sample from another. The values, angles and variances
    are those of the separate calls, bit for bit.

    Args:
        sampling_stack, raw_stack, order, band_masks, band_has_mask, var_stack,
            use_variance: as in :func:`_read_ring_stack_loose_numba`.
        x0, y0, sma, eps, pa: the ellipse. ``eps`` must be in [0, 1).
        use_eccentric_anomaly: sample in eccentric anomaly; the returned
            angles are then eccentric anomalies, as the fit uses them.
        clip_low, clip_high, nclip: sigma-clipping limits and passes.

    Returns:
        (angles, intens, variances, n_valid, n_kept, n_samples): ``angles`` and
        ``intens`` are (B, N) and ``variances`` (B, N), or (B, 0) without a
        variance map; band ``b`` holds its kept samples in its first
        ``n_kept[b]`` entries (the rest is not defined). ``n_valid`` (B,)
        counts each band's usable samples before clipping and ``n_samples``
        the samples tried on the ring.
    """
    n_bands = raw_stack.shape[0]
    n_samples = max(64, int(2.0 * np.pi * sma))
    x_coords, y_coords, angle_full, _ = _compute_ellipse_coords_numba(
        n_samples, sma, eps, pa, x0, y0, use_eccentric_anomaly
    )
    intens_full, variances_full, usable = _read_ring_stack_loose_numba(
        sampling_stack, raw_stack, order, band_masks, band_has_mask, var_stack, use_variance, y_coords, x_coords
    )
    angles = np.empty((n_bands, n_samples))
    intens = np.empty((n_bands, n_samples))
    variances = np.empty((n_bands, n_samples if use_variance else 0))
    n_valid = np.zeros(n_bands, dtype=np.int64)
    n_kept = np.zeros(n_bands, dtype=np.int64)
    for b in range(n_bands):
        count = 0
        for i in range(n_samples):
            if usable[b, i]:
                angles[b, count] = angle_full[i]
                intens[b, count] = intens_full[b, i]
                if use_variance:
                    variances[b, count] = variances_full[b, i]
                count += 1
        n_valid[b] = count
        n_kept[b] = _clip_ring(
            angles[b], intens[b : b + 1], variances[b : b + 1], use_variance, count, clip_low, clip_high, nclip
        )
    return angles, intens, variances, n_valid, n_kept, n_samples


#: None when numba is not available: loose validity then uses the separate calls.
loose_ring_samples = _loose_ring_samples_numba if NUMBA_AVAILABLE else None


@njit(cache=True)
def _ring_statistics_loose_numba(
    sampling_stack,
    raw_stack,
    order,
    band_masks,
    band_has_mask,
    var_stack,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    use_eccentric_anomaly,
    clip_low,
    clip_high,
    nclip,
):
    """Loose-validity counterpart of :func:`_ring_statistics_numba`: each band's mean on its own samples.

    The samples are those of :func:`_loose_ring_samples_numba` (clipped per band
    with ``nclip`` > 0), and each band's mean, variance of that mean and scatter are
    summed as in :func:`_ring_statistics_numba`, so they are bit for bit those
    of ``_shared._ring_statistic_and_variance`` with the mean integrator on
    that band's samples.

    Returns:
        (n_kept, means, mean_variances, scatters): four (B,) arrays; the last
        three are NaN for a band without samples, and ``mean_variances`` is NaN
        without a variance map.
    """
    _, intens, variances, _, n_kept, n_samples = _loose_ring_samples_numba(
        sampling_stack,
        raw_stack,
        order,
        band_masks,
        band_has_mask,
        var_stack,
        use_variance,
        x0,
        y0,
        sma,
        eps,
        pa,
        use_eccentric_anomaly,
        clip_low,
        clip_high,
        nclip,
    )
    n_bands = intens.shape[0]
    means = np.full(n_bands, np.nan)
    mean_variances = np.full(n_bands, np.nan)
    scatters = np.full(n_bands, np.nan)
    values = np.empty(n_samples)
    scratch = np.empty(n_samples)
    for b in range(n_bands):
        count = n_kept[b]
        if count == 0:
            continue
        for i in range(count):
            values[i] = intens[b, i]
        mean, variance = _mean_and_variance(values, count, scratch)
        means[b] = mean
        scatters[b] = np.sqrt(variance)
        if use_variance:
            for i in range(count):
                values[i] = variances[b, i]
            mean_variances[b] = _pairwise_sum(values, 0, count) / (count * count)
    return n_kept, means, mean_variances, scatters


#: None when numba is not available: the gradients then use the separate functions.
ring_statistics_loose = _ring_statistics_loose_numba if NUMBA_AVAILABLE else None


@njit(cache=True)
def _joint_ring_iteration_loose_numba(
    sampling_stack,
    raw_stack,
    order,
    band_masks,
    band_has_mask,
    var_stack,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    use_eccentric_anomaly,
    clip_low,
    clip_high,
    nclip,
    min_count,
    min_fraction,
    band_weights,
    shared_scale,
    normalize,
):
    """One iteration of the joint multi-band ring fit under loose validity, in one compiled call.

    The loose-validity counterpart of :func:`_joint_ring_iteration_numba`. It
    does what the loose-validity branch of ``fitting_mb.fit_isophote_mb`` does
    with separate calls: each band's samples, clipped on their own
    (:func:`_loose_ring_samples_numba`, the samples of the separate calls bit
    for bit); the band-drop test (a band is kept when it has at least
    ``min_count`` samples and at least ``min_fraction`` of the samples tried);
    the joint solve of ``fit_first_and_second_harmonics_joint_loose`` over the
    kept bands::

        I_b(phi) = I0_b + s_b * (A1 sin + B1 cos + A2 sin 2phi + B2 cos 2phi)

    where each band contributes its own samples, weighted by ``w_b`` (divided
    by the variance with a variance map, and by the band's sample count when
    ``normalize``); and the two scatters about that fit. ``s_b``
    (``shared_scale``) is 1 for the amplitude form and the band's radial
    gradient for the geometry-step form.

    The solve uses the same normal equations as the separate function, with the
    sums taken in another order, so its results agree with it to rounding, not
    bit for bit. How far apart two orders of summation land grows with the
    condition of the normal matrix: on bands whose flux scales differ by many
    orders of magnitude while their factors ``s_b`` do not follow them, the two
    solutions can differ by a sizeable fraction of their errors, and neither is
    the more accurate one.

    Args:
        sampling_stack, raw_stack, order, band_masks, band_has_mask, var_stack,
            use_variance, x0, y0, sma, eps, pa, use_eccentric_anomaly,
            clip_low, clip_high, nclip: as in :func:`_loose_ring_samples_numba`.
        min_count, min_fraction: the band-drop limits.
        band_weights: (B,) weight of each band in the fit.
        shared_scale: (B,) factor ``s_b`` of the shared terms.
        normalize: divide each band's weights by its sample count.

    Returns:
        (angles, intens, variances, n_valid, n_kept, n_samples, kept_bands,
        coeffs, covariance, rms, weighted_rms): the first six as returned by
        :func:`_loose_ring_samples_numba`; ``kept_bands`` (B,) booleans, the
        bands that pass the drop test; ``coeffs`` ``[I0_0 .. I0_{B-1}, A1, B1,
        A2, B2]`` in the units of the solve with NaN for a dropped band, and
        ``covariance`` the inverse of the normal matrix of the kept bands
        written at their places, zero for a dropped band. ``rms`` is the
        scatter of the kept bands' residuals about their mean and
        ``weighted_rms`` ``sqrt(sum(w r^2) / sum(w))`` with the weights of the
        fit, ``w_b`` without a variance map (NaN when the weights do not sum
        to a finite positive number). With fewer than two kept bands, or fewer
        than ``6 + B`` samples in all bands together, nothing is fitted:
        ``coeffs`` is NaN, ``covariance`` zero and both scatters NaN. A
        singular matrix, or one with a non-finite entry, raises
        ``numpy.linalg.LinAlgError``; the caller then uses the separate
        functions.
    """
    angles, intens, variances, n_valid, n_kept, n_samples = _loose_ring_samples_numba(
        sampling_stack,
        raw_stack,
        order,
        band_masks,
        band_has_mask,
        var_stack,
        use_variance,
        x0,
        y0,
        sma,
        eps,
        pa,
        use_eccentric_anomaly,
        clip_low,
        clip_high,
        nclip,
    )
    n_bands = raw_stack.shape[0]
    n_attempted = max(n_samples, 1)
    kept_bands = np.zeros(n_bands, dtype=np.bool_)
    n_kept_bands = 0
    for b in range(n_bands):
        if n_kept[b] >= min_count and n_kept[b] / n_attempted >= min_fraction:
            kept_bands[b] = True
            n_kept_bands += 1

    n_full = n_bands + 4
    coeffs = np.full(n_full, np.nan)
    covariance = np.zeros((n_full, n_full))
    rms = np.nan
    weighted_rms = np.nan
    if n_kept_bands >= 2 and n_kept.sum() >= 6 + n_bands:
        # The kept bands, in band order, and their rows of the solve.
        places = np.empty(n_kept_bands, dtype=np.int64)
        p = 0
        for b in range(n_bands):
            if kept_bands[b]:
                places[p] = b
                p += 1
        n_terms = n_kept_bands + 4
        normal_matrix = np.zeros((n_terms, n_terms))
        right_side = np.zeros(n_terms)
        basis = np.empty(4)
        for p in range(n_kept_bands):
            b = places[p]
            count_factor = 1.0 / max(n_kept[b], 1)
            for i in range(n_kept[b]):
                angle = angles[b, i]
                basis[0] = np.sin(angle)
                basis[1] = np.cos(angle)
                basis[2] = np.sin(2.0 * angle)
                basis[3] = np.cos(2.0 * angle)
                weight = band_weights[b] / variances[b, i] if use_variance else band_weights[b]
                if normalize:
                    weight = weight * count_factor
                value = intens[b, i]
                normal_matrix[p, p] += weight
                right_side[p] += weight * value
                for k in range(4):
                    scaled = basis[k] * shared_scale[b]
                    weighted = scaled * weight
                    normal_matrix[p, n_kept_bands + k] += weighted
                    right_side[n_kept_bands + k] += weighted * value
                    for m in range(k, 4):
                        normal_matrix[n_kept_bands + k, n_kept_bands + m] += weighted * basis[m] * shared_scale[b]
        for a in range(n_terms):
            for c in range(a):
                normal_matrix[a, c] = normal_matrix[c, a]
        solution = np.linalg.solve(normal_matrix, right_side)
        inverse = np.linalg.inv(normal_matrix)
        # Back to the places of all bands.
        for p in range(n_kept_bands):
            coeffs[places[p]] = solution[p]
            for q in range(n_kept_bands):
                covariance[places[p], places[q]] = inverse[p, q]
            for k in range(4):
                covariance[places[p], n_bands + k] = inverse[p, n_kept_bands + k]
                covariance[n_bands + k, places[p]] = inverse[n_kept_bands + k, p]
        for k in range(4):
            coeffs[n_bands + k] = solution[n_kept_bands + k]
            for m in range(4):
                covariance[n_bands + k, n_bands + m] = inverse[n_kept_bands + k, n_kept_bands + m]

        total = 0
        for p in range(n_kept_bands):
            total += n_kept[places[p]]
        residuals = np.empty(total)
        weight_sum = 0.0
        weighted_squares = 0.0
        t = 0
        for p in range(n_kept_bands):
            b = places[p]
            band_weight = band_weights[b] / n_kept[b] if normalize else band_weights[b]
            for i in range(n_kept[b]):
                angle = angles[b, i]
                shared = (
                    coeffs[n_bands] * np.sin(angle)
                    + coeffs[n_bands + 1] * np.cos(angle)
                    + coeffs[n_bands + 2] * np.sin(2.0 * angle)
                    + coeffs[n_bands + 3] * np.cos(2.0 * angle)
                )
                residual = intens[b, i] - (coeffs[b] + shared_scale[b] * shared)
                residuals[t] = residual
                t += 1
                weight = band_weight / variances[b, i] if use_variance else band_weight
                weight_sum += weight
                weighted_squares += weight * residual * residual
        _, variance = _mean_and_variance(residuals, total, np.empty(total))
        rms = np.sqrt(variance)
        if np.isfinite(weight_sum) and weight_sum > 0.0:
            weighted_rms = np.sqrt(weighted_squares / weight_sum)

    return (
        angles,
        intens,
        variances,
        n_valid,
        n_kept,
        n_samples,
        kept_bands,
        coeffs,
        covariance,
        rms,
        weighted_rms,
    )


#: None when numba is not available: loose validity then uses the separate functions.
joint_ring_iteration_loose = _joint_ring_iteration_loose_numba if NUMBA_AVAILABLE else None


@njit(cache=True)
def _harmonic_deviations_numba(angles, intens, variances, use_variance, orders, sma, gradients):
    """Higher-order harmonics of every band on one ring, in one compiled call.

    For each band and each order ``n`` it does what
    ``isoster.fitting.compute_deviations`` does: fit ``c0 + a sin(n phi) +
    b cos(n phi)`` to the band's samples (weighted by 1/variance with a
    variance map) and divide ``a``, ``b`` and their errors by
    ``sma * abs(gradient)``. With a variance map the errors come from
    ``(A^T W A)^-1``; without one from ``(A^T A)^-1`` times the variance of
    the residuals with three degrees of freedom removed.

    The three-term fit solves the normal equations. With a variance map the
    separate function does the same, so only the order of the sums differs.
    Without one it uses an SVD-based solve; the normal equations agree with it
    to rounding on a full ring and lose accuracy on a short arc, so a fit
    whose variance inflation ``covariance[a, a] * normal_matrix[a, a]`` is not
    inside (0, ``MAX_VARIANCE_INFLATION``) is flagged and left to the caller,
    as in ``numba_kernels.ring_iteration``. Measured agreement with the
    separate function on full rings: within 6e-14 of the error without a
    variance map and 3e-11 with one; in whole fits within 8e-10. On a band
    that is constant to rounding without a variance map both fit rounding
    noise and their values are unrelated.

    Args:
        angles: (N,) sample angles. intens: (B, N). variances: (B, N), read
        only when ``use_variance``. orders: (L,) integer orders.
        gradients: (B,) radial gradient of each band; 0 gives zeros.

    Returns:
        (values, usable): ``values[b, l]`` is ``(a, b, a_err, b_err)``;
        ``usable[b, l]`` is False where the caller must use the separate
        function (flagged fit, or 3 samples or fewer). A singular matrix
        raises ``numpy.linalg.LinAlgError``.
    """
    n_bands, n = intens.shape
    n_orders = orders.shape[0]
    values = np.zeros((n_bands, n_orders, 4))
    usable = np.ones((n_bands, n_orders), dtype=np.bool_)
    if n <= 3:
        usable[:, :] = False
        return values, usable
    sines = np.empty(n)
    cosines = np.empty(n)
    residuals = np.empty(n)
    scratch = np.empty(n)
    normal_matrix = np.empty((3, 3))
    covariance = np.empty((3, 3))
    well_posed = True
    for order_index in range(n_orders):
        order = orders[order_index]
        for i in range(n):
            sines[i] = np.sin(order * angles[i])
            cosines[i] = np.cos(order * angles[i])
        for b in range(n_bands):
            if use_variance or b == 0:  # without a variance map every band has the same matrix
                n00 = n01 = n02 = n11 = n12 = n22 = 0.0
                for i in range(n):
                    weight = 1.0 / variances[b, i] if use_variance else 1.0
                    weighted_sine = weight * sines[i]
                    weighted_cosine = weight * cosines[i]
                    n00 += weight
                    n01 += weighted_sine
                    n02 += weighted_cosine
                    n11 += weighted_sine * sines[i]
                    n12 += weighted_sine * cosines[i]
                    n22 += weighted_cosine * cosines[i]
                normal_matrix[0, 0], normal_matrix[1, 1], normal_matrix[2, 2] = n00, n11, n22
                normal_matrix[0, 1] = normal_matrix[1, 0] = n01
                normal_matrix[0, 2] = normal_matrix[2, 0] = n02
                normal_matrix[1, 2] = normal_matrix[2, 1] = n12
                covariance, well_posed = _invert_normal_matrix(normal_matrix)
                if use_variance and not well_posed:
                    covariance = np.linalg.inv(normal_matrix)
            if not use_variance and not well_posed:
                usable[b, order_index] = False
                continue
            r0 = r1 = r2 = 0.0
            for i in range(n):
                value = intens[b, i] / variances[b, i] if use_variance else intens[b, i]
                r0 += value
                r1 += value * sines[i]
                r2 += value * cosines[i]
            c0 = covariance[0, 0] * r0 + covariance[0, 1] * r1 + covariance[0, 2] * r2
            c1 = covariance[1, 0] * r0 + covariance[1, 1] * r1 + covariance[1, 2] * r2
            c2 = covariance[2, 0] * r0 + covariance[2, 1] * r1 + covariance[2, 2] * r2
            scale = 1.0
            if not use_variance:
                for i in range(n):
                    residuals[i] = intens[b, i] - (c0 + c1 * sines[i] + c2 * cosines[i])
                # The variance of the residuals about their mean, three degrees of freedom removed.
                _, variance = _mean_and_variance(residuals, n, scratch)
                scale = variance * n / (n - 3)
            factor = sma * abs(gradients[b])
            if factor == 0.0:
                continue
            values[b, order_index, 0] = c1 / factor
            values[b, order_index, 1] = c2 / factor
            values[b, order_index, 2] = np.sqrt(covariance[1, 1] * scale) / factor
            values[b, order_index, 3] = np.sqrt(covariance[2, 2] * scale) / factor
    return values, usable


#: None when numba is not available: the harmonics then use the separate function.
harmonic_deviations = _harmonic_deviations_numba if NUMBA_AVAILABLE else None


@njit(cache=True)
def _add_band_rows(meat, position, n_intercepts, scale, noise, total, sums, products):
    """Add ``noise * sum(f a a^T)`` over one band's rows ``a = [e_position, scale * h]`` to ``meat``.

    ``total``, ``sums`` and ``products`` are that band's sums of ``f``, ``f h`` and
    ``f h h^T`` over its samples, with ``f`` the row factor (weight squared, times
    the pixel variance with a variance map). Without intercept columns
    (``n_intercepts == 0``) only the shared block is touched.
    """
    n_shared = sums.shape[0]
    if n_intercepts > 0:
        meat[position, position] += noise * total
        for k in range(n_shared):
            value = noise * scale * sums[k]
            meat[position, n_intercepts + k] += value
            meat[n_intercepts + k, position] += value
    for k in range(n_shared):
        for m in range(n_shared):
            meat[n_intercepts + k, n_intercepts + m] += noise * scale * scale * products[k, m]


@njit(cache=True)
def _joint_error_covariance_numba(
    bread,
    angles,
    intens,
    variances,
    counts,
    solve_bands,
    band_weights,
    band_scale,
    orders,
    use_variance,
    coupled,
    normalize,
    floors,
    intercept_rms_convention,
):
    """Covariance of a joint solve's coefficients from each band's own noise, in one compiled call.

    Does what ``fitting_mb._joint_coefficient_covariance_numpy`` does. The
    covariance is the sandwich ``(A^T W A)^-1 (A^T W S W A) (A^T W A)^-1`` of the
    solve whose inverse normal matrix is ``bread``. ``S`` is the pixel variance with
    a variance map; without one it is each band's own noise: the scatter of the
    band's samples about its own fit of an intercept and the shared harmonics (sin
    and cos of orders 1, 2 and ``orders``), over ``N - p``, floored at the band's
    entry of ``floors``.
    ``intercept_rms_convention`` recounts each intercept's own variance with that
    noise over ``N``, the ``rms**2`` of single-band ``intens_err``.

    The separate function rebuilds the stacked design matrix ``A`` and multiplies
    it out. Here ``A^T W S W A`` is summed band by band from the harmonic sums of
    each band's samples (once for all bands when they share their angles), and
    the own fit solves its normal equations from the same sums. The quantity is
    the same and the order of the sums differs, so the result agrees with the
    separate function to rounding, not bit for bit. The variance-map shortcut
    (equal band weights, no count normalization, where the sandwich is ``w (A^T W
    A)^-1``) is the same multiplication there and here, so it is bit for bit.

    Args:
        bread: (P, P) ``(A^T W A)^-1`` in the layout of the coefficient vector
            ``[I0_0 .. I0_{B-1}, A1, B1, A2, B2, higher orders]``.
        angles: (1, M) angles shared by every band in the solve, or (S, M), one
            row per entry of ``solve_bands``. Only the first ``counts[p]`` entries of
            a row are read.
        intens: (S, M) the samples of each band in the solve.
        variances: (S, M) their pixel variances, read only when ``use_variance``.
        counts: (S,) number of samples of each band, at least 1.
        solve_bands: (S,) full-list index of each band in the solve.
        band_weights: (B,) weight ``w_b`` of every band.
        band_scale: (B,) factor ``s_b`` of every band's shared columns.
        orders: (L,) the extra shared harmonic orders.
        use_variance: ``S`` is the pixel variance, and each row's weight is
            ``w_b`` divided by it.
        coupled: the intercepts are columns of the solve
            (``fit_per_band_intens_jointly``).
        normalize: each band's weight is divided by its sample count.
        floors: (B,) the ``sigma_bg**2`` floor of each band's own noise; NaN for none.
        intercept_rms_convention: see above; without a variance map and with
            ``coupled`` only.

    Returns:
        (P, P) covariance. With ``coupled`` it is zero outside the solved columns
        (the bands in the solve and the shared terms); otherwise it is ``bread``
        with the shared block replaced. An own fit whose normal matrix is
        singular or not finite raises ``numpy.linalg.LinAlgError``; the caller
        then uses the separate function, which solves it by least squares.
    """
    n_bands = band_weights.shape[0]
    n_solve = solve_bands.shape[0]
    n_shared = 4 + 2 * orders.shape[0]
    n_intercepts = n_solve if coupled else 0
    n_block = n_intercepts + n_shared
    # Place of each solved column in the coefficient vector.
    columns = np.empty(n_block, dtype=np.int64)
    for p in range(n_intercepts):
        columns[p] = solve_bands[p]
    for k in range(n_shared):
        columns[n_intercepts + k] = n_bands + k
    covariance = np.zeros(bread.shape) if coupled else bread.copy()

    if use_variance and not normalize:
        # The weights are the inverse variances times one factor w when the band
        # weights are equal: the sandwich is then w (A^T W A)^-1 exactly.
        weight = band_weights[solve_bands[0]]
        equal = True
        for p in range(n_solve):
            if not (band_weights[solve_bands[p]] == weight):
                equal = False
        if equal:
            for a in range(n_block):
                for c in range(n_block):
                    covariance[columns[a], columns[c]] = bread[columns[a], columns[c]] * weight
            return covariance

    n_fit = 1 + n_shared
    shared_angles = angles.shape[0] == 1
    recount = intercept_rms_convention and coupled and not use_variance
    table = np.empty((intens.shape[1], n_shared))
    sums = np.zeros(n_shared)
    products = np.zeros((n_shared, n_shared))
    band_sums = np.empty(n_shared)
    band_products = np.empty((n_shared, n_shared))
    normal_matrix = np.empty((n_fit, n_fit))
    right_side = np.empty(n_fit)
    meat = np.zeros((n_block, n_block))
    meat_rms = np.zeros((n_block, n_block))
    for p in range(n_solve):
        b = solve_bands[p]
        n = counts[p]
        if p == 0 or not shared_angles:
            row = 0 if shared_angles else p
            for i in range(n):
                angle = angles[row, i]
                table[i, 0] = np.sin(angle)
                table[i, 1] = np.cos(angle)
                table[i, 2] = np.sin(2.0 * angle)
                table[i, 3] = np.cos(2.0 * angle)
                for j in range(orders.shape[0]):
                    table[i, 4 + 2 * j] = np.sin(orders[j] * angle)
                    table[i, 5 + 2 * j] = np.cos(orders[j] * angle)
            if not use_variance:
                # Unweighted harmonic sums: the own fit's normal matrix, and the
                # band's rows of the sandwich up to its constant weight.
                sums[:] = 0.0
                products[:, :] = 0.0
                for i in range(n):
                    for k in range(n_shared):
                        sums[k] += table[i, k]
                        for m in range(k, n_shared):
                            products[k, m] += table[i, k] * table[i, m]
                for k in range(n_shared):
                    for m in range(k):
                        products[k, m] = products[m, k]
        weight = band_weights[b] / n if normalize else band_weights[b]
        noise = 1.0
        noise_rms = 1.0
        if use_variance:
            # Row weight w_b / v_i and noise v_i: each row adds w_b**2 / v_i * a a^T.
            total = 0.0
            band_sums[:] = 0.0
            band_products[:, :] = 0.0
            for i in range(n):
                row_weight = weight / variances[p, i]
                factor = row_weight * row_weight * variances[p, i]
                total += factor
                for k in range(n_shared):
                    weighted = factor * table[i, k]
                    band_sums[k] += weighted
                    for m in range(k, n_shared):
                        band_products[k, m] += weighted * table[i, m]
            for k in range(n_shared):
                for m in range(k):
                    band_products[k, m] = band_products[m, k]
        else:
            # The band's noise: its scatter about its own harmonic fit.
            squares = 0.0
            if n > n_fit:
                normal_matrix[0, 0] = n
                right_side[:] = 0.0
                for k in range(n_shared):
                    normal_matrix[0, 1 + k] = sums[k]
                    normal_matrix[1 + k, 0] = sums[k]
                    for m in range(n_shared):
                        normal_matrix[1 + k, 1 + m] = products[k, m]
                for i in range(n):
                    value = intens[p, i]
                    right_side[0] += value
                    for k in range(n_shared):
                        right_side[1 + k] += table[i, k] * value
                solution = np.linalg.solve(normal_matrix, right_side)
                for i in range(n):
                    model = solution[0]
                    for k in range(n_shared):
                        model += solution[1 + k] * table[i, k]
                    residual = intens[p, i] - model
                    squares += residual * residual
                noise = squares / (n - n_fit)
            else:
                noise = 0.0  # no degree of freedom left: the samples carry no noise estimate
            noise_rms = squares / n
            floor = floors[b]
            if floor > noise:
                noise = floor
            if floor > noise_rms:
                noise_rms = floor
            factor = weight * weight
            total = factor * n
            for k in range(n_shared):
                band_sums[k] = factor * sums[k]
                for m in range(n_shared):
                    band_products[k, m] = factor * products[k, m]
        _add_band_rows(meat, p, n_intercepts, band_scale[b], noise, total, band_sums, band_products)
        if recount:
            _add_band_rows(meat_rms, p, n_intercepts, band_scale[b], noise_rms, total, band_sums, band_products)

    bread_block = np.empty((n_block, n_block))
    for a in range(n_block):
        for c in range(n_block):
            bread_block[a, c] = bread[columns[a], columns[c]]
    middle = np.zeros((n_block, n_block))
    for q in range(n_block):
        for c in range(n_block):
            value = 0.0
            for r in range(n_block):
                value += meat[q, r] * bread_block[r, c]
            middle[q, c] = value
    for a in range(n_block):
        for c in range(n_block):
            value = 0.0
            for q in range(n_block):
                # The separate function multiplies by bread on the left with a
                # variance map and by its transpose without one; the two are
                # equal to rounding, as bread is symmetric.
                left = bread_block[a, q] if use_variance else bread_block[q, a]
                value += left * middle[q, c]
            covariance[columns[a], columns[c]] = value
    if recount:
        for p in range(n_solve):
            value = 0.0
            for q in range(n_block):
                for r in range(n_block):
                    value += bread_block[q, p] * meat_rms[q, r] * bread_block[r, p]
            covariance[solve_bands[p], solve_bands[p]] = value
    return covariance


#: None when numba is not available: the error step then uses the separate function.
joint_error_covariance = _joint_error_covariance_numba if NUMBA_AVAILABLE else None


def warmup_numba_mb() -> None:
    """
    Trigger numba JIT compilation for the multi-band kernels.

    Mirrors :func:`isoster.numba_kernels.warmup_numba` so benchmark
    callers can warm up both the single-band and multi-band paths.
    """
    if not NUMBA_AVAILABLE:
        return
    # Warm both ring-read kernels on a two-band stack.
    stack = np.zeros((2, 8, 8), dtype=np.float64)
    ys = np.linspace(1.0, 6.0, 5)
    xs = np.linspace(1.0, 6.0, 5)
    out = np.empty((2, 5), dtype=np.float64)
    _bilinear_sample_stack_numba(stack, ys, xs, out)
    _cubic_sample_stack_numba(stack, stack, ys, xs, out)
    for order in (1, 3):
        _read_ring_stack_numba(stack, stack, order, (stack[0],), 1, stack, True, ys, xs, ys, xs)
        _read_ring_stack_loose_numba(
            stack, stack, order, (stack[0], stack[1]), np.array([True, False]), stack, True, ys, xs
        )
        _ring_statistics(stack, stack, order, (stack[0],), 1, stack, True, 4.0, 4.0, 2.0, 0.2, 0.3, False, 3.0, 3.0, 1)
        # Compiles the loose samples (and the one-band clipping) it calls as well.
        _ring_statistics_loose_numba(
            stack,
            stack,
            order,
            (stack[0], stack[1]),
            np.array([True, False]),
            stack,
            True,
            4.0,
            4.0,
            2.0,
            0.2,
            0.3,
            False,
            3.0,
            3.0,
            1,
        )
        _joint_ring_iteration(
            stack,
            stack,
            order,
            (stack[0],),
            1,
            stack,
            True,
            4.0,
            4.0,
            2.0,
            0.2,
            0.3,
            False,
            3.0,
            3.0,
            1,
            np.ones(2),
            np.ones(2),
        )
        _joint_ring_iteration_loose_numba(
            stack,
            stack,
            order,
            (stack[0], stack[1]),
            np.array([True, False]),
            stack,
            True,
            4.0,
            4.0,
            2.0,
            0.2,
            0.3,
            False,
            3.0,
            3.0,
            1,
            6,
            0.2,
            np.ones(2),
            np.ones(2),
            False,
        )

    phi = np.linspace(0.0, 2.0 * np.pi, 64)
    for use_variance in (False, True):
        _harmonic_deviations_numba(
            phi, np.ones((2, 64)) + np.sin(phi), np.ones((2, 64)), use_variance, np.array([3, 4]), 5.0, np.ones(2)
        )
        # The error step: one signature for every layout and setting.
        _joint_error_covariance_numba(
            np.eye(6),
            phi.reshape(1, 64),
            np.ones((2, 64)) + np.sin(phi),
            np.ones((2, 64)),
            np.full(2, 64, dtype=np.int64),
            np.arange(2, dtype=np.int64),
            np.array([1.0, 2.0]),
            np.ones(2),
            np.empty(0, dtype=np.int64),
            use_variance,
            True,
            False,
            np.full(2, np.nan),
            True,
        )
    _ = _build_joint_design_matrix_numba(phi, 2)
    # Warm the jagged-builder kernel for both normalize=False and =True.
    n_per_band = np.array([64, 60], dtype=np.int64)
    band_offsets = np.array([0, 64], dtype=np.int64)
    phi_concat = np.concatenate([phi, phi[:60]])
    _ = _build_joint_design_matrix_jagged_numba(
        phi_concat,
        band_offsets,
        n_per_band,
        2,
        False,
    )
    _ = _build_joint_design_matrix_jagged_numba(
        phi_concat,
        band_offsets,
        n_per_band,
        2,
        True,
    )
    # Warm the higher-order joint design-matrix kernels (Section 6).
    orders = np.array([3, 4], dtype=np.int64)
    _ = _build_joint_design_matrix_higher_numba(phi, 2, orders)
    _ = _build_joint_design_matrix_jagged_higher_numba(
        phi_concat,
        band_offsets,
        n_per_band,
        2,
        orders,
        False,
    )
    _ = _build_joint_design_matrix_jagged_higher_numba(
        phi_concat,
        band_offsets,
        n_per_band,
        2,
        orders,
        True,
    )
    # Warm the per-band bilinear stack sampler.
    stack = np.zeros((2, 16, 16), dtype=np.float64)
    yc = np.linspace(2.5, 12.5, 16, dtype=np.float64)
    xc = np.linspace(2.5, 12.5, 16, dtype=np.float64)
    out = np.empty((2, 16), dtype=np.float64)
    _bilinear_sample_stack_numba(stack, yc, xc, out)


@njit(cache=True)
def _build_joint_design_matrix_jagged_numba(
    phi_concat: NDArray[np.float64],
    band_offsets: NDArray[np.int64],
    n_per_band: NDArray[np.int64],
    n_bands: int,
    normalize: bool,
) -> NDArray[np.float64]:
    """Numba-JIT inner kernel for ``build_joint_design_matrix_jagged``.

    Operates on a single concatenated ``phi`` vector with per-band
    offsets so numba does not have to deal with a Python list of
    arrays of varying length (lists of arrays are not first-class
    numba types).
    """
    n_total = int(phi_concat.shape[0])
    n_cols = n_bands + 4
    A = np.zeros((n_total, n_cols), dtype=np.float64)
    for b in range(n_bands):
        n_b = int(n_per_band[b])
        if n_b == 0:
            continue
        offset = int(band_offsets[b])
        if normalize:
            scale = np.sqrt(1.0 / n_b)
        else:
            scale = 1.0
        for i in range(n_b):
            row = offset + i
            p = phi_concat[row]
            A[row, b] = scale
            A[row, n_bands + 0] = scale * np.sin(p)
            A[row, n_bands + 1] = scale * np.cos(p)
            A[row, n_bands + 2] = scale * np.sin(2.0 * p)
            A[row, n_bands + 3] = scale * np.cos(2.0 * p)
    return A


def _build_joint_design_matrix_jagged_numpy(
    phi_concat: NDArray[np.float64],
    band_offsets: NDArray[np.int64],
    n_per_band: NDArray[np.int64],
    n_bands: int,
    normalize: bool,
) -> NDArray[np.float64]:
    """NumPy fallback (used when numba is unavailable / disabled)."""
    n_total = int(phi_concat.shape[0])
    n_cols = n_bands + 4
    A = np.zeros((n_total, n_cols), dtype=np.float64)
    for b in range(n_bands):
        n_b = int(n_per_band[b])
        if n_b == 0:
            continue
        offset = int(band_offsets[b])
        scale = float(np.sqrt(1.0 / n_b)) if normalize else 1.0
        rng = slice(offset, offset + n_b)
        p = phi_concat[rng]
        A[rng, b] = scale
        A[rng, n_bands + 0] = scale * np.sin(p)
        A[rng, n_bands + 1] = scale * np.cos(p)
        A[rng, n_bands + 2] = scale * np.sin(2.0 * p)
        A[rng, n_bands + 3] = scale * np.cos(2.0 * p)
    return A


_build_joint_design_matrix_jagged_impl = (
    _build_joint_design_matrix_jagged_numba if NUMBA_AVAILABLE else _build_joint_design_matrix_jagged_numpy
)


@njit(cache=True)
def _build_joint_design_matrix_higher_numba(
    phi: NDArray[np.float64],
    n_bands: int,
    orders: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Numba kernel for the shared-validity higher-order joint design matrix.

    Extends :func:`_build_joint_design_matrix_numba` with ``2*L`` extra
    columns ``[sin(orders[0]·φ), cos(orders[0]·φ), ..., sin(orders[L-1]·φ),
    cos(orders[L-1]·φ)]`` shared across all bands. Layout:

        col 0..B-1    : per-band indicator (I0_b)
        col B..B+3    : shared (A1, B1, A2, B2)
        col B+4..B+3+2L : shared (A_{orders[0]}, B_{orders[0]}, ...)

    The first ``B + 4`` columns reproduce the standard joint design matrix
    bit-for-bit, so callers that read ``coeffs[n_bands..n_bands+3]`` (e.g.
    geometry-update math, ``_compute_parameter_errors_from_joint``) keep
    working with the wider solve.
    """
    n_samples = phi.shape[0]
    L = int(orders.shape[0])
    n_rows = n_bands * n_samples
    n_cols = n_bands + 4 + 2 * L
    A = np.zeros((n_rows, n_cols), dtype=np.float64)

    for b in range(n_bands):
        for i in range(n_samples):
            row = b * n_samples + i
            A[row, b] = 1.0
            p = phi[i]
            A[row, n_bands + 0] = np.sin(p)
            A[row, n_bands + 1] = np.cos(p)
            A[row, n_bands + 2] = np.sin(2.0 * p)
            A[row, n_bands + 3] = np.cos(2.0 * p)
            for j in range(L):
                n_order = orders[j]
                A[row, n_bands + 4 + 2 * j] = np.sin(n_order * p)
                A[row, n_bands + 4 + 2 * j + 1] = np.cos(n_order * p)
    return A


def _build_joint_design_matrix_higher_numpy(
    phi: NDArray[np.float64],
    n_bands: int,
    orders: NDArray[np.int64],
) -> NDArray[np.float64]:
    """NumPy fallback for the higher-order shared-validity builder."""
    n_samples = int(phi.shape[0])
    L = int(orders.shape[0])
    n_cols = n_bands + 4 + 2 * L
    A = np.zeros((n_bands * n_samples, n_cols), dtype=np.float64)

    band_idx = np.repeat(np.arange(n_bands), n_samples)
    row_idx = np.arange(n_bands * n_samples)
    A[row_idx, band_idx] = 1.0

    sin1 = np.sin(phi)
    cos1 = np.cos(phi)
    sin2 = np.sin(2.0 * phi)
    cos2 = np.cos(2.0 * phi)
    geom = np.column_stack([sin1, cos1, sin2, cos2])  # (N, 4)
    A[:, n_bands : n_bands + 4] = np.tile(geom, (n_bands, 1))

    if L > 0:
        higher = np.empty((n_samples, 2 * L), dtype=np.float64)
        for j in range(L):
            n_order = int(orders[j])
            higher[:, 2 * j] = np.sin(n_order * phi)
            higher[:, 2 * j + 1] = np.cos(n_order * phi)
        A[:, n_bands + 4 :] = np.tile(higher, (n_bands, 1))
    return A


_build_joint_design_matrix_higher_impl = (
    _build_joint_design_matrix_higher_numba if NUMBA_AVAILABLE else _build_joint_design_matrix_higher_numpy
)


def build_joint_design_matrix_higher(
    phi: NDArray[np.floating],
    n_bands: int,
    harmonic_orders: NDArray[np.integer],
) -> NDArray[np.floating]:
    """
    Build the shared-validity higher-order joint design matrix.

    Used by the ``simultaneous_in_loop`` and ``simultaneous_original``
    higher-harmonics modes (Section 6 of plan-2026-04-29-multiband-feasibility.md).

    Parameters
    ----------
    phi : ndarray, shape (N,)
        Shared sample angles.
    n_bands : int
        Number of bands ``B``.
    harmonic_orders : ndarray of int
        Higher-order harmonic orders to include (e.g. ``[3, 4]``). All
        entries must be >= 3 (the geometric harmonics 1, 2 are always
        present in the trailing four columns).

    Returns
    -------
    ndarray, shape (B*N, B + 4 + 2*L)
        Column order: per-band indicators, then shared (A1, B1, A2, B2),
        then shared (A_n, B_n) per order.
    """
    if phi.size == 0:
        raise ValueError("phi array cannot be empty")
    if n_bands < 1:
        raise ValueError(f"n_bands must be >= 1, got {n_bands}")
    orders_i64 = np.ascontiguousarray(harmonic_orders, dtype=np.int64)
    return _build_joint_design_matrix_higher_impl(phi, n_bands, orders_i64)


@njit(cache=True)
def _build_joint_design_matrix_jagged_higher_numba(
    phi_concat: NDArray[np.float64],
    band_offsets: NDArray[np.int64],
    n_per_band: NDArray[np.int64],
    n_bands: int,
    orders: NDArray[np.int64],
    normalize: bool,
) -> NDArray[np.float64]:
    """Numba kernel for the loose-validity higher-order jagged design matrix.

    Combines :func:`_build_joint_design_matrix_jagged_numba` (jagged per-band
    blocks) with the higher-order column extension. Required for the
    ``simultaneous_*`` mode × ``loose_validity=True`` combination
    (Section 6.6).
    """
    n_total = int(phi_concat.shape[0])
    L = int(orders.shape[0])
    n_cols = n_bands + 4 + 2 * L
    A = np.zeros((n_total, n_cols), dtype=np.float64)
    for b in range(n_bands):
        n_b = int(n_per_band[b])
        if n_b == 0:
            continue
        offset = int(band_offsets[b])
        if normalize:
            scale = np.sqrt(1.0 / n_b)
        else:
            scale = 1.0
        for i in range(n_b):
            row = offset + i
            p = phi_concat[row]
            A[row, b] = scale
            A[row, n_bands + 0] = scale * np.sin(p)
            A[row, n_bands + 1] = scale * np.cos(p)
            A[row, n_bands + 2] = scale * np.sin(2.0 * p)
            A[row, n_bands + 3] = scale * np.cos(2.0 * p)
            for j in range(L):
                n_order = orders[j]
                A[row, n_bands + 4 + 2 * j] = scale * np.sin(n_order * p)
                A[row, n_bands + 4 + 2 * j + 1] = scale * np.cos(n_order * p)
    return A


def _build_joint_design_matrix_jagged_higher_numpy(
    phi_concat: NDArray[np.float64],
    band_offsets: NDArray[np.int64],
    n_per_band: NDArray[np.int64],
    n_bands: int,
    orders: NDArray[np.int64],
    normalize: bool,
) -> NDArray[np.float64]:
    """NumPy fallback for the loose-validity higher-order jagged builder."""
    n_total = int(phi_concat.shape[0])
    L = int(orders.shape[0])
    n_cols = n_bands + 4 + 2 * L
    A = np.zeros((n_total, n_cols), dtype=np.float64)
    for b in range(n_bands):
        n_b = int(n_per_band[b])
        if n_b == 0:
            continue
        offset = int(band_offsets[b])
        scale = float(np.sqrt(1.0 / n_b)) if normalize else 1.0
        rng = slice(offset, offset + n_b)
        p = phi_concat[rng]
        A[rng, b] = scale
        A[rng, n_bands + 0] = scale * np.sin(p)
        A[rng, n_bands + 1] = scale * np.cos(p)
        A[rng, n_bands + 2] = scale * np.sin(2.0 * p)
        A[rng, n_bands + 3] = scale * np.cos(2.0 * p)
        for j in range(L):
            n_order = int(orders[j])
            A[rng, n_bands + 4 + 2 * j] = scale * np.sin(n_order * p)
            A[rng, n_bands + 4 + 2 * j + 1] = scale * np.cos(n_order * p)
    return A


_build_joint_design_matrix_jagged_higher_impl = (
    _build_joint_design_matrix_jagged_higher_numba
    if NUMBA_AVAILABLE
    else _build_joint_design_matrix_jagged_higher_numpy
)


def build_joint_design_matrix_jagged_higher(
    phi_per_band,
    n_bands: int,
    harmonic_orders: NDArray[np.integer],
    normalize: bool = False,
) -> NDArray[np.floating]:
    """Loose-validity higher-order jagged joint design matrix.

    Same per-band offsets / concatenation strategy as
    :func:`build_joint_design_matrix_jagged`, with ``2*L`` extra
    higher-order columns shared across bands.
    """
    if n_bands < 1:
        raise ValueError(f"n_bands must be >= 1, got {n_bands}")
    if len(phi_per_band) != n_bands:
        raise ValueError(f"len(phi_per_band) ({len(phi_per_band)}) must equal n_bands ({n_bands})")
    orders_i64 = np.ascontiguousarray(harmonic_orders, dtype=np.int64)
    L = int(orders_i64.shape[0])
    n_per_band = np.array([int(p.size) for p in phi_per_band], dtype=np.int64)
    band_offsets = np.empty(n_bands, dtype=np.int64)
    band_offsets[0] = 0
    if n_bands > 1:
        band_offsets[1:] = np.cumsum(n_per_band)[:-1]
    if int(n_per_band.sum()) == 0:
        return np.zeros((0, n_bands + 4 + 2 * L), dtype=np.float64)
    phi_concat = np.concatenate([np.asarray(p, dtype=np.float64) for p in phi_per_band])
    return _build_joint_design_matrix_jagged_higher_impl(
        phi_concat,
        band_offsets,
        n_per_band,
        n_bands,
        orders_i64,
        normalize,
    )


def build_joint_design_matrix_jagged(
    phi_per_band,
    n_bands: int,
    normalize: bool = False,
) -> NDArray[np.floating]:
    """
    Build the loose-validity jagged joint design matrix.

    Used by the D9 backport when ``IsosterConfigMB.loose_validity=True``
    and per-band kept-sample counts ``N_b`` differ. Each band b
    contributes ``N_b`` rows; the per-band intercept column for band b
    is 1 on those rows and 0 elsewhere; the shared geometric block
    uses each band's own angle array.

    The hot-loop kernel is numba-accelerated (with a NumPy fallback
    when numba is unavailable). The Python-level wrapper concatenates
    the jagged ``phi_per_band`` list into a single 1-D array with
    per-band offsets so the kernel does not have to handle Python
    lists of variable-length arrays.

    Parameters
    ----------
    phi_per_band : list of ndarray, length B
        Each entry is band b's surviving-angle array of length ``N_b``.
        Empty arrays are allowed (band contributes zero rows).
    n_bands : int
        Number of bands ``B`` (must equal ``len(phi_per_band)``).
    normalize : bool, default False
        When True, row-scale each band's block by ``√(1/N_b)`` so the
        band's total contribution to ``A^T A`` equals 1 regardless of
        ``N_b``. Implements the ``per_band_count`` mode of the
        ``loose_validity_band_normalization`` knob (Q7-(b)).
        When False, rows are unscaled and bands with more samples
        dominate the joint solve in proportion to ``N_b``.

    Returns
    -------
    ndarray
        Shape ``(Σ N_b, B + 4)``. Column order matches
        :func:`build_joint_design_matrix`:
        ``[I_0, I_1, ..., I_{B-1}, A1, B1, A2, B2]``.

    Raises
    ------
    ValueError
        If ``len(phi_per_band) != n_bands`` or ``n_bands < 1``.
    """
    if n_bands < 1:
        raise ValueError(f"n_bands must be >= 1, got {n_bands}")
    if len(phi_per_band) != n_bands:
        raise ValueError(f"len(phi_per_band) ({len(phi_per_band)}) must equal n_bands ({n_bands})")

    n_per_band = np.array([int(p.size) for p in phi_per_band], dtype=np.int64)
    band_offsets = np.empty(n_bands, dtype=np.int64)
    band_offsets[0] = 0
    if n_bands > 1:
        band_offsets[1:] = np.cumsum(n_per_band)[:-1]
    if int(n_per_band.sum()) == 0:
        # All bands empty — return a zero-row matrix of correct width.
        return np.zeros((0, n_bands + 4), dtype=np.float64)
    phi_concat = np.concatenate([np.asarray(p, dtype=np.float64) for p in phi_per_band])
    return _build_joint_design_matrix_jagged_impl(
        phi_concat,
        band_offsets,
        n_per_band,
        n_bands,
        normalize,
    )


stamp_all_sources(globals())
