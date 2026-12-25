"""
Multi-band ellipse sampler for the joint isoster fitter.

Wraps :func:`scipy.ndimage.map_coordinates` so a single ellipse path is
computed once per geometry and then sampled across all bands in one
vectorized call. The shared-validity rule is enforced: a sample index is
kept only if every band passes mask, NaN, and (when WLS) variance
checks. This guarantees that the joint design matrix has the same
sample count `N` per band, which the joint solver requires.

See ``docs/agent/plan-2026-04-29-multiband-feasibility.md`` decisions
D6/D7/D9 for the validity rule and D19 for the vectorization choice.
"""

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_cdt, map_coordinates

from .._shared import _prepare_mask_float
from ..numba_kernels import compute_ellipse_coords
from ..sampling import fill_non_finite_pixels, spline_coefficients
from .numba_kernels_mb import (
    bilinear_sample_stack,
    cubic_sample_stack,
    read_ring_stack,
    read_ring_stack_loose,
)


# Multi-band counterpart of ``isoster.sampling.IsophoteData``.
#
# Two layouts coexist on this struct:
#
# - Shared-validity layout (default): a single 2-D ``(B, N_valid)``
#   ``intens`` array and matching ``variances``, plus shared 1-D
#   ``angles`` / ``phi`` / ``radii`` of length ``N_valid``. Every band
#   contributes to the same N samples by construction, so the joint
#   design matrix is rectangular and the numba kernel applies.
#   ``intens_per_band`` / ``phi_per_band`` are ``None`` and
#   ``n_valid_per_band[b] == valid_count`` for every ``b``.
#
# - Loose-validity layout (D9 backport, ``loose_validity=True``):
#   per-band arrays differ in length. ``intens_per_band`` /
#   ``variances_per_band`` / ``phi_per_band`` are jagged lists of
#   length ``B``. The legacy 2-D ``intens`` / ``variances`` /
#   ``angles`` / ``phi`` fields are filled with the *intersection*
#   subset (samples kept by every band) so callers that only need
#   shared-grid statistics still get a usable view; callers that want
#   the full per-band kept set must use the ``_per_band`` lists.
#   ``n_valid_per_band[b]`` reports each band's actual surviving count.
@dataclass(slots=True)
class MultiIsophoteData:
    """Container for one ellipse's multi-band sampled intensities.

    Slotted dataclass instead of a namedtuple — the per-isophote
    construction cost is in the hot path (called once per fit
    iteration, B=5 / ~20 iterations / 73 isophotes ≈ 1500 times per
    fit) and the slotted layout shaves ~40% off the construction
    overhead vs a namedtuple with 11 fields by avoiding the dict-based
    attribute storage and the tuple's per-field copy. Field order and
    names match the previous namedtuple so existing accessors are
    unchanged.
    """

    # Always populated.
    angles: np.ndarray  # shape (N_intersect,) under loose; (N_valid,) shared
    phi: np.ndarray  # shape (N_intersect,) / (N_valid,) — see angles
    intens: np.ndarray  # shape (B, N_intersect/N_valid) — intersection view
    radii: np.ndarray  # shape matching angles
    variances: Optional[np.ndarray]  # same shape as intens, or None
    n_samples: int  # total samples on the ellipse path before filtering
    valid_count: int  # len(angles); intersection count under loose
    n_valid_per_band: np.ndarray  # shape (B,); per-band surviving counts

    # Loose-validity-only fields. ``None`` under shared validity so
    # callers can branch on ``intens_per_band is None`` to detect the
    # mode.
    intens_per_band: Optional[List[np.ndarray]] = field(default=None)
    phi_per_band: Optional[List[np.ndarray]] = field(default=None)
    variances_per_band: Optional[List[np.ndarray]] = field(default=None)


def prepare_sampling_stack(
    image_stack: NDArray[np.float64], interpolation: str = "bilinear"
) -> Tuple[NDArray[np.float64], int]:
    """Return ``(sampling_stack, interpolation_order)`` for the ring reads.

    Multi-band counterpart of :func:`isoster.sampling.prepare_sampling_image`.
    For ``"cubic"`` every band is converted once into cubic B-spline
    coefficients, the only O(pixels) step
    (:func:`isoster.sampling.spline_coefficients`), and each later ring read is one :func:`cubic_sample_stack` call.
    Non-finite pixels are replaced by their nearest finite neighbour before
    filtering (:func:`isoster.sampling.fill_non_finite_pixels`) so they cannot poison the
    coefficients; the kernel still returns NaN for any sample whose bilinear
    footprint touches one, so such pixels are excluded exactly as they are
    under bilinear reads.
    """
    if interpolation == "bilinear":
        return image_stack, 1
    if interpolation != "cubic":
        raise ValueError(f"Unknown sampling interpolation: {interpolation!r}")
    non_finite = ~np.isfinite(image_stack)
    if non_finite.any() and (non_finite == non_finite[0]).all():
        # One pattern of bad pixels in every band (one mask, since masked pixels are
        # NaN): one nearest-pixel search instead of one per band, same values.
        nearest = distance_transform_cdt(non_finite[0], metric="taxicab", return_distances=False, return_indices=True)
        filled = image_stack[:, nearest[0], nearest[1]]
    else:
        filled = [fill_non_finite_pixels(band) for band in image_stack]
    return np.stack([spline_coefficients(band) for band in filled], axis=0), 3


def ring_sampling_stack(
    config,
    sma: float,
    image_stack: NDArray[np.float64],
    sampling_stack: NDArray[np.float64],
    interpolation_order: int,
) -> Tuple[NDArray[np.float64], int]:
    """Apply the inner and outer bilinear fallbacks of a cubic read to one ring.

    Mirrors the rule in :func:`isoster.fitting.fit_isophote`: rings below
    ``sampling_cubic_min_sma`` or above a non-zero ``sampling_cubic_max_sma``
    read the raw stack bilinearly; every other ring keeps the prepared kernel.
    """
    falls_back = sma < config.sampling_cubic_min_sma or 0 < config.sampling_cubic_max_sma < sma
    if interpolation_order != 1 and falls_back:
        return image_stack, 1
    return sampling_stack, interpolation_order


def _is_plain_float_mask(mask: NDArray) -> bool:
    """True for a writable C-contiguous float64 array: the one mask type the compiled routines take."""
    return mask.dtype == np.float64 and mask.flags.c_contiguous and mask.flags.writeable


def compiled_read_arguments(
    image_stack: NDArray[np.float64],
    masks_resolved: List[Optional[NDArray[np.float64]]],
    var_stack: Optional[NDArray[np.float64]],
    sampling_stack: Optional[NDArray[np.float64]],
    interpolation_order: int,
):
    """Leading arguments of the compiled ring kernels for these inputs, or ``None``.

    ``read_ring_stack``, ``joint_ring_iteration`` and ``ring_statistics`` take
    the same seven leading arguments: the array to read (spline coefficients
    for a cubic read, pixels otherwise), the pixels, the order, a tuple of
    masks and how many of them to apply, the variances and whether to use
    them. Under shared validity a sample is dropped when any band's mask flags
    it, so the masks are passed as the distinct arrays of ``masks_resolved``
    (one, when all bands share a mask). ``None`` is returned when numba is
    missing or a mask is not a writable C-contiguous float64 array; the caller
    then uses the separate calls. (The compiled routines index the tuple of
    masks, which needs arrays of one numba type, and a read-only array is
    another type than a writable one.)
    """
    if read_ring_stack is None:
        return None
    distinct: List[NDArray[np.float64]] = []
    for mask_b in masks_resolved:
        if mask_b is None or any(mask_b is seen for seen in distinct):
            continue
        if not _is_plain_float_mask(mask_b):
            return None
        distinct.append(mask_b)
    cubic = interpolation_order == 3
    return (
        sampling_stack if cubic else image_stack,
        image_stack,
        3 if cubic else 1,
        tuple(distinct) if distinct else (np.zeros((1, 1), dtype=np.float64),),
        len(distinct),
        var_stack if var_stack is not None else image_stack,
        var_stack is not None,
    )


def compiled_loose_read_arguments(
    image_stack: NDArray[np.float64],
    masks_resolved: List[Optional[NDArray[np.float64]]],
    var_stack: Optional[NDArray[np.float64]],
    sampling_stack: Optional[NDArray[np.float64]],
    interpolation_order: int,
):
    """Leading arguments of the compiled loose-validity ring kernels for these inputs, or ``None``.

    ``read_ring_stack_loose``, ``loose_ring_samples`` and ``ring_statistics_loose``
    take the same seven leading arguments as the shared-validity kernels (see
    :func:`compiled_read_arguments`), except that the masks are one per band: a
    tuple of ``B`` arrays and ``B`` flags, where a band without a mask carries a
    placeholder of the masks' own type and False. ``None`` when numba is missing or
    a mask is not a writable C-contiguous float64 array; the caller then uses the
    separate calls.
    """
    if read_ring_stack_loose is None or not all(m is None or _is_plain_float_mask(m) for m in masks_resolved):
        return None
    cubic = interpolation_order == 3
    placeholder = next((m for m in masks_resolved if m is not None), None)
    if placeholder is None:
        placeholder = np.zeros((1, 1), dtype=np.float64)
    return (
        sampling_stack if cubic else image_stack,
        image_stack,
        3 if cubic else 1,
        tuple(m if m is not None else placeholder for m in masks_resolved),
        np.array([m is not None for m in masks_resolved]),
        var_stack if var_stack is not None else image_stack,
        var_stack is not None,
    )


def _stack_images(images: Sequence[NDArray[np.floating]]) -> NDArray[np.float64]:
    """Validate and stack a list of B same-shape images into ``(B, H, W)`` float64."""
    if len(images) == 0:
        raise ValueError("images list cannot be empty")
    h, w = images[0].shape
    for i, im in enumerate(images):
        if im.shape != (h, w):
            raise ValueError(f"images[{i}] has shape {im.shape}, expected {(h, w)} (must match images[0])")
    # Cast to float64 so map_coordinates does not silently truncate.
    stack = np.stack([np.ascontiguousarray(im, dtype=np.float64) for im in images], axis=0)
    # The reads test only for NaN, so an infinite pixel becomes NaN here and is
    # dropped exactly like one (fit_image_multiband has done this already; a
    # direct caller of the samplers may not have). np.stack made a copy.
    infinite = np.isinf(stack)
    if infinite.any():
        stack[infinite] = np.nan
    return stack


def _resolve_masks(
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    n_bands: int,
    h: int,
    w: int,
) -> List[Optional[NDArray[np.float64]]]:
    """
    Normalize masks input into a list of length B.

    Accepts: ``None`` (no masks), a single ``(H, W)`` boolean ndarray
    (broadcast to all bands), or a list of length ``B`` of ndarrays or
    Nones (per-band, where None means "no bad pixels in that band").

    Each returned mask is converted to ``float64`` (1.0 = bad, 0.0 = good)
    so it can be sampled by map_coordinates with ``order=0`` and the
    cval=1.0 (off-image = bad) convention. ``None`` entries remain
    ``None`` so the sampler can skip the call.
    """
    if masks is None:
        return [None] * n_bands

    if isinstance(masks, np.ndarray):
        if masks.shape != (h, w):
            raise ValueError(f"masks ndarray shape {masks.shape} does not match images shape {(h, w)}")
        return [_prepare_mask_float(masks)] * n_bands

    if not hasattr(masks, "__len__") or len(masks) != n_bands:
        raise ValueError(
            f"masks list length must equal n_bands ({n_bands}); got "
            f"{len(masks) if hasattr(masks, '__len__') else type(masks).__name__}"
        )

    out: List[Optional[NDArray[np.float64]]] = []
    for i, m in enumerate(masks):
        if m is None:
            out.append(None)
            continue
        if not isinstance(m, np.ndarray):
            raise TypeError(f"masks[{i}] must be a numpy ndarray or None, got {type(m).__name__}")
        if m.shape != (h, w):
            raise ValueError(f"masks[{i}] shape {m.shape} does not match images shape {(h, w)}")
        out.append(_prepare_mask_float(m))
    return out


def _mark_invalid_variance(
    v: NDArray[np.floating], label: str, mask: Optional[NDArray[np.float64]] = None
) -> NDArray[np.float64]:
    """Mark unusable variance entries NaN so their samples are dropped.

    Entries under ``mask`` (the band's mask, 1.6.0) are marked NaN without being
    checked or counted: no sample reads them, since every sample whose footprint
    touches the mask is dropped.

    An entry that is not finite, or not strictly positive, carries no usable
    information about the noise. Marking it NaN makes bilinear interpolation
    propagate the flag to every sample that touches it, and the sampler's
    validity rule then drops those samples, so a ring statistic and its
    uncertainty always describe one identical sample set.

    This retires the earlier sentinel scheme (non-finite → ``1e30``,
    non-positive → ``1e-30``). Both substitutions left the flagged pixel in
    the ring while distorting its weight. ``1e30`` is finite and strictly
    positive, so the validity rule kept it despite the comment claiming
    otherwise; ``1e-30`` gave a single pixel near-infinite weight and
    collapsed every inverse-variance-weighted error by fourteen orders of
    magnitude. Mirrors :func:`isoster.driver.fit_image`; see
    ``docs/04-architecture.md``, section "Invalid-variance policy".
    """
    arr = np.asarray(v, dtype=np.float64)
    hidden = None if mask is None else mask != 0
    unmasked = True if hidden is None else ~hidden
    non_finite = ~np.isfinite(arr) & unmasked
    non_positive = np.isfinite(arr) & (arr <= 0.0) & unmasked
    n_non_finite = int(non_finite.sum())
    n_non_positive = int(non_positive.sum())
    if not (n_non_finite or n_non_positive or (hidden is not None and hidden.any())):
        return arr
    out = arr.copy()
    if n_non_finite:
        warnings.warn(
            f"{label}: contains {n_non_finite} non-finite value(s) (NaN or infinite); "
            f"the affected samples are excluded from both the ring statistics and "
            f"their uncertainties.",
            RuntimeWarning,
            stacklevel=3,
        )
    if n_non_positive:
        warnings.warn(
            f"{label}: contains {n_non_positive} non-positive value(s); a variance of "
            f"zero or below is not physical, so the affected samples are excluded from "
            f"both the ring statistics and their uncertainties. Mask these pixels "
            f"explicitly if the exclusion is intended.",
            RuntimeWarning,
            stacklevel=3,
        )
    out[non_finite | non_positive] = np.nan
    if hidden is not None:
        out[hidden] = np.nan
    return out


def _resolve_variance_maps(
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]],
    n_bands: int,
    h: int,
    w: int,
    masks_resolved: Optional[List[Optional[NDArray[np.float64]]]] = None,
) -> Optional[List[NDArray[np.float64]]]:
    """
    Normalize variance_maps input into a list of length B (or None).

    All-or-nothing per decision D7: either every band has a map (full
    WLS) or none do (full OLS). ``None`` values inside a list are
    rejected even if the list has the right length.

    Entries that are non-finite or non-positive are marked NaN; a single
    warning is emitted per band and category that needed marking. Because
    every entry point that accepts a raw map routes through this function,
    the stacks handed to the sampler are always pre-marked, and NaN
    propagates through interpolation on its own.

    With ``masks_resolved`` (1.6.0), the entries under each band's mask are marked
    NaN without a warning (:func:`_mark_invalid_variance`): no read uses them.

    Returns ``None`` when the user passed ``None`` (OLS mode signal).
    Otherwise returns a list of B ``(H, W)`` float64 arrays.
    """
    if variance_maps is None:
        return None
    if masks_resolved is None:
        masks_resolved = [None] * n_bands

    if isinstance(variance_maps, np.ndarray):
        if variance_maps.shape != (h, w):
            raise ValueError(f"variance_maps ndarray shape {variance_maps.shape} does not match images shape {(h, w)}")
        if all(mask_b is masks_resolved[0] for mask_b in masks_resolved):
            v_f = _mark_invalid_variance(variance_maps, "variance_maps (broadcast)", masks_resolved[0])
            return [v_f] * n_bands
        # One map for bands with different masks: one marked copy per band.
        return [_mark_invalid_variance(variance_maps, "variance_maps (broadcast)", mask_b) for mask_b in masks_resolved]

    if len(variance_maps) != n_bands:
        raise ValueError(f"variance_maps list length must equal n_bands ({n_bands}); got {len(variance_maps)}")

    out: List[NDArray[np.float64]] = []
    for i, v in enumerate(variance_maps):
        if v is None:
            raise ValueError(
                f"variance_maps[{i}] is None: variance maps are all-or-nothing. "
                "Pass variance_maps=None for full OLS, or provide a map for every "
                "band."
            )
        if not isinstance(v, np.ndarray):
            raise TypeError(f"variance_maps[{i}] must be a numpy ndarray, got {type(v).__name__}")
        if v.shape != (h, w):
            raise ValueError(f"variance_maps[{i}] shape {v.shape} does not match images shape {(h, w)}")
        out.append(_mark_invalid_variance(v, f"variance_maps[{i}]", masks_resolved[i]))
    return out


def _sample_along_ellipse(
    image_stack: NDArray[np.float64],
    masks_resolved: List[Optional[NDArray[np.float64]]],
    var_stack: Optional[NDArray[np.float64]],
    x0: float,
    y0: float,
    sma: float,
    eps: float,
    pa: float,
    use_eccentric_anomaly: bool,
    *,
    loose_validity: bool = False,
    sampling_stack: Optional[NDArray[np.float64]] = None,
    interpolation_order: int = 1,
) -> MultiIsophoteData:
    """Core multi-band sampling kernel.

    ``sampling_stack`` / ``interpolation_order`` come from
    :func:`prepare_sampling_stack`: order 3 reads the spline coefficients in
    ``sampling_stack`` with the cubic kernel, anything else reads
    ``image_stack`` bilinearly. Variance maps are always read bilinearly and
    masks at the nearest pixel. The fit blanks masked pixels first (1.6.0,
    :func:`prepare_inputs`), so there a sample whose 2 x 2 footprint touches
    one is also dropped, as NaN: the single-band rule.

    Two modes coexist (decision D9 + D9 backport):

    - ``loose_validity=False`` (default): a sample is dropped from
      every band if any band fails (mask, NaN, non-positive variance).
      The legacy 2-D ``intens`` and ``variances`` arrays carry the
      shared kept set; the per-band fields fall back to slices of
      that array so callers that always read the per-band lists work
      uniformly.

    - ``loose_validity=True`` (D9 backport): each band keeps its own
      surviving samples. ``intens_per_band`` / ``variances_per_band`` /
      ``phi_per_band`` are jagged length-``B`` lists. The legacy 2-D
      ``intens`` / ``variances`` / ``angles`` / ``phi`` fields hold
      the *intersection* (samples kept by every band) for callers that
      need a shared-grid view; ``valid_count`` is that intersection
      count, while ``n_valid_per_band[b]`` reports each band's own
      surviving count.
    """
    n_bands = image_stack.shape[0]
    n_samples = max(64, int(2.0 * np.pi * sma))

    x_coords, y_coords, psi, phi = compute_ellipse_coords(n_samples, sma, eps, pa, x0, y0, use_eccentric_anomaly)
    angle_full = psi if use_eccentric_anomaly else phi

    # Shared validity: the reads and the bad-sample rule run in one compiled
    # call that returns the arrays of the separate calls below, bit for bit.
    # A mask that is not float64, loose validity and a missing numba keep the
    # separate calls, which are also what the compiled read is tested against.
    compiled = (
        None
        if loose_validity
        else compiled_read_arguments(image_stack, masks_resolved, var_stack, sampling_stack, interpolation_order)
    )
    if compiled is not None:
        angles_kept, phi_kept, intens_kept, var_kept = read_ring_stack(*compiled, y_coords, x_coords, angle_full, phi)
        n_kept = angles_kept.shape[0]
        return MultiIsophoteData(
            angles=angles_kept,
            phi=phi_kept,
            intens=intens_kept,
            radii=np.full(n_kept, sma, dtype=np.float64),
            variances=var_kept if var_stack is not None else None,
            n_samples=n_samples,
            valid_count=n_kept,
            intens_per_band=None,
            phi_per_band=None,
            variances_per_band=None,
            n_valid_per_band=np.full(n_bands, n_kept, dtype=np.int64),
        )

    # Loose validity: the reads and each band's own bad-sample flags in one
    # compiled call. Its usable values are those of the separate calls below,
    # bit for bit. A mask that is not a writable C-contiguous float64 array and
    # a missing numba keep the separate calls.
    loose_read = None
    loose_arguments = (
        compiled_loose_read_arguments(image_stack, masks_resolved, var_stack, sampling_stack, interpolation_order)
        if loose_validity
        else None
    )
    if loose_arguments is not None:
        loose_read = read_ring_stack_loose(*loose_arguments, y_coords, x_coords)

    if loose_read is not None:
        intens_full, var_read, per_band_valid = loose_read
        var_full = var_read if var_stack is not None else None
    else:
        coords = np.vstack([y_coords, x_coords]).astype(np.float64, copy=False)

        # Per-band image (and optional variance) sampling: one numba-JIT
        # call per stack instead of B per-band scipy calls. Cuts the
        # fixed-cost overhead (Python entry + dtype validation + output
        # alloc) which dominates over the actual interpolation work for
        # small N. Falls back to per-band scipy when numba is unavailable.
        intens_full = np.empty((n_bands, n_samples), dtype=np.float64)
        if interpolation_order == 3:
            cubic_sample_stack(sampling_stack, image_stack, y_coords, x_coords, intens_full)
        else:
            bilinear_sample_stack(image_stack, y_coords, x_coords, intens_full)

        var_full: Optional[NDArray[np.float64]] = None
        if var_stack is not None:
            var_full = np.empty((n_bands, n_samples), dtype=np.float64)
            bilinear_sample_stack(var_stack, y_coords, x_coords, var_full)

        # When the user passed a single mask via the broadcast convenience
        # path, ``_resolve_masks`` populates every entry of
        # ``masks_resolved`` with the *same* ndarray.  Calling
        # ``map_coordinates`` once and reusing the sampled values across
        # all bands trims B-1 expensive scipy calls per sampler
        # invocation; on B=5 with ~75 isophotes that recovers ~25% of the
        # multi-band sampler runtime.
        mask_cache: dict[int, NDArray[np.float64]] = {}

        def _sample_mask(m_b: NDArray[np.float64]) -> NDArray[np.float64]:
            key = id(m_b)
            cached = mask_cache.get(key)
            if cached is None:
                cached = map_coordinates(m_b, coords, order=0, mode="constant", cval=1.0)
                mask_cache[key] = cached
            return cached

        if not loose_validity:
            # Shared-validity fast path: a single ``(N,)`` valid mask
            # accumulated band-by-band.  Avoids allocating a ``(B, N)``
            # per-band-valid matrix; matches the Stage-1 baseline performance.
            valid = np.ones(n_samples, dtype=bool)
            for b in range(n_bands):
                valid &= ~np.isnan(intens_full[b])
                m_b = masks_resolved[b]
                if m_b is not None:
                    valid &= _sample_mask(m_b) < 0.5
            if var_full is not None:
                for b in range(n_bands):
                    valid &= np.isfinite(var_full[b]) & (var_full[b] > 0.0)
            n_valid_intersect = int(np.sum(valid))
            intens_intersect = intens_full[:, valid]
            var_intersect: Optional[NDArray[np.float64]] = var_full[:, valid] if var_full is not None else None
            angles_intersect = angle_full[valid]
            phi_intersect = phi[valid]
            n_valid_per_band = np.full(n_bands, n_valid_intersect, dtype=np.int64)
            return MultiIsophoteData(
                angles=angles_intersect,
                phi=phi_intersect,
                intens=intens_intersect,
                radii=np.full(n_valid_intersect, sma, dtype=np.float64),
                variances=var_intersect,
                n_samples=n_samples,
                valid_count=n_valid_intersect,
                intens_per_band=None,
                phi_per_band=None,
                variances_per_band=None,
                n_valid_per_band=n_valid_per_band,
            )

        # Loose-validity layout: per-band validity masks so the fitter can
        # keep each band's own surviving samples instead of the AND.
        per_band_valid = np.ones((n_bands, n_samples), dtype=bool)
        for b in range(n_bands):
            per_band_valid[b] &= ~np.isnan(intens_full[b])
            m_b = masks_resolved[b]
            if m_b is not None:
                per_band_valid[b] &= _sample_mask(m_b) < 0.5
            if var_full is not None:
                per_band_valid[b] &= np.isfinite(var_full[b]) & (var_full[b] > 0.0)

    valid_intersect = np.all(per_band_valid, axis=0)
    n_valid_intersect = int(np.sum(valid_intersect))
    n_valid_per_band = per_band_valid.sum(axis=1).astype(np.int64)
    intens_intersect = intens_full[:, valid_intersect]
    var_intersect = var_full[:, valid_intersect] if var_full is not None else None
    angles_intersect = angle_full[valid_intersect]
    phi_intersect = phi[valid_intersect]

    intens_per_band: List[NDArray[np.float64]] = [intens_full[b, per_band_valid[b]] for b in range(n_bands)]
    phi_per_band: List[NDArray[np.float64]] = [angle_full[per_band_valid[b]] for b in range(n_bands)]
    variances_per_band: Optional[List[NDArray[np.float64]]] = (
        [var_full[b, per_band_valid[b]] for b in range(n_bands)] if var_full is not None else None
    )

    return MultiIsophoteData(
        angles=angles_intersect,
        phi=phi_intersect,
        intens=intens_intersect,
        radii=np.full(n_valid_intersect, sma, dtype=np.float64),
        variances=var_intersect,
        n_samples=n_samples,
        valid_count=n_valid_intersect,
        intens_per_band=intens_per_band,
        phi_per_band=phi_per_band,
        variances_per_band=variances_per_band,
        n_valid_per_band=n_valid_per_band,
    )


def extract_isophote_data_multi_prepared(
    image_stack: NDArray[np.float64],
    masks_resolved: List[Optional[NDArray[np.float64]]],
    var_stack: Optional[NDArray[np.float64]],
    x0: float,
    y0: float,
    sma: float,
    eps: float,
    pa: float,
    use_eccentric_anomaly: bool = False,
    *,
    loose_validity: bool = False,
    sampling_stack: Optional[NDArray[np.float64]] = None,
    interpolation_order: int = 1,
) -> MultiIsophoteData:
    """
    Fast-path multi-band sampler for callers that pre-resolved the inputs.

    ``sampling_stack`` and ``interpolation_order`` select the ring-read kernel
    (see :func:`prepare_sampling_stack`); the default reads bilinearly.

    The driver layer hits this function once per isophote-fit iteration
    (and twice per gradient call), so the per-call cost dominates the
    total fit time. Pre-resolving the (B, H, W) image stack, the per-
    band float64 mask list, and the (B, H, W) variance stack once at
    the driver level avoids repeated ``np.stack`` and ``astype`` calls
    in every iteration. Decision D19 (performance budget).

    Parameters mirror :func:`extract_isophote_data_multi` except that
    the inputs are already in the canonical layout the sampler uses
    internally:

    - ``image_stack``: ``(B, H, W)`` float64.
    - ``masks_resolved``: list of length ``B``, each entry either a
      ``(H, W)`` float64 array (1.0 = bad, 0.0 = good) or ``None``.
    - ``var_stack``: ``(B, H, W)`` float64 or ``None``.
    - ``loose_validity``: D9 backport; when True the sampler also
      returns per-band jagged arrays so the fitter can keep each
      band's own surviving samples instead of the cross-band AND.
    """
    return _sample_along_ellipse(
        image_stack,
        masks_resolved,
        var_stack,
        x0,
        y0,
        sma,
        eps,
        pa,
        use_eccentric_anomaly,
        loose_validity=loose_validity,
        sampling_stack=sampling_stack,
        interpolation_order=interpolation_order,
    )


def prepare_inputs(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]],
) -> Tuple[
    NDArray[np.float64],
    List[Optional[NDArray[np.float64]]],
    Optional[NDArray[np.float64]],
]:
    """
    One-shot input resolver for the driver/fitting hot path.

    Returns ``(image_stack, masks_resolved, var_stack)`` ready for
    repeated use by :func:`extract_isophote_data_multi_prepared`. The
    expensive astype/stack operations happen here exactly once.
    """
    image_stack = _stack_images(images)
    n_bands, h, w = image_stack.shape
    masks_resolved = _resolve_masks(masks, n_bands, h, w)
    # The values under a band's mask enter no read (1.6.0): a masked pixel becomes
    # a NaN pixel (see isoster._shared._blank_masked_pixels). image_stack is a copy.
    for band_index, mask_b in enumerate(masks_resolved):
        if mask_b is not None:
            image_stack[band_index][mask_b != 0] = np.nan
    var_list = _resolve_variance_maps(variance_maps, n_bands, h, w, masks_resolved)
    var_stack: Optional[NDArray[np.float64]] = None
    if var_list is not None:
        var_stack = np.stack(var_list, axis=0)
    return image_stack, masks_resolved, var_stack


def extract_isophote_data_multi(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    x0: float,
    y0: float,
    sma: float,
    eps: float,
    pa: float,
    use_eccentric_anomaly: bool = False,
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]] = None,
    *,
    loose_validity: bool = False,
) -> MultiIsophoteData:
    """
    Extract per-band intensities along a shared elliptical path.

    Parameters
    ----------
    images : sequence of ndarray
        ``B`` aligned same-shape ``(H, W)`` images. The 0th sequence
        index is the band index used by the joint design matrix.
    masks : None | ndarray | sequence of (ndarray|None)
        Bad-pixel mask. ``None`` = no masking on any band. A single
        ``(H, W)`` boolean ndarray broadcasts to all bands. A sequence
        of length ``B`` allows per-band masks; ``None`` per band means
        "no bad pixels in that band".
    x0, y0 : float
        Ellipse center coordinates.
    sma : float
        Semi-major axis length.
    eps : float
        Ellipticity (1 - b/a).
    pa : float
        Position angle in radians.
    use_eccentric_anomaly : bool, default False
        Sample uniformly in eccentric anomaly (Ciambur 2015) when True.
    variance_maps : None | ndarray | sequence of ndarray
        Per-pixel variance. All-or-nothing per band.

    Returns
    -------
    MultiIsophoteData
        Slotted dataclass with shared ``angles, phi, radii`` and per-band
        ``intens, variances`` (each shape ``(B, N_valid)``). ``variances``
        is ``None`` when ``variance_maps`` is ``None``.

    Notes
    -----
    Shared-validity rule (decision D9): a sample is kept iff *every*
    band's mask, NaN, and (in WLS mode) finite-variance checks pass at
    that location. Off-image samples (``map_coordinates`` returning
    ``cval=NaN``) are dropped from all bands.
    """
    image_stack = _stack_images(images)  # (B, H, W) float64 by construction
    n_bands, h, w = image_stack.shape

    masks_list = _resolve_masks(masks, n_bands, h, w)
    var_list = _resolve_variance_maps(variance_maps, n_bands, h, w)
    var_stack: Optional[NDArray[np.float64]] = np.stack(var_list, axis=0) if var_list is not None else None
    return _sample_along_ellipse(
        image_stack,
        masks_list,
        var_stack,
        x0,
        y0,
        sma,
        eps,
        pa,
        use_eccentric_anomaly,
        loose_validity=loose_validity,
    )
