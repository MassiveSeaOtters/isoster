from collections import namedtuple

import numpy as np
from scipy.ndimage import distance_transform_cdt, map_coordinates, spline_filter

# Import numba-accelerated kernels (with numpy fallback)
from .numba_kernels import compute_ellipse_coords, cubic_spline_coefficients, fill_non_finite

# Named tuple for isophote data with clear ψ/φ separation
IsophoteData = namedtuple(
    "IsophoteData",
    [
        "angles",  # ψ (EA mode) or φ (regular mode) - for harmonic fitting
        "phi",  # φ at the sampled locations - retained for aligned bookkeeping
        "intens",  # Intensity values
        "radii",  # Semi-major axis values
        "variances",  # Per-pixel variance values (None when no variance map provided)
    ],
)


def eccentric_anomaly_to_position_angle(eccentric_anomaly, ellipticity):
    """
    Convert eccentric anomaly to position angle for ellipse sampling.

    Reference: B. C. Ciambur 2015 ApJ 810 120, Equation 4 (Modified)

    Standard EA definition: x = a cos ψ, y = b sin ψ
    tan φ = (b/a) tan ψ = (1-ε) tan ψ

    NOTE: Ciambur (2015) uses ψ = -arctan(...), which makes ψ run opposite to φ.
    We use the standard definition here to ensure ψ and φ align (rotate in same direction).
    This allows us to use standard Jedrzejewski (1987) geometry updates which expect
    harmonics to index angle in the standard counter-clockwise direction.

    Args:
        eccentric_anomaly (np.ndarray): ψ values, uniformly sampled in [0, 2π)
        ellipticity (float): ε = 1 - b/a, where b is semi-minor axis, a is semi-major axis

    Returns:
        np.ndarray: φ values (position angles) for coordinate calculation
    """
    # Standard: tan(φ) = (1 - ε) * tan(ψ)
    # Use atan2 for proper quadrant handling
    position_angle = np.arctan2((1 - ellipticity) * np.sin(eccentric_anomaly), np.cos(eccentric_anomaly))
    # Ensure result is in [0, 2π)
    position_angle = position_angle % (2 * np.pi)
    return position_angle


def get_elliptical_coordinates(x, y, x0, y0, pa, eps):
    """
    Convert image coordinates (x, y) to elliptical coordinates (sma, psi).

    Parameters
    ----------
    x, y : float or array-like
        Image coordinates.
    x0, y0 : float
        Center of the ellipse.
    pa : float
        Position angle in radians (counter-clockwise from x-axis).
    eps : float
        Ellipticity (1 - b/a).

    Returns
    -------
    sma : float or array-like
        The semi-major axis of the ellipse passing through (x, y).
    psi : float or array-like
        The eccentric anomaly of the point on that ellipse, in radians.
        NOTE: this is the eccentric anomaly (psi), NOT the position angle
        phi used elsewhere in the package; they are related by
        ``tan(phi) = (1 - eps) * tan(psi)``.
    """
    # Shift to center
    dx = x - x0
    dy = y - y0

    # Rotate to align with major axis
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)

    x_rot = dx * cos_pa + dy * sin_pa
    y_rot = -dx * sin_pa + dy * cos_pa

    # Ellipse equation: (x/a)^2 + (y/b)^2 = 1
    # r^2 = x^2 + (y / (1-eps))^2
    sma = np.sqrt(x_rot**2 + (y_rot / (1.0 - eps)) ** 2)
    psi = np.arctan2(y_rot / (1.0 - eps), x_rot)

    return sma, psi


def _bilinear_support_is_valid(variance_map, x, y):
    """Flag samples whose four contributing source pixels are all usable.

    Bilinear interpolation blends a sample from the four pixels surrounding it,
    so a lone unusable pixel can be averaged with positive neighbours into a
    positive result that a value-only check accepts. NaN and infinity propagate
    through the blend on their own, but zero and negative variances do not, so
    the source pixels have to be inspected directly.

    Cost is proportional to the number of samples, not the image size, so this
    stays cheap on large images.

    The footprint must match ``map_coordinates`` exactly, including on the final
    row and column. There, SciPy shifts its interpolation interval to the last
    two cells and gives the penultimate one zero weight -- but zero times NaN is
    still NaN, so that cell propagates and must be inspected too. Clamping the
    lower index to ``axis_length - 2`` reproduces that; clamping each neighbour
    independently would inspect the final cell twice and miss the one before it.
    An axis of length one has no penultimate cell, and both offsets collapse
    onto its single index.

    Samples that fall outside the image are already excluded by the interpolated
    intensity and variance being non-finite, so the index clamping here only has
    to stay in bounds.
    """
    height, width = variance_map.shape
    row0 = np.clip(np.floor(y).astype(np.intp), 0, max(height - 2, 0))
    col0 = np.clip(np.floor(x).astype(np.intp), 0, max(width - 2, 0))

    usable = np.ones(x.shape, dtype=bool)
    for row_offset in (0, 1):
        for col_offset in (0, 1):
            rows = np.minimum(row0 + row_offset, height - 1)
            cols = np.minimum(col0 + col_offset, width - 1)
            neighbour = variance_map[rows, cols]
            usable &= np.isfinite(neighbour) & (neighbour > 0.0)
    return usable


def mask_non_finite_pixels(image, mask, interpolation="bilinear"):
    """Return ``mask`` with the non-finite pixels of ``image`` flagged for a cubic read.

    A bilinear read returns NaN for any sample that touches a non-finite pixel, so
    such pixels exclude themselves. The cubic coefficients are built with those
    pixels filled (see :func:`prepare_sampling_image`), which would read a hole as
    flux; flagging the pixels in the mask, which drops every sample whose 2 x 2
    footprint touches one (:func:`_footprint_touches_mask`), restores the
    exclusion, as a bilinear read and the multi-band cubic read exclude them. ``None`` stays ``None`` when the image is finite.
    """
    if interpolation == "bilinear":
        return mask
    bad = ~np.isfinite(image)
    if not bad.any():
        return mask
    if mask is None:
        return bad
    return np.asarray(mask, dtype=bool) | bad


def prepare_sampling_image(image, interpolation="bilinear"):
    """Return ``(sampling_image, interpolation_order)`` for :func:`extract_isophote_data`.

    For ``"cubic"`` the image is converted once into cubic B-spline coefficients so
    that every later ring sample is one 4 x 4 read of them (in compiled code, or
    ``map_coordinates(order=3, prefilter=False)``); the prefilter is the only
    O(image) step. Non-finite
    pixels would poison the whole coefficient array, so they are replaced first
    (see :func:`fill_non_finite_pixels`) and must be excluded through ``mask`` by
    the caller (:func:`mask_non_finite_pixels`).
    """
    if interpolation == "bilinear":
        return image, 1
    if interpolation != "cubic":
        raise ValueError(f"Unknown sampling interpolation: {interpolation!r}")
    return spline_coefficients(fill_non_finite_pixels(np.asarray(image, dtype=np.float64))), 3


def spline_coefficients(image):
    """Cubic B-spline coefficients of a finite float64 image: ``spline_filter(image, order=3)``.

    Uses the compiled filter when numba is available (the same coefficients to rounding,
    in less than half the time on a large image) and SciPy's otherwise.
    """
    if cubic_spline_coefficients is None:
        return spline_filter(image, order=3)
    return cubic_spline_coefficients(np.ascontiguousarray(image))


def fill_non_finite_pixels(image):
    """Return ``image`` with every non-finite pixel replaced by its nearest finite one.

    "Nearest" is in city-block (taxicab) distance (1.6.0): 5.60 ms against 14.46 ms
    for the Euclidean search on a 667 px image with 7.5 % masked. The two pick a
    different source pixel for 11 % of the hole pixels one pixel deep (ties) and for
    most pixels deeper in, whose weight on a kept sample falls by 3.7 per pixel.

    The spline prefilter is a recursive filter, so whatever sits in a hole leaks into
    the coefficients around it with a weight that falls by a factor 3.7 per pixel.
    Filling a hole with zero biased the rings passing within two or three pixels of
    it (0.15 % on a 10 px hole at 1.7 scale lengths of an exponential galaxy); the
    nearest finite value keeps the coefficients close to the local profile, and the
    hole itself stays out of the rings through the mask. The image is returned as is
    when it is finite.

    With numba a compiled search picks the same pixels as SciPy's, ties included, in a
    fraction of the time, because it visits only the holes.
    """
    if (
        fill_non_finite is not None
        and image.ndim == 2
        and image.dtype == np.float64
        and image.dtype.isnative
        and image.flags.c_contiguous
    ):
        filled, count = fill_non_finite(image)
        if count < image.size:  # with no finite pixel at all, leave the answer to SciPy
            return filled if count else image
    finite = np.isfinite(image)
    if finite.all():
        return image
    nearest = distance_transform_cdt(~finite, metric="taxicab", return_distances=False, return_indices=True)
    return image[tuple(nearest)]


def _footprint_touches_mask(mask, x, y):
    """Return True for every sample whose bilinear footprint holds a masked pixel.

    The footprint is the 2 x 2 pixels a bilinear read blends, laid out as
    ``map_coordinates(order=1)`` lays it out (on the last row or column it
    shifts to the last two cells; see :func:`_bilinear_support_is_valid`). A
    sample is masked when any of them is, which is also how a NaN pixel drops
    the samples around it, in a bilinear read and in the multi-band cubic read.
    Until 1.6.0 only the nearest pixel was tested, so a bilinear sample could
    blend a masked value with up to half its weight. Outside the image the
    returned value is arbitrary (indices are clipped); the caller must reject
    those samples itself, which :func:`extract_isophote_data` does through the
    NaN the image read returns there.

    A boolean mask is used as it is. In any other dtype every non-zero value is
    masked, NaN included: the rule of the command line (``astype(bool)``) and of
    :func:`isoster.driver.fit_image`, which converts such masks to boolean once.
    """
    height, width = mask.shape
    # Truncation equals floor for every coordinate inside the image. The corner is
    # the footprint's top-left pixel; the other three follow at +1, +width, +width+1
    # (an image one pixel wide or high has a smaller footprint: clip mode keeps the
    # indices inside it).
    corner = np.minimum(y.astype(np.intp), max(height - 2, 0)) * width + np.minimum(
        x.astype(np.intp), max(width - 2, 0)
    )
    flat = mask.reshape(-1)

    def masked(index):
        values = flat.take(index, mode="clip")
        return values if values.dtype == np.bool_ else values != 0

    return masked(corner) | masked(corner + 1) | masked(corner + width) | masked(corner + (width + 1))


def ring_sample_count(sma):
    """Number of sample positions on a full ring of semi-major axis ``sma``: max(64, int(2 pi sma))."""
    return max(64, int(2 * np.pi * sma))


def extract_isophote_data(
    image,
    mask,
    x0,
    y0,
    sma,
    eps,
    pa,
    use_eccentric_anomaly=False,
    variance_map=None,
    variance_map_prepared=False,
    interpolation_order=1,
):
    """
    Extract image pixels along an elliptical path using vectorized sampling.

    Path-based sampling in place of photutils' area-based integration (integrator.BILINEAR
    or MEDIAN), via map_coordinates. A default free fit reads its rings inside compiled
    routines instead; this is their reference, and the read of forced photometry,
    eccentric-anomaly sampling and in-loop ISOFIT.

    Per Ciambur (2015), when use_eccentric_anomaly=True, harmonics should be fitted in
    ψ (eccentric anomaly) space, NOT φ (position angle) space.

    Parameters
    ----------
    image : 2D array
        Input image.
    mask : 2D boolean array
        Mask (True = bad pixel).
    x0, y0 : float
        Ellipse center coordinates.
    sma : float
        Semi-major axis length.
    eps : float
        Ellipticity (1 - b/a).
    pa : float
        Position angle in radians.
    use_eccentric_anomaly : bool
        If True, sample uniformly in ψ and fit harmonics in ψ space (Ciambur 2015).
        If False, sample uniformly in φ and fit harmonics in φ space (traditional).
    variance_map : 2D array, optional
        Per-pixel variance map. When provided, variance values are sampled along the
        ellipse using bilinear interpolation and included in the returned IsophoteData.
    interpolation_order : int
        1 samples ``image`` bilinearly. 3 expects ``image`` to hold the cubic
        B-spline coefficients from :func:`prepare_sampling_image` and evaluates
        the spline without re-filtering.
    variance_map_prepared : bool
        Set True only when every unusable entry in ``variance_map`` is already
        non-finite, as :func:`isoster.driver.fit_image` guarantees after its own
        validation. The per-sample source-pixel check is then skipped, because
        non-finite entries propagate through interpolation by themselves. The
        default is False so that a caller passing a raw variance map straight to
        this function still gets correct exclusion.

    Returns
    -------
    IsophoteData : namedtuple
        - angles: ψ (if use_eccentric_anomaly) or φ (if not) - for harmonic fitting
        - phi: φ (position angles) - always present, for geometry updates
        - intens: Intensity values
        - radii: Semi-major axis values (constant = sma)
        - variances: Per-pixel variance values (None when variance_map is not provided)
    """
    h, w = image.shape

    # SAMPLING DENSITY
    n_samples = ring_sample_count(sma)

    # NUMBA-ACCELERATED COORDINATE COMPUTATION
    # Computes ellipse sampling coordinates and angle arrays
    # Returns: (x, y, angles, phi) where angles=ψ (EA mode) or φ (regular mode)
    x, y, psi, phi = compute_ellipse_coords(n_samples, sma, eps, pa, x0, y0, use_eccentric_anomaly)

    # VECTORIZED SAMPLING
    coords = np.empty((2, n_samples))
    coords[0] = y
    coords[1] = x
    intens = map_coordinates(image, coords, order=interpolation_order, mode="constant", cval=np.nan, prefilter=False)

    # MASKING
    # A sample outside the image was read as NaN just above, so the finite test
    # removes it whatever the mask lookup returns there.
    valid = np.isfinite(intens)
    if mask is not None:
        valid &= ~_footprint_touches_mask(mask, x, y)

    # Sample variance map if provided.
    # A variance that is not finite or not strictly positive carries no usable
    # information, so the sample is dropped exactly like a masked pixel. This
    # keeps every ring statistic and its uncertainty on one identical sample
    # set; see docs/04-architecture.md, "Invalid-variance policy".
    var_vals = None
    if variance_map is not None:
        var_vals = map_coordinates(variance_map, coords, order=1, mode="constant", cval=np.nan)
        valid &= np.isfinite(var_vals) & (var_vals > 0.0)
        if not variance_map_prepared:
            valid &= _bilinear_support_is_valid(variance_map, x, y)

    # Return named tuple with appropriate angles
    sampled_variances = var_vals[valid] if var_vals is not None else None
    if use_eccentric_anomaly:
        return IsophoteData(
            angles=psi[valid],  # ψ for harmonic fitting (Ciambur 2015)
            phi=phi[valid],  # Corresponding φ values, kept aligned with ψ samples
            intens=intens[valid],
            radii=np.full(np.count_nonzero(valid), sma),
            variances=sampled_variances,
        )
    else:
        return IsophoteData(
            angles=phi[valid],  # φ for harmonic fitting (traditional)
            phi=phi[valid],  # φ for geometry (same as angles)
            intens=intens[valid],
            radii=np.full(np.count_nonzero(valid), sma),
            variances=sampled_variances,
        )
