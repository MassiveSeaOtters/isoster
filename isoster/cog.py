"""
Curve-of-Growth (CoG) Photometry Module

Efficient computation of cumulative flux profiles with proper handling
of masked regions and isophote crossing detection.
"""

import numpy as np


def compute_ellipse_area(sma, eps):
    """
    Compute ellipse area using vectorized operations.

    Area = π * a * b = π * a * a * (1 - eps)

    Args:
        sma (float or np.ndarray): Semi-major axis length(s)
        eps (float or np.ndarray): Ellipticity value(s)

    Returns:
        float or np.ndarray: Ellipse area(s)
    """
    b = sma * (1.0 - eps)
    return np.pi * sma * b


def fill_unmeasured_intensities(sma, intens):
    """Intensities for the curve of growth where a ring has none; returns ``(filled, flag)``.

    A ring without a finite intensity (masked, or failed with stop code 3) still
    encloses area, and one NaN would make every later ``cog`` value NaN through the
    cumulative sum. Inside the last measured ring such a ring takes the intensity
    interpolated linearly in ``sma`` between its measured neighbours; inside the
    first measured ring it takes that ring's intensity (a flat core, the usual
    assumption for a masked nucleus). Rings beyond the last measured ring stay NaN:
    nothing outside them constrains the profile. ``flag`` marks every filled row, and
    a profile without gaps comes back unchanged.

    Args:
        sma (np.ndarray): Semi-major axes, ascending.
        intens (np.ndarray): Ring intensities, NaN where unmeasured.

    Returns:
        tuple: ``(filled, flag)``, a float array and a boolean array of ``intens``'s length.
    """
    intens = np.asarray(intens, dtype=float)
    measured = np.isfinite(intens)
    flag = np.zeros(intens.shape, dtype=bool)
    if measured.all() or not measured.any():
        return intens, flag
    flag = ~measured & (sma <= sma[measured].max())
    filled = intens.copy()
    filled[flag] = np.interp(sma[flag], sma[measured], intens[measured])
    return filled, flag


def detect_crossing(isophotes, fix_center=False, fix_geometry=False):
    """
    Flag isophotes that do not enclose the previous one, and negative annular areas.

    ``flag_cross[i]`` is True when ring ``i - 1`` is not entirely inside ring ``i``:
    the two boundaries intersect, or the rings are disjoint, or the inner ring is the
    larger one. The test is geometric: the boundary of ring ``i - 1`` is expressed in
    the frame of ring ``i``, where a point is inside when
    ``q = (u / a)**2 + (v / b)**2 < 1``. Rings that only touch (``q`` up to 1) are not
    flagged. Centre, ellipticity and position angle all enter, so the flag is the same
    under a common shift, rotation or scaling of the rings.

    ``flag_negative_area[i]`` is True when the ellipse area decreases from ring
    ``i - 1`` to ring ``i``. It implies ``flag_cross[i]``.

    A flag describes the fitted rings; it does not constrain the fit.

    Args:
        isophotes (list of dict): Isophote fitting results, ordered by increasing ``sma``,
            with keys ``sma``, ``eps``, ``pa`` (radians), ``x0``, ``y0``. A central row
            with ``sma = 0`` is treated as a point. A ring with non-finite geometry is
            not flagged.
        fix_center, fix_geometry (bool): Unused; kept for existing callers. Rings with
            fixed geometry never cross, and the test finds that by itself.

    Returns:
        dict: ``flag_cross`` and ``flag_negative_area``, boolean arrays.
    """
    sma, eps, pa, x0, y0 = (
        np.array([iso[key] for iso in isophotes], dtype=float) for key in ("sma", "eps", "pa", "x0", "y0")
    )
    flag_negative_area = np.diff(compute_ellipse_area(sma, eps), prepend=0) < 0
    flag_cross = flag_negative_area.copy()
    if len(isophotes) > 1:
        point = sma == 0  # the central row: eps and pa are undefined there
        semi_minor = np.where(point, 0.0, sma * (1.0 - eps))
        angle = np.where(point, 0.0, pa)
        # ponytail: q is sampled at 720 boundary points, so a crossing shallower than
        # about 1e-5 of the radius can be missed; solve its extrema exactly (a quartic)
        # if near-tangent rings ever matter.
        t = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
        along, across = sma[:-1, None] * np.cos(t), semi_minor[:-1, None] * np.sin(t)
        cos_in, sin_in = np.cos(angle[:-1, None]), np.sin(angle[:-1, None])
        dx = x0[:-1, None] + along * cos_in - across * sin_in - x0[1:, None]
        dy = y0[:-1, None] + along * sin_in + across * cos_in - y0[1:, None]
        cos_out, sin_out = np.cos(angle[1:, None]), np.sin(angle[1:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            q = ((dx * cos_out + dy * sin_out) / sma[1:, None]) ** 2 + (
                (-dx * sin_out + dy * cos_out) / semi_minor[1:, None]
            ) ** 2
        flag_cross[1:] |= np.max(q, axis=1) > 1.0 + 1e-6  # NaN (undefined geometry) compares False
    return {"flag_cross": flag_cross, "flag_negative_area": flag_negative_area}


def compute_cog(isophotes, fix_center=False, fix_geometry=False):
    """
    Compute curve-of-growth from isophote list.

    CoG is computed as cumulative sum of annular fluxes:
    Flux_annulus = Intensity * Area_annulus
    CoG[i] = sum(Flux_annulus[0:i+1])

    The first isophote's annulus extends from r=0 to its SMA,
    using its intensity as the average for that region.

    Properly handles:
    - Masked regions (uses fitted intensity, not tflux_e)
    - Rings without an intensity inside the last measured ring: interpolated in
      sma, and flagged (``flag_cog_interpolated``); see
      :func:`fill_unmeasured_intensities`
    - Isophote crossing (flags and corrects negative areas)
    - Vectorized for efficiency

    Args:
        isophotes (list of dict): Isophote fitting results
        fix_center, fix_geometry (bool): Unused; kept for existing callers.

    Returns:
        dict: CoG results
            - cog: cumulative flux array
            - cog_annulus: annular flux array
            - area_annulus: area each ring adds beyond the largest ellipse inside it (never negative)
            - area_annulus_raw: raw annular areas (may be negative)
            - flag_cross: crossing detection flags
            - flag_negative_area: negative area flags
            - flag_cog_interpolated: rows whose intensity was interpolated for the curve
            - sma: semi-major axis array
    """
    n_iso = len(isophotes)

    if n_iso == 0:
        return {
            "cog": np.array([]),
            "cog_annulus": np.array([]),
            "area_annulus": np.array([]),
            "area_annulus_raw": np.array([]),
            "flag_cross": np.array([], dtype=bool),
            "flag_negative_area": np.array([], dtype=bool),
            "flag_cog_interpolated": np.array([], dtype=bool),
            "sma": np.array([]),
        }

    # Extract parameters (vectorized)
    sma = np.array([iso["sma"] for iso in isophotes])
    eps = np.array([iso["eps"] for iso in isophotes])
    intens, flag_interpolated = fill_unmeasured_intensities(sma, [iso["intens"] for iso in isophotes])

    # Compute ellipse areas
    areas = compute_ellipse_area(sma, eps)

    # Compute annular areas
    # First isophote: area from 0 to sma[0]
    # Subsequent: area from sma[i-1] to sma[i]
    area_annulus_raw = np.diff(areas, prepend=0)

    # Detect crossing
    crossing_info = detect_crossing(isophotes, fix_center, fix_geometry)
    flag_negative_area = crossing_info["flag_negative_area"]
    flag_cross = crossing_info["flag_cross"]

    # Each ring adds only the area beyond the largest ellipse so far, so a ring smaller
    # than an inner one adds nothing and the ring after it is not counted twice.
    area_annulus = np.diff(np.fmax.accumulate(areas), prepend=0)

    # Compute annular fluxes using trapezoidal rule
    # For each annulus, use average of inner and outer intensities
    # First annulus: use outer intensity only (no inner)
    intens_inner = np.concatenate([[intens[0]], intens[:-1]])
    # An unmeasured inner ring (a masked central pixel) leaves the outer intensity alone.
    intens_inner = np.where(np.isfinite(intens_inner), intens_inner, intens)
    intens_avg = 0.5 * (intens_inner + intens)

    # Special case: first isophote has no inner, use its own intensity
    intens_avg[0] = intens[0]

    # A ring with no area (the sma = 0 row) adds no flux even when its intensity is NaN.
    cog_annulus = np.where(area_annulus > 0, intens_avg * area_annulus, 0.0)

    # Compute cumulative flux (CoG)
    cog = np.cumsum(cog_annulus)

    return {
        "cog": cog,
        "cog_annulus": cog_annulus,
        "area_annulus": area_annulus,
        "area_annulus_raw": area_annulus_raw,
        "flag_cross": flag_cross,
        "flag_negative_area": flag_negative_area,
        "flag_cog_interpolated": flag_interpolated,
        "sma": sma,
    }


def add_cog_to_isophotes(isophotes, cog_results):
    """
    Add CoG results to isophote dictionaries in-place.

    Args:
        isophotes (list of dict): Isophote fitting results
        cog_results (dict): Results from compute_cog()
    """
    n_iso = len(isophotes)
    n_cog = len(cog_results["cog"])
    if n_iso != n_cog:
        raise ValueError(
            f"Length mismatch: {n_iso} isophotes vs {n_cog} CoG entries. "
            "Ensure compute_cog() was called with the same isophote list."
        )

    for i, iso in enumerate(isophotes):
        iso["cog"] = cog_results["cog"][i]
        iso["cog_annulus"] = cog_results["cog_annulus"][i]
        iso["area_annulus"] = cog_results["area_annulus"][i]
        iso["flag_cross"] = bool(cog_results["flag_cross"][i])
        iso["flag_negative_area"] = bool(cog_results["flag_negative_area"][i])
        if "flag_cog_interpolated" in cog_results:
            iso["flag_cog_interpolated"] = bool(cog_results["flag_cog_interpolated"][i])
