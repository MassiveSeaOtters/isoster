"""
Multi-band joint per-isophote fitter.

Implements the joint design-matrix solve and the per-isophote iteration
loop that produces a single shared geometry per SMA along with per-band
intensities and per-band harmonic deviations. See
``docs/agent/plan-2026-04-29-multiband-feasibility.md`` decisions
D2 (joint design matrix), D9 (sigma clipping), D10 (combined gradient),
D11 (per-band I0_b), and D12 (band weights).

The iteration loop is a port of :func:`isoster.fitting.fit_isophote`
extended with the joint design-matrix solve, central regularization,
the outer regularization (step damping), and the joint combined-gradient surface
the driver's LSB auto-lock triggers on. The single-band ISOFIT API
(``simultaneous_harmonics``) is not carried over; higher-order
harmonics are handled per-band or shared via the config's
``multiband_higher_harmonics`` enum.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from .._shared import _ring_statistic_and_variance, _tikhonov_alpha, _weighted_mean_variance
from ..fitting import (
    MIN_RING_SAMPLES,
    _ring_average,
    compute_aperture_photometry,
    compute_deviations,
    fit_first_and_second_harmonics,
    harmonic_function,
    sigma_clip,
)
from ..numba_kernels import build_harmonic_matrix
from ..sampling import ring_sample_count
from .config_mb import IsosterConfigMB
from .numba_kernels_mb import (
    build_joint_design_matrix,
    build_joint_design_matrix_higher,
    build_joint_design_matrix_jagged,
    build_joint_design_matrix_jagged_higher,
    harmonic_deviations,
    joint_error_covariance,
    joint_ring_iteration,
    joint_ring_iteration_loose,
    loose_ring_samples,
    ring_statistics,
    ring_statistics_loose,
)
from .sampling_mb import (
    MultiIsophoteData,
    compiled_loose_read_arguments,
    compiled_read_arguments,
    extract_isophote_data_multi_prepared,
    prepare_inputs,
    prepare_sampling_stack,
    ring_sampling_stack,
)

# Per-band column-key naming. Centralized so ``_empty_isophote_dict``,
# ``extract_forced_photometry_mb``, and the driver's central-pixel
# helper all agree on which columns exist; Schema-1 readers rely on
# the exact suffix layout.
_PER_BAND_INTENSITY_KEYS: Tuple[str, ...] = ("intens", "intens_err", "rms")
_PER_BAND_DEBUG_KEYS: Tuple[str, ...] = ("grad", "grad_error", "grad_r_error", "grad_harmonic")


def _per_band_harmonic_keys_for_orders(orders: Sequence[int]) -> Tuple[str, ...]:
    """Return per-band harmonic-key suffixes for the given orders.

    With the default ``orders=[3, 4]`` this matches the Stage-1 ``[3, 4]``
    key set exactly. Used by :func:`_empty_isophote_dict` and the
    iteration-loop's per-band column initialization so callers extending
    ``harmonic_orders`` (e.g. to ``[3, 4, 5, 6]``) get all four key sets
    generated automatically.
    """
    keys: List[str] = []
    for n in orders:
        n_int = int(n)
        keys.extend([f"a{n_int}", f"b{n_int}", f"a{n_int}_err", f"b{n_int}_err"])
    return tuple(keys)


# ---------------------------------------------------------------------------
# Joint solve
# ---------------------------------------------------------------------------


def _compute_central_regularization_penalty_mb(
    current_geom: Dict[str, float],
    previous_geom: Optional[Dict[str, float]],
    sma: float,
    config: IsosterConfigMB,
) -> float:
    """Central-region regularization penalty (multi-band).

    Geometry is shared across bands, so this is the single-band
    ``compute_central_regularization_penalty``:
    ``lambda_c(sma) * sum_p w_p * dp^2`` with ``dp`` the change of the shared
    ``(x0, y0, eps, pa)`` from the previous ring. The value carries no flux
    units; the caller multiplies it by the joint fit's harmonic-amplitude
    noise before adding it to the amplitude that ranks the iterations.

    Returns 0.0 when the feature is off, the previous-isophote geometry
    is None (e.g. the first isophote), or the SMA is far enough above
    the threshold that ``λ(sma) < 1e-6``.
    """
    if not config.use_central_regularization:
        return 0.0
    if previous_geom is None:
        return 0.0
    lambda_sma = config.central_reg_strength * float(np.exp(-((sma / config.central_reg_sma_threshold) ** 2)))
    if lambda_sma < 1e-6:
        return 0.0
    weights = config.central_reg_weights
    delta_eps = current_geom["eps"] - previous_geom["eps"]
    delta_pa = current_geom["pa"] - previous_geom["pa"]
    # Wrap PA residual onto [-π, π] (single-band convention).
    delta_pa = ((delta_pa + np.pi) % (2.0 * np.pi)) - np.pi
    delta_x0 = current_geom["x0"] - previous_geom["x0"]
    delta_y0 = current_geom["y0"] - previous_geom["y0"]
    penalty = lambda_sma * (
        float(weights.get("eps", 1.0)) * delta_eps**2
        + float(weights.get("pa", 1.0)) * delta_pa**2
        + float(weights.get("center", 1.0)) * (delta_x0**2 + delta_y0**2)
    )
    return float(penalty)


def _per_band_mean_or_median(
    intens_per_band: NDArray[np.float64],
    variances_per_band: Optional[NDArray[np.float64]],
    integrator: str = "mean",
) -> NDArray[np.float64]:
    """Per-band intercept reducer used in decoupled intercept mode.

    ``integrator='mean'`` (default): inverse-variance weighted mean
    under WLS, simple mean under OLS — preserves the original
    ``_per_band_mean`` semantics.

    ``integrator='median'`` (Stage-3 S1/S2): plain ``np.median`` of
    each band's ring samples. Variances are intentionally ignored —
    medians are not weighted statistics, and the ring samples have
    already been sigma-clipped upstream (sclip/nclip pipeline). Only
    legal under ``fit_per_band_intens_jointly=False`` (config
    validator enforces this).
    """
    n_bands = intens_per_band.shape[0]
    out = np.empty(n_bands, dtype=np.float64)
    for b in range(n_bands):
        if integrator == "median":
            out[b] = float(np.median(intens_per_band[b])) if intens_per_band[b].size else float("nan")
        elif variances_per_band is None:
            out[b] = float(np.mean(intens_per_band[b]))
        else:
            w = 1.0 / variances_per_band[b]
            denom = float(np.sum(w))
            out[b] = float(np.sum(intens_per_band[b] * w) / denom) if denom > 0 else float("nan")
    return out


def _per_band_intercept_variance(
    intens_b: NDArray[np.float64],
    variances_b: Optional[NDArray[np.float64]],
    integrator: str,
    residuals_b: Optional[NDArray[np.float64]] = None,
    floor: Optional[float] = None,
) -> float:
    """Variance of the per-band ring intercept that decoupled mode reports.

    :func:`_per_band_mean_or_median` writes one of three statistics into
    ``coeffs[b]``: an inverse-variance-weighted mean (WLS with
    ``integrator='mean'``), a plain mean (OLS), or a plain median. The
    uncertainty has to belong to whichever one was actually reported, matching
    single-band ``fit_isophote``. The retired code used the weighted mean's
    variance for every combination, so under ``integrator='median'`` it
    described a statistic nobody reported, and under OLS it dropped the
    median's pi/2 penalty.

    ``residuals_b`` supplies the samples' departures from the fitted harmonic
    model, so the OLS scatter term matches single-band's
    ``np.std(intens - model)``. A ring's real m=1 / m=2 signal averages out of
    the intercept, so leaving it in the scatter would overstate the error.
    Falls back to the raw samples when residuals are unavailable. ``floor``, the
    ``sigma_bg**2`` floor, bounds that scatter, as in single-band's ring average (C20).

    An empty band returns 0.0 rather than an infinite entry that would poison
    the joint covariance matrix; callers report ``intens_err_<b>`` as NaN.
    """
    n_b = int(intens_b.size)
    if n_b == 0:
        return 0.0
    if variances_b is not None:
        if integrator == "median":
            # The reported intercept is a plain median, so it needs the
            # median's own heteroscedastic variance.
            variance = float(_ring_statistic_and_variance(intens_b, variances_b, "median")[1])
        else:
            # The reported intercept is the inverse-variance-weighted mean,
            # whose variance is exactly 1 / sum(1/v).
            variance = float(_weighted_mean_variance(variances_b))
        return variance if np.isfinite(variance) else 0.0
    values = intens_b if residuals_b is None else residuals_b
    variance = _apply_variance_floor(float(np.std(values) ** 2), floor) / n_b
    if integrator == "median":
        # The median's standard error is sqrt(pi/2) larger than the mean's
        # for Gaussian noise.
        variance *= np.pi / 2.0
    return variance


def _split_per_band(flat: NDArray[np.float64], counts: NDArray[np.int64]) -> List[NDArray[np.float64]]:
    """Split a row-stacked jagged vector back into its per-band pieces."""
    return list(np.split(flat, np.cumsum(counts)[:-1]))


def _band_sigma_bg(config: IsosterConfigMB) -> Optional[List[float]]:
    """Each band's ``sigma_bg`` in band order, or ``None`` when unset.

    In the units of the images the fitter reads: the driver divides a band's value by
    the band's noise scale when ``band_noise_normalization`` is on. A scalar
    ``sigma_bg`` gives every band the same value (1.6.0).
    """
    values = config.resolved_sigma_bg()
    return None if values is None else [values[band] for band in config.bands]


def _sigma_bg_variance_floor(config: IsosterConfigMB) -> Optional[NDArray[np.float64]]:
    """The background-noise floor on each band's OLS residual variance, ``(B,)``, or ``None``.

    ``sigma_bg`` bounds how small a fit's residual variance can honestly be, so
    every OLS error scale derived from that fit has to share the floor or the
    reported parameters end up on different scales. Single-band computes the
    residual variance once and hands the floored value to all its consumers;
    multi-band floors each band's noise where it is measured
    (:func:`_noise_variance_from_residuals`), so the geometry, intensity and
    higher-order harmonic errors built from that noise all share it. Entry ``b`` is
    band ``b``'s ``sigma_bg**2`` (1.7.0: one value per band; the same in every band
    for a scalar ``sigma_bg``).
    """
    sigma = _band_sigma_bg(config)
    return None if sigma is None else np.array([value**2 for value in sigma], dtype=np.float64)


def _band_floor(floors: Union[None, float, NDArray[np.float64]], band_index: int) -> Optional[float]:
    """Band ``band_index``'s variance floor from a per-band array, one value for every band, or ``None``."""
    if floors is None:
        return None
    if np.ndim(floors) == 0:
        return float(floors)
    return float(floors[band_index])


def _sigma_bg_of_band(config: IsosterConfigMB, band: str) -> Optional[float]:
    """Band ``band``'s ``sigma_bg`` (a scalar is every band's), or ``None`` when unset."""
    if isinstance(config.sigma_bg, (dict, list)):
        return config.resolved_sigma_bg()[band]  # type: ignore[index]
    return config.sigma_bg


def _convergence_sigma_bg(config: IsosterConfigMB, band_weights_arr: NDArray[np.float64]) -> float:
    """The floor of the convergence scatter: a scalar ``sigma_bg``, or a pooled per-band one.

    The scatter is pooled over the bands with weights ``w_b`` (times each sample's
    inverse variance with maps), so a per-band floor is pooled the same way, with the
    band weights: ``sqrt(sum(w_b sigma_b**2) / sum(w_b))``. That is exact without a
    variance map under shared validity and equals the common value when every band
    has the same one. Under ``harmonic_combination='ref'`` the scatter is the
    reference band's alone, and so is the floor.
    """
    if not isinstance(config.sigma_bg, (dict, list)):
        return float(config.sigma_bg)
    sigma = np.asarray(_band_sigma_bg(config), dtype=np.float64)
    if config.harmonic_combination == "ref":
        return float(sigma[list(config.bands).index(config.reference_band)])
    weights = np.asarray(band_weights_arr, dtype=np.float64)
    return float(np.sqrt(np.sum(weights * sigma**2) / np.sum(weights)))


def _apply_variance_floor(var_residual: float, floor: Optional[float]) -> float:
    """Raise a residual variance to the ``sigma_bg**2`` floor when one is set."""
    if floor is None:
        return float(var_residual)
    return float(max(var_residual, floor))


def _reference_residual_variance(
    angles_ref: NDArray[np.float64],
    intens_ref: NDArray[np.float64],
    coeffs_ref: NDArray[np.float64],
    floor: Optional[float],
) -> float:
    """OLS residual variance of the reference-band-only harmonic solve.

    Under ``harmonic_combination='ref'`` the geometric coefficients come from the
    reference band alone (:func:`fit_first_and_second_harmonics_ref`), so the
    covariance they carry must be scaled by *that band's* residual variance. The
    pooled joint helper instead measured every band's residuals against a model
    whose geometry only one band had constrained, letting a band excluded from
    the solve set its noise scale: holding the reference band byte-identical and
    raising a second band's noise from 0.2 to 20 moved ``eps_err`` by 18x.

    Five fitted parameters — one intercept plus ``A1, B1, A2, B2`` — matching the
    reference solve, and the same exact model it fitted. Mirrors single-band
    ``fit_isophote``, which computes one residual variance from the exact fitted
    model and hands it to ``compute_parameter_errors`` via ``residual_variance=``.
    """
    n_params = 5
    if int(intens_ref.size) <= n_params:
        # Exactly determined: the model passes through every point, so the data
        # carry no information about the noise.
        var_residual = 0.0
    else:
        model = build_harmonic_matrix(angles_ref) @ coeffs_ref[:n_params]
        var_residual = float(np.var(intens_ref - model, ddof=n_params))
    return _apply_variance_floor(var_residual, floor)


def fit_first_and_second_harmonics_joint(
    angles: NDArray[np.float64],
    intens_per_band: NDArray[np.float64],
    band_weights_arr: NDArray[np.float64],
    variances_per_band: Optional[NDArray[np.float64]] = None,
    *,
    fit_per_band_intens_jointly: bool = True,
    integrator: str = "mean",
    per_band_gradients: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]], bool]:
    """
    Solve the joint multi-band 1st+2nd harmonic system in WLS or OLS mode.

    ``per_band_gradients`` switches the shared parameters from harmonic
    *amplitudes* to geometry *steps* by scaling every shared column by that
    band's radial gradient; see :func:`_geometry_row_scaling`. ``None`` keeps the
    amplitude parameterisation byte-identically.

    Parameters
    ----------
    angles : (N,) float64
        Shared angle array along the ellipse (psi in EA mode, phi in
        regular mode). Same for every band by construction.
    intens_per_band : (B, N) float64
        Per-band intensity samples. Order matches the band order in the
        IsosterConfigMB.bands list.
    band_weights_arr : (B,) float64
        Per-band scalar weights ``w_b`` (already resolved). Must be > 0.
    variances_per_band : (B, N) float64 or None
        Per-pixel variances. ``None`` triggers OLS mode; otherwise WLS.
    fit_per_band_intens_jointly : bool, default True
        Default ``True`` keeps the full ``(B + 4)``-column joint solve
        (per-band intercepts ``I0_b`` co-fit with the shared geometric
        harmonics). When ``False``, the leading ``B`` per-band intercept
        columns are dropped; the solve becomes a 4-column
        ``(A1, B1, A2, B2)`` system over ring-mean residuals, and
        ``coeffs[b]`` is filled post-fit with the band's IVW (WLS) or
        simple (OLS) mean. ``cov`` for those rows is the band's own
        SEM² (no joint coupling). Renamed from the deprecated
        ``fix_per_band_background_to_zero=True`` (Section 6 cleanup).

    Returns
    -------
    coeffs : (B + 4,) float64
        Coefficient vector ``[I0_0, I0_1, ..., I0_{B-1}, A1, B1, A2, B2]``.
    cov : (B + 4, B + 4) float64 or None
        Covariance matrix from the joint solve. WLS: ``(A^T W A)^-1`` is
        the exact covariance. OLS: ``(A^T A)^-1`` (caller must scale by
        residual variance for true covariance). ``None`` on solver failure.
    wls_mode : bool
        True when ``variances_per_band`` was provided.

    Notes
    -----
    Decision D12: ``band_weights`` enter the joint normal equations as a
    diagonal weight matrix ``W = diag(w_eff)`` where each band's row block
    receives the band's scalar weight ``w_b`` (``w_eff = w_b`` in OLS,
    ``w_eff = w_b / variance_b(pixel)`` in WLS). The implementation
    forms ``A^T W A`` via the equivalent one-sided product
    ``AW.T @ A`` with ``AW = A * w_eff[:, None]``; this matches the
    standard ``A^T W A`` rather than a literal ``sqrt(W) A`` row scaling.
    """
    n_bands, n_samples = intens_per_band.shape

    # Per-row effective weights w_eff: in WLS, w_eff = w_b / variance_b(pixel).
    # In OLS, w_eff = w_b. Either way w_eff is a length (B*N) vector with
    # the band's scalar weight applied to every sample of that band.
    w_band_per_row = np.repeat(band_weights_arr, n_samples)  # (B*N,)
    if variances_per_band is not None:
        var_flat = variances_per_band.reshape(n_bands * n_samples)
        w_eff = w_band_per_row / var_flat
        wls_mode = True
    else:
        w_eff = w_band_per_row
        wls_mode = False

    if not fit_per_band_intens_jointly:
        # Drop the per-band intercept columns. Per-band ring means or
        # medians are computed up front and subtracted from the RHS so
        # the geometric 4-column solve fits residuals only.
        means = _per_band_mean_or_median(intens_per_band, variances_per_band, integrator)
        residuals = intens_per_band - means[:, None]
        y_geom = residuals.reshape(n_bands * n_samples)
        # Geometric block: drop the band-indicator columns from the joint
        # design matrix. The remaining 4 columns are identical for every
        # band so we can build them once and tile.
        A_full = build_joint_design_matrix(angles, n_bands)  # (B*N, B+4)
        A_geom = A_full[:, n_bands:]  # (B*N, 4)
        row_scale = _geometry_row_scaling(per_band_gradients, [n_samples] * n_bands)
        if row_scale is not None:
            A_geom = A_geom * row_scale[:, None]
        AW_geom = A_geom * w_eff[:, None]
        ATWA = AW_geom.T @ A_geom
        ATWy = AW_geom.T @ y_geom
        try:
            geom_coeffs = np.linalg.solve(ATWA, ATWy)
            geom_cov = np.linalg.inv(ATWA)
        except np.linalg.LinAlgError:
            geom_coeffs = np.zeros(4, dtype=np.float64)
            geom_cov = None

        coeffs = np.zeros(n_bands + 4, dtype=np.float64)
        coeffs[:n_bands] = means
        coeffs[n_bands:] = geom_coeffs

        if geom_cov is None:
            return coeffs, None, wls_mode

        cov = np.zeros((n_bands + 4, n_bands + 4), dtype=np.float64)
        cov[n_bands:, n_bands:] = geom_cov
        # Per-band intercept covariance: each band's ring SEM². Mirrors
        # the ref-mode B3 fix — the per-band intercept does not flow
        # through the joint solve so its covariance must come from the
        # band's own statistics, for the statistic it actually reported.
        geom_model = (A_geom @ geom_coeffs).reshape(n_bands, n_samples)
        for b in range(n_bands):
            cov[b, b] = _per_band_intercept_variance(
                intens_per_band[b],
                variances_per_band[b] if variances_per_band is not None else None,
                integrator,
                residuals_b=residuals[b] - geom_model[b],
            )
        return coeffs, cov, wls_mode

    # --- Default: full (B + 4)-column joint solve --- #
    A = build_joint_design_matrix(angles, n_bands).astype(np.float64, copy=True)  # (B*N, B+4)
    row_scale = _geometry_row_scaling(per_band_gradients, [n_samples] * n_bands)
    if row_scale is not None:
        A[:, n_bands:] *= row_scale[:, None]
    y = intens_per_band.reshape(n_bands * n_samples)
    AW = A * w_eff[:, None]
    ATWA = AW.T @ A
    ATWy = AW.T @ y
    try:
        coeffs = np.linalg.solve(ATWA, ATWy)
        cov = np.linalg.inv(ATWA)
        return coeffs, cov, wls_mode
    except np.linalg.LinAlgError:
        # Fallback: per-band means as I0_b, zeros for harmonic coefficients.
        fallback = np.zeros(n_bands + 4, dtype=np.float64)
        for b in range(n_bands):
            fallback[b] = float(np.mean(intens_per_band[b]))
        return fallback, None, wls_mode


def _per_band_mean_or_median_jagged(
    intens_per_band: List[NDArray[np.float64]],
    variances_per_band: Optional[List[NDArray[np.float64]]],
    integrator: str = "mean",
) -> NDArray[np.float64]:
    """Per-band intercept reducer for jagged inputs (loose validity).

    Same semantics as :func:`_per_band_mean_or_median` but accepts
    ragged per-band sample lists. Bands with zero surviving samples
    return NaN under both integrators.
    """
    n_bands = len(intens_per_band)
    out = np.empty(n_bands, dtype=np.float64)
    for b in range(n_bands):
        if intens_per_band[b].size == 0:
            out[b] = float("nan")
            continue
        if integrator == "median":
            out[b] = float(np.median(intens_per_band[b]))
        elif variances_per_band is None:
            out[b] = float(np.mean(intens_per_band[b]))
        else:
            w = 1.0 / variances_per_band[b]
            denom = float(np.sum(w))
            out[b] = float(np.sum(intens_per_band[b] * w) / denom) if denom > 0 else float("nan")
    return out


def fit_first_and_second_harmonics_joint_loose(
    phi_per_band: List[NDArray[np.float64]],
    intens_per_band: List[NDArray[np.float64]],
    band_weights_arr: NDArray[np.float64],
    variances_per_band: Optional[List[NDArray[np.float64]]] = None,
    *,
    normalize: bool = False,
    fit_per_band_intens_jointly: bool = True,
    integrator: str = "mean",
    per_band_gradients: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]], bool]:
    """
    Loose-validity counterpart to :func:`fit_first_and_second_harmonics_joint`.

    Each band b contributes ``N_b`` rows to the jagged design matrix
    ``(Σ N_b, B + 4)``; per-band intercept columns are 1 only on that
    band's row block. ``band_weights_arr`` row-scaling and the
    ``per_band_count`` normalization both compose into the row weights
    so the math stays a single weighted-least-squares solve. WLS row
    weights divide by per-pixel variance; OLS uses ``w_b`` only.

    The ``fit_per_band_intens_jointly=False`` semantics mirror the shared
    path: subtract per-band ring means from RHS, drop intercept columns,
    fit the 4-column geometric system, and write per-band SEM into the
    intercept block of the returned covariance.

    Returns
    -------
    coeffs : (B + 4,) float64
        Coefficient vector (per-band intercepts then geometric block).
    cov : (B + 4, B + 4) float64 or None
    wls_mode : bool
    """
    n_bands = len(phi_per_band)
    n_per_band = np.array([int(p.size) for p in phi_per_band], dtype=np.int64)
    n_total = int(n_per_band.sum())
    wls_mode = variances_per_band is not None

    # Per-row band weights & per-pixel WLS weights composed together.
    band_weight_per_row = np.concatenate(
        [np.full(n_per_band[b], band_weights_arr[b], dtype=np.float64) for b in range(n_bands)]
    )
    if wls_mode:
        var_concat = np.concatenate(variances_per_band)  # type: ignore[arg-type]
        w_eff = band_weight_per_row / var_concat
    else:
        w_eff = band_weight_per_row

    # Apply per-band-count normalization (Q7-(b)). Multiplies each band's
    # row block by 1/N_b so the band's total contribution to A^T W A
    # equals w_b regardless of N_b. Composes multiplicatively with the
    # per-row WLS / band weight.
    if normalize:
        norm_per_row = np.concatenate(
            [np.full(n_per_band[b], 1.0 / max(n_per_band[b], 1), dtype=np.float64) for b in range(n_bands)]
        )
        w_eff = w_eff * norm_per_row

    if not fit_per_band_intens_jointly:
        means = _per_band_mean_or_median_jagged(intens_per_band, variances_per_band, integrator)
        residuals_per_band = [
            intens_per_band[b] - means[b] if intens_per_band[b].size else intens_per_band[b] for b in range(n_bands)
        ]
        y_geom = np.concatenate(residuals_per_band) if residuals_per_band else np.empty(0)
        # Geometric block only — no intercept columns. Build from each
        # band's own phi and stack.
        sin1 = np.concatenate([np.sin(p) for p in phi_per_band]) if n_total else np.empty(0)
        cos1 = np.concatenate([np.cos(p) for p in phi_per_band]) if n_total else np.empty(0)
        sin2 = np.concatenate([np.sin(2.0 * p) for p in phi_per_band]) if n_total else np.empty(0)
        cos2 = np.concatenate([np.cos(2.0 * p) for p in phi_per_band]) if n_total else np.empty(0)
        A_geom = np.column_stack([sin1, cos1, sin2, cos2])
        row_scale = _geometry_row_scaling(per_band_gradients, n_per_band)
        if row_scale is not None:
            A_geom = A_geom * row_scale[:, None]
        AW = A_geom * w_eff[:, None]
        ATWA = AW.T @ A_geom
        ATWy = AW.T @ y_geom
        try:
            geom_coeffs = np.linalg.solve(ATWA, ATWy)
            geom_cov = np.linalg.inv(ATWA)
        except np.linalg.LinAlgError:
            geom_coeffs = np.zeros(4, dtype=np.float64)
            geom_cov = None

        coeffs = np.zeros(n_bands + 4, dtype=np.float64)
        coeffs[:n_bands] = means
        coeffs[n_bands:] = geom_coeffs
        if geom_cov is None:
            return coeffs, None, wls_mode
        cov = np.zeros((n_bands + 4, n_bands + 4), dtype=np.float64)
        cov[n_bands:, n_bands:] = geom_cov
        geom_model_per_band = _split_per_band(A_geom @ geom_coeffs, n_per_band)
        for b in range(n_bands):
            cov[b, b] = _per_band_intercept_variance(
                intens_per_band[b],
                variances_per_band[b] if variances_per_band is not None else None,
                integrator,
                residuals_b=residuals_per_band[b] - geom_model_per_band[b],
            )
        return coeffs, cov, wls_mode

    # Default joint loose path: full (B + 4) column solve.
    A = build_joint_design_matrix_jagged(phi_per_band, n_bands, normalize=False).astype(np.float64, copy=True)
    row_scale = _geometry_row_scaling(per_band_gradients, n_per_band)
    if row_scale is not None:
        A[:, n_bands:] *= row_scale[:, None]
    y = np.concatenate(intens_per_band) if n_total else np.empty(0)
    AW = A * w_eff[:, None]
    ATWA = AW.T @ A
    ATWy = AW.T @ y
    try:
        coeffs = np.linalg.solve(ATWA, ATWy)
        cov = np.linalg.inv(ATWA)
        return coeffs, cov, wls_mode
    except np.linalg.LinAlgError:
        fallback = np.zeros(n_bands + 4, dtype=np.float64)
        for b in range(n_bands):
            if intens_per_band[b].size:
                fallback[b] = float(np.mean(intens_per_band[b]))
        return fallback, None, wls_mode


def fit_simultaneous_joint(
    angles: NDArray[np.float64],
    intens_per_band: NDArray[np.float64],
    band_weights_arr: NDArray[np.float64],
    harmonic_orders: Sequence[int],
    variances_per_band: Optional[NDArray[np.float64]] = None,
    *,
    fit_per_band_intens_jointly: bool = True,
    integrator: str = "mean",
    per_band_gradients: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]], bool]:
    """Joint solve over per-band ``I0_b`` + (A1,B1,A2,B2) + shared higher orders.

    Extends :func:`fit_first_and_second_harmonics_joint` with ``2*L`` extra
    columns for shared higher-order coefficients ``(A_n, B_n)`` per
    ``n in harmonic_orders``. Used by ``simultaneous_in_loop`` (called
    every iteration) and ``simultaneous_original`` (called once post-hoc).

    Returns
    -------
    coeffs : (B + 4 + 2*L,) float64
        ``[I0_0, ..., I0_{B-1}, A1, B1, A2, B2,
        A_{orders[0]}, B_{orders[0]}, A_{orders[1]}, B_{orders[1]}, ...]``.
    cov : (B + 4 + 2*L, B + 4 + 2*L) float64 or None
        Joint covariance. WLS: exact ``(A^T W A)^-1``. OLS: ``(A^T A)^-1``
        (caller scales by residual variance).
    wls_mode : bool
    """
    orders_arr = np.asarray(list(harmonic_orders), dtype=np.int64)
    L = int(orders_arr.size)
    n_bands, n_samples = intens_per_band.shape
    n_extra = 4 + 2 * L

    w_band_per_row = np.repeat(band_weights_arr, n_samples)
    if variances_per_band is not None:
        var_flat = variances_per_band.reshape(n_bands * n_samples)
        w_eff = w_band_per_row / var_flat
        wls_mode = True
    else:
        w_eff = w_band_per_row
        wls_mode = False

    if not fit_per_band_intens_jointly:
        means = _per_band_mean_or_median(intens_per_band, variances_per_band, integrator)
        residuals = intens_per_band - means[:, None]
        y_geom = residuals.reshape(n_bands * n_samples)
        A_full = build_joint_design_matrix_higher(angles, n_bands, orders_arr)
        A_geom = A_full[:, n_bands:]  # (B*N, 4 + 2L)
        row_scale = _geometry_row_scaling(per_band_gradients, [n_samples] * n_bands)
        if row_scale is not None:
            A_geom = A_geom * row_scale[:, None]
        AW_geom = A_geom * w_eff[:, None]
        ATWA = AW_geom.T @ A_geom
        ATWy = AW_geom.T @ y_geom
        try:
            geom_coeffs = np.linalg.solve(ATWA, ATWy)
            geom_cov = np.linalg.inv(ATWA)
        except np.linalg.LinAlgError:
            geom_coeffs = np.zeros(n_extra, dtype=np.float64)
            geom_cov = None

        coeffs = np.zeros(n_bands + n_extra, dtype=np.float64)
        coeffs[:n_bands] = means
        coeffs[n_bands:] = geom_coeffs
        if geom_cov is None:
            return coeffs, None, wls_mode
        cov = np.zeros((n_bands + n_extra, n_bands + n_extra), dtype=np.float64)
        cov[n_bands:, n_bands:] = geom_cov
        geom_model = (A_geom @ geom_coeffs).reshape(n_bands, n_samples)
        for b in range(n_bands):
            cov[b, b] = _per_band_intercept_variance(
                intens_per_band[b],
                variances_per_band[b] if variances_per_band is not None else None,
                integrator,
                residuals_b=residuals[b] - geom_model[b],
            )
        return coeffs, cov, wls_mode

    A = build_joint_design_matrix_higher(angles, n_bands, orders_arr).astype(np.float64, copy=True)
    row_scale = _geometry_row_scaling(per_band_gradients, [n_samples] * n_bands)
    if row_scale is not None:
        A[:, n_bands:] *= row_scale[:, None]
    y = intens_per_band.reshape(n_bands * n_samples)
    AW = A * w_eff[:, None]
    ATWA = AW.T @ A
    ATWy = AW.T @ y
    try:
        coeffs = np.linalg.solve(ATWA, ATWy)
        cov = np.linalg.inv(ATWA)
        return coeffs, cov, wls_mode
    except np.linalg.LinAlgError:
        fallback = np.zeros(n_bands + n_extra, dtype=np.float64)
        for b in range(n_bands):
            fallback[b] = float(np.mean(intens_per_band[b]))
        return fallback, None, wls_mode


def fit_simultaneous_joint_loose(
    phi_per_band: List[NDArray[np.float64]],
    intens_per_band: List[NDArray[np.float64]],
    band_weights_arr: NDArray[np.float64],
    harmonic_orders: Sequence[int],
    variances_per_band: Optional[List[NDArray[np.float64]]] = None,
    *,
    normalize: bool = False,
    fit_per_band_intens_jointly: bool = True,
    integrator: str = "mean",
    per_band_gradients: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]], bool]:
    """Loose-validity higher-order joint solver.

    Extends :func:`fit_first_and_second_harmonics_joint_loose` with shared
    higher-order columns per ``harmonic_orders``. Required for
    ``simultaneous_*`` modes under ``loose_validity=True``.
    """
    orders_arr = np.asarray(list(harmonic_orders), dtype=np.int64)
    L = int(orders_arr.size)
    n_bands = len(phi_per_band)
    n_extra = 4 + 2 * L
    n_per_band = np.array([int(p.size) for p in phi_per_band], dtype=np.int64)
    n_total = int(n_per_band.sum())
    wls_mode = variances_per_band is not None

    band_weight_per_row = np.concatenate(
        [np.full(n_per_band[b], band_weights_arr[b], dtype=np.float64) for b in range(n_bands)]
    )
    if wls_mode:
        var_concat = np.concatenate(variances_per_band)  # type: ignore[arg-type]
        w_eff = band_weight_per_row / var_concat
    else:
        w_eff = band_weight_per_row

    if normalize:
        norm_per_row = np.concatenate(
            [np.full(n_per_band[b], 1.0 / max(n_per_band[b], 1), dtype=np.float64) for b in range(n_bands)]
        )
        w_eff = w_eff * norm_per_row

    if not fit_per_band_intens_jointly:
        means = _per_band_mean_or_median_jagged(intens_per_band, variances_per_band, integrator)
        residuals_per_band = [
            intens_per_band[b] - means[b] if intens_per_band[b].size else intens_per_band[b] for b in range(n_bands)
        ]
        y_geom = np.concatenate(residuals_per_band) if residuals_per_band else np.empty(0)
        A_full = build_joint_design_matrix_jagged_higher(
            phi_per_band,
            n_bands,
            orders_arr,
            normalize=False,
        )
        A_geom = A_full[:, n_bands:]
        row_scale = _geometry_row_scaling(per_band_gradients, n_per_band)
        if row_scale is not None:
            A_geom = A_geom * row_scale[:, None]
        AW_geom = A_geom * w_eff[:, None]
        ATWA = AW_geom.T @ A_geom
        ATWy = AW_geom.T @ y_geom
        try:
            geom_coeffs = np.linalg.solve(ATWA, ATWy)
            geom_cov = np.linalg.inv(ATWA)
        except np.linalg.LinAlgError:
            geom_coeffs = np.zeros(n_extra, dtype=np.float64)
            geom_cov = None

        coeffs = np.zeros(n_bands + n_extra, dtype=np.float64)
        coeffs[:n_bands] = means
        coeffs[n_bands:] = geom_coeffs
        if geom_cov is None:
            return coeffs, None, wls_mode
        cov = np.zeros((n_bands + n_extra, n_bands + n_extra), dtype=np.float64)
        cov[n_bands:, n_bands:] = geom_cov
        geom_model_per_band = _split_per_band(A_geom @ geom_coeffs, n_per_band)
        for b in range(n_bands):
            cov[b, b] = _per_band_intercept_variance(
                intens_per_band[b],
                variances_per_band[b] if variances_per_band is not None else None,
                integrator,
                residuals_b=residuals_per_band[b] - geom_model_per_band[b],
            )
        return coeffs, cov, wls_mode

    A = build_joint_design_matrix_jagged_higher(
        phi_per_band,
        n_bands,
        orders_arr,
        normalize=False,
    ).astype(np.float64, copy=True)
    row_scale = _geometry_row_scaling(per_band_gradients, n_per_band)
    if row_scale is not None:
        A[:, n_bands:] *= row_scale[:, None]
    y = np.concatenate(intens_per_band) if n_total else np.empty(0)
    AW = A * w_eff[:, None]
    ATWA = AW.T @ A
    ATWy = AW.T @ y
    try:
        coeffs = np.linalg.solve(ATWA, ATWy)
        cov = np.linalg.inv(ATWA)
        return coeffs, cov, wls_mode
    except np.linalg.LinAlgError:
        fallback = np.zeros(n_bands + n_extra, dtype=np.float64)
        for b in range(n_bands):
            if intens_per_band[b].size:
                fallback[b] = float(np.mean(intens_per_band[b]))
        return fallback, None, wls_mode


def fit_first_and_second_harmonics_ref(
    angles: NDArray[np.float64],
    intens_ref: NDArray[np.float64],
    variances_ref: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]], bool]:
    """
    Reference-band-only fallback for ``harmonic_combination='ref'``.

    Wraps :func:`isoster.numba_kernels.build_harmonic_matrix` and the
    standard 5-param solve so the calling iteration loop sees the same
    coefficient layout as the joint solver: a ``(B + 4,)`` vector with
    placeholder ``I0_b = mean(intens_b)`` for every non-reference band.

    Returns
    -------
    coeffs : (5,)
        ``[I0_ref, A1, B1, A2, B2]``. Caller widens to ``(B + 4,)`` by
        filling per-band means.
    cov : (5, 5) or None
    wls_mode : bool
    """
    A = build_harmonic_matrix(angles)
    if variances_ref is not None:
        weights = 1.0 / variances_ref
        AW = A * weights[:, None]
        ATWA = AW.T @ A
        ATWy = AW.T @ intens_ref
        try:
            coeffs = np.linalg.solve(ATWA, ATWy)
            cov = np.linalg.inv(ATWA)
            return coeffs, cov, True
        except np.linalg.LinAlgError:
            return np.array([np.mean(intens_ref), 0.0, 0.0, 0.0, 0.0]), None, True
    try:
        coeffs, _residuals, _rank, _sv = np.linalg.lstsq(A, intens_ref, rcond=None)
        cov = np.linalg.inv(A.T @ A)
        return coeffs, cov, False
    except np.linalg.LinAlgError:
        return np.array([np.mean(intens_ref), 0.0, 0.0, 0.0, 0.0]), None, False


def evaluate_joint_model(
    angles: NDArray[np.float64],
    coeffs: NDArray[np.float64],
    n_bands: int,
    harmonic_orders: Optional[Sequence[int]] = None,
    band_scale: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """Evaluate the joint model intensities for every band at every angle.

    ``band_scale`` multiplies the *shared* block per band, leaving the per-band
    intercepts alone. It is required whenever the solve used the geometry
    parameterisation: there the fitted amplitude in band ``b`` is
    ``delta * grad_b``, so a single amplitude applied to every band does not
    reconstruct the model that was actually fitted. On an exactly solvable
    two-band ring with gradients -1 and -10, the true fitted model leaves a
    residual of 4e-14 while a pooled-amplitude reconstruction leaves 0.45.

    With ``harmonic_orders`` left at the default ``None`` (or empty), the
    model is the standard 5-parameter geometric form ``I0_b + A1·sin(φ)
    + B1·cos(φ) + A2·sin(2φ) + B2·cos(2φ)``. When orders are supplied,
    extra shared terms ``Σ A_n·sin(nφ) + B_n·cos(nφ)`` are added,
    matching the layout of :func:`fit_simultaneous_joint`. ``coeffs``
    must have shape ``(B + 4 + 2*len(harmonic_orders),)``.

    Returns shape ``(B, N)``: each row b is
    ``I0_b + A1·sin(φ) + B1·cos(φ) + A2·sin(2φ) + B2·cos(2φ)``.
    """
    A1, B1, A2, B2 = coeffs[n_bands], coeffs[n_bands + 1], coeffs[n_bands + 2], coeffs[n_bands + 3]
    geom = A1 * np.sin(angles) + B1 * np.cos(angles) + A2 * np.sin(2.0 * angles) + B2 * np.cos(2.0 * angles)
    if harmonic_orders:
        for j, n_order in enumerate(harmonic_orders):
            an = float(coeffs[n_bands + 4 + 2 * j])
            bn = float(coeffs[n_bands + 4 + 2 * j + 1])
            geom = geom + an * np.sin(int(n_order) * angles) + bn * np.cos(int(n_order) * angles)
    scale = None if band_scale is None else np.asarray(band_scale, dtype=np.float64)
    out = np.empty((n_bands, len(angles)), dtype=np.float64)
    for b in range(n_bands):
        out[b] = coeffs[b] + (geom if scale is None else scale[b] * geom)
    return out


# ---------------------------------------------------------------------------
# Per-band sigma clipping (decision D9)
# ---------------------------------------------------------------------------


def _per_band_sigma_clip(
    angles: NDArray[np.float64],
    phi: NDArray[np.float64],
    intens_per_band: NDArray[np.float64],
    variances_per_band: Optional[NDArray[np.float64]],
    sclip: float,
    nclip: int,
    sclip_low: Optional[float],
    sclip_high: Optional[float],
) -> Tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    Optional[NDArray[np.float64]],
    int,
]:
    """
    Per-band sigma clipping with shared-validity AND across bands.

    Each band is clipped independently against its own intensity
    statistics; the resulting per-band survivor masks are AND-ed and
    applied to angles, phi, and every band's intens/variance arrays.
    Reduces to the existing single-band clip when B=1.
    """
    n_bands, n_samples = intens_per_band.shape
    if nclip <= 0 or n_samples == 0:
        return angles, phi, intens_per_band, variances_per_band, 0

    keep = np.ones(n_samples, dtype=bool)
    for b in range(n_bands):
        # Use the existing single-band sigma_clip on (angles, intens_b)
        # to get an index mask back. sigma_clip returns clipped arrays,
        # not a mask, so we re-derive by tracking which samples survive
        # via index alignment.
        idx = np.arange(n_samples)
        clipped = sigma_clip(
            idx.astype(np.float64),
            intens_per_band[b].copy(),
            sclip=sclip,
            nclip=nclip,
            sclip_low=sclip_low,
            sclip_high=sclip_high,
        )
        idx_keep = clipped[0].astype(np.int64)
        survivor = np.zeros(n_samples, dtype=bool)
        survivor[idx_keep] = True
        keep &= survivor

    if keep.all():
        return angles, phi, intens_per_band, variances_per_band, 0

    n_clipped = int(n_samples - keep.sum())
    intens_clipped = intens_per_band[:, keep]
    variances_clipped: Optional[NDArray[np.float64]]
    variances_clipped = variances_per_band[:, keep] if variances_per_band is not None else None
    return angles[keep], phi[keep], intens_clipped, variances_clipped, n_clipped


def _per_band_sigma_clip_loose(
    phi_per_band: List[NDArray[np.float64]],
    intens_per_band: List[NDArray[np.float64]],
    variances_per_band: Optional[List[NDArray[np.float64]]],
    sclip: float,
    nclip: int,
    sclip_low: Optional[float],
    sclip_high: Optional[float],
) -> Tuple[
    List[NDArray[np.float64]],
    List[NDArray[np.float64]],
    Optional[List[NDArray[np.float64]]],
    int,
]:
    """
    Independent per-band sigma clipping for loose-validity (no AND across bands).

    Each band's clip uses only its own surviving samples; bands do not
    propagate clip rejections to each other (decision Q6 of the D9
    backport interview).
    """
    n_bands = len(intens_per_band)
    out_phi: List[NDArray[np.float64]] = []
    out_intens: List[NDArray[np.float64]] = []
    out_variances: Optional[List[NDArray[np.float64]]] = [] if variances_per_band is not None else None
    n_clipped_total = 0

    for b in range(n_bands):
        n_b = int(intens_per_band[b].size)
        if nclip <= 0 or n_b == 0:
            out_phi.append(phi_per_band[b])
            out_intens.append(intens_per_band[b])
            if out_variances is not None:
                out_variances.append(variances_per_band[b])  # type: ignore[index]
            continue
        idx = np.arange(n_b)
        clipped = sigma_clip(
            idx.astype(np.float64),
            intens_per_band[b].copy(),
            sclip=sclip,
            nclip=nclip,
            sclip_low=sclip_low,
            sclip_high=sclip_high,
        )
        idx_keep = clipped[0].astype(np.int64)
        keep = np.zeros(n_b, dtype=bool)
        keep[idx_keep] = True
        n_clipped_total += int(n_b - keep.sum())
        out_phi.append(phi_per_band[b][keep])
        out_intens.append(intens_per_band[b][keep])
        if out_variances is not None:
            out_variances.append(variances_per_band[b][keep])  # type: ignore[index]
    return out_phi, out_intens, out_variances, n_clipped_total


# ---------------------------------------------------------------------------
# Combined gradient (decision D10)
# ---------------------------------------------------------------------------


def _geometry_row_scaling(
    per_band_gradients: Optional[NDArray[np.float64]],
    samples_per_band: Sequence[int],
) -> Optional[NDArray[np.float64]]:
    """Per-row gradient factors that turn shared amplitudes into geometry steps.

    A common geometry step ``delta`` produces amplitude ``delta * grad_b`` in
    band ``b``, so scaling every *shared* design column by that band's gradient
    makes the shared free parameters the geometry steps themselves. The per-band
    intercept columns are never scaled — ``I0_b`` stays an intensity.

    Returns ``None`` when no gradients were supplied, so callers can skip the
    multiply entirely and stay byte-identical to the amplitude parameterisation.
    Non-finite gradients become 0.0: a band with no measurable radial gradient
    carries no geometric leverage, which is the correct contribution rather than
    a NaN that would poison the solve.
    """
    if per_band_gradients is None:
        return None
    gradients = np.asarray(per_band_gradients, dtype=np.float64).reshape(-1)
    gradients = np.where(np.isfinite(gradients), gradients, 0.0)
    return np.repeat(gradients, np.asarray(samples_per_band, dtype=np.intp))


def fit_first_and_second_harmonics_geometry(
    angles: NDArray[np.float64],
    intens_per_band: NDArray[np.float64],
    band_weights_arr: NDArray[np.float64],
    per_band_gradients: NDArray[np.float64],
    variances_per_band: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]], bool]:
    """Geometry-parameterised joint solve: shared parameters are geometry steps.

    The standard joint solver fits one shared *amplitude* across bands. But a
    common geometry step ``delta`` produces amplitude ``delta * grad_b`` in band
    ``b``, so a single shared amplitude is a misspecified model whenever the
    bands have different gradients: what it fits is ``delta`` times a
    weight-averaged gradient, which then has to be divided back out by a
    separately pooled gradient.

    Scaling each band's harmonic columns by ``grad_b`` instead makes the shared
    parameters the geometry steps themselves:

        y_{b,i} = I0_b + grad_b * (D1 sin p + E1 cos p + D2 sin 2p + E2 cos 2p)

    Three consequences, all of which remove a defect rather than trade one off:

    * No division by a pooled gradient, so no way for the two to disagree.
    * The effective weight on each geometry parameter becomes
      ``w_b * grad_b**2 / var_b`` — the minimum-variance weighting — instead of
      ``w_b / var_b``, which on real HSC data was measured close to *inverted*
      against the bands' information content (band g: 65% of the weight, 10% of
      the information).
    * The shared coefficients and the residual scatter end up in the same units,
      so the convergence comparison stops depending on a band's flux units.

    Returns the same ``(coeffs, cov, wls_mode)`` triple as
    :func:`fit_first_and_second_harmonics_joint`, with ``coeffs`` laid out as
    ``[I0_0, ..., I0_{B-1}, D1, E1, D2, E2]``. A band whose gradient is zero or
    non-finite contributes zero columns and therefore no geometry information,
    which is the correct behaviour: no measurable radial gradient means no
    geometric leverage. If *every* band is degenerate the normal equations are
    singular and the fallback path returns per-band means with zero geometry.
    """
    n_bands, n_samples = intens_per_band.shape
    gradients = np.asarray(per_band_gradients, dtype=np.float64).reshape(-1)
    gradients = np.where(np.isfinite(gradients), gradients, 0.0)

    w_band_per_row = np.repeat(band_weights_arr, n_samples)
    if variances_per_band is not None:
        w_eff = w_band_per_row / variances_per_band.reshape(n_bands * n_samples)
        wls_mode = True
    else:
        w_eff = w_band_per_row
        wls_mode = False

    design = build_joint_design_matrix(angles, n_bands).astype(np.float64, copy=True)
    # Scale only the four shared geometric columns, per band row-block. The
    # per-band intercept columns are untouched: I0_b is still an intensity.
    design[:, n_bands:] *= np.repeat(gradients, n_samples)[:, None]

    y = intens_per_band.reshape(n_bands * n_samples)
    design_weighted = design * w_eff[:, None]
    normal_matrix = design_weighted.T @ design
    normal_rhs = design_weighted.T @ y
    try:
        coeffs = np.linalg.solve(normal_matrix, normal_rhs)
        cov = np.linalg.inv(normal_matrix)
        return coeffs, cov, wls_mode
    except np.linalg.LinAlgError:
        fallback = np.zeros(n_bands + 4, dtype=np.float64)
        for b in range(n_bands):
            fallback[b] = float(np.mean(intens_per_band[b]))
        return fallback, None, wls_mode


def _ring_is_empty(data: MultiIsophoteData) -> bool:
    """True when no band has a usable ring.

    Under shared validity that is the intersection being empty. Under loose
    validity the isophote survives as long as *some* band has samples: a band
    fully masked at this radius must not discard the bands that are clean, which
    is the same rule the forced-photometry path applies.
    """
    if data.intens_per_band is not None:
        return all(arr.size == 0 for arr in data.intens_per_band)
    return data.intens.shape[1] == 0


def joint_gradient_pooling_weights(
    band_weights_arr: NDArray[np.float64],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    n_bands: int,
    band_indices: Optional[Sequence[int]] = None,
) -> NDArray[np.float64]:
    """Per-band weights for pooling gradients, matching the harmonic solve.

    The joint solve weights every sample by ``w_b / var_{b,i}``, so band ``b``
    contributes total weight ``W_b = w_b * sum_i (1 / var_{b,i})``. A common
    geometry step ``delta`` produces amplitude ``delta * grad_b`` in band ``b``,
    so the shared fitted amplitude is ``delta * sum(W_b grad_b) / sum(W_b)``.
    Dividing that by a gradient pooled with the *same* ``W_b`` returns ``delta``
    exactly; pooling with the bare ``w_b`` does not, and the error is not even
    one-signed — measured recoveries of 0.180 and 0.045 against a truth of 0.100
    at different band configurations.

    Under OLS there is no variance map, the solve weights by ``w_b`` alone, and
    this returns ``band_weights_arr`` unchanged.

    ``variances_per_band`` must be the **post-clipping** arrays handed to the
    solve. Taking them from the sampler's unfiltered ring would put the pooled
    gradient and the fitted amplitude back on different sample sets, which is
    the class of bug this whole exercise removes.

    ``band_indices`` lists the bands in the solve (under loose validity), and maps
    jagged entries to their position in the full band list. Every other band gets
    weight 0: a band dropped from the solve contributes nothing to the fitted
    amplitude, so it must not contribute to the gradient that divides it, nor to
    that gradient's error and the ``maxgerr`` test (C12). It used to keep its bare
    weight, which under variance maps outweighed the bands in the solve by the
    size of their inverse-variance sums.

    Exactness
    ---------
    The exactly-correct weight is ``sum_i w_b * sin^2(phi_i) / var_{b,i}``, which
    differs per harmonic when the variance varies *azimuthally within* a band —
    no single scalar can then be right for all of ``A1, B1, A2, B2`` at once.
    ``W_b`` as defined here is exact for shared angular coverage with
    azimuthally-uniform variance inside each band (the common case: bands differ
    in sky level, each band's own ring is uniform) and an approximation
    otherwise. See ``docs/10-multiband.md``, "Joint gradient weighting".
    """
    weights = np.array(band_weights_arr, dtype=np.float64, copy=True)
    if band_indices is not None:
        in_solve = np.zeros(weights.size, dtype=bool)
        in_solve[np.asarray(band_indices, dtype=np.intp)] = True
        weights[~in_solve] = 0.0
    if variances_per_band is None:
        return weights
    for position in range(len(variances_per_band)):
        var_b = variances_per_band[position]
        if var_b is None or np.size(var_b) == 0:
            continue
        b_idx = int(band_indices[position]) if band_indices is not None else position
        if b_idx >= n_bands:
            continue
        inverse_variance_sum = float(np.sum(1.0 / np.asarray(var_b, dtype=np.float64)))
        if np.isfinite(inverse_variance_sum) and inverse_variance_sum > 0.0:
            weights[b_idx] = float(band_weights_arr[b_idx]) * inverse_variance_sum
    return weights


def _compiled_ring_means(
    compiled, x0, y0, sma, eps, pa, use_eccentric_anomaly, use_variance, loose=False, clip=(0.0, 0.0, 0)
):
    """Per band (mean, variance of the mean, sample count) of a ring, from the compiled call.

    The numbers of ``_ring_statistic_and_variance`` with the mean integrator, bit
    for bit; ``None`` for an empty ring (under loose validity: no band has a
    sample). Without a variance map the variance is ``std**2 / n`` and the square
    is taken here, on a NumPy scalar, as that function takes it (see
    ``numba_kernels_mb.ring_statistics``). ``loose`` selects the loose-validity
    call (``compiled`` then holds its arguments), where each band has its own
    count and a band without samples gets ``(nan, inf, 0)``. ``clip`` is
    ``(clip_low, clip_high, nclip)``: the ring is clipped as the fitted ring is.
    """
    statistics = ring_statistics_loose if loose else ring_statistics
    count, means, mean_variances, scatters = statistics(
        *compiled,
        float(x0),
        float(y0),
        float(sma),
        float(eps),
        float(pa),
        use_eccentric_anomaly,
        float(clip[0]),
        float(clip[1]),
        int(clip[2]),
    )
    counts = [int(n) for n in count] if loose else [count] * len(means)
    if not any(counts):
        return None
    rows = []
    for b, n in enumerate(counts):
        if n == 0:
            rows.append((float("nan"), float("inf"), 0))
        elif use_variance:
            rows.append((float(means[b]), float(mean_variances[b]), n))
        else:
            rows.append((float(means[b]), float(scatters[b] ** 2 / n), n))
    return rows


def compute_joint_gradient(
    image_stack: NDArray[np.float64],
    masks_resolved: List[Optional[NDArray[np.float64]]],
    var_stack: Optional[NDArray[np.float64]],
    geometry: Dict[str, float],
    config: IsosterConfigMB,
    band_weights_arr: NDArray[np.float64],
    previous_gradient: Optional[float] = None,
    current_data: Optional[MultiIsophoteData] = None,
    pooling_weights: Optional[NDArray[np.float64]] = None,
    sampling_stack: Optional[NDArray[np.float64]] = None,
    interpolation_order: int = 1,
) -> Tuple[float, Optional[float], List[float], List[Optional[float]]]:
    """
    Compute one combined-scalar radial gradient from multiple bands.

    Mirrors the single-band ``compute_gradient`` refinement logic (M9):
    when the first joint gradient looks anomalous (relative error >= 0.3
    and it falls short of a third of the previous gradient), the annulus
    is resampled at 2x step and the longer baseline is used; runaway
    gradients (>= previous/3) are decayed to ``0.8 * previous_gradient``
    with the error cleared.

    ``pooling_weights`` are the per-band weights used to combine the per-band
    gradients into the joint scalar. They must match the weights each band
    carried in the harmonic solve whose coefficients this gradient will divide,
    because a common geometry step ``delta`` produces amplitude
    ``delta * grad_b`` in band ``b``, so the shared fitted amplitude is
    ``delta`` times the *weight-averaged* gradient. Pooling the gradient with
    different weights leaves the variance factors uncancelled: on an exactly
    solvable two-band ring with band-dependent variance, a truth of 0.100 was
    recovered as 0.180. See :func:`joint_gradient_pooling_weights`. ``None``
    falls back to ``band_weights_arr``, which is exactly right under OLS, where
    the solve also weights by ``w_b`` alone.

    ``current_data`` is the fitted ring as read, *before* clipping. Every ring,
    this one included, is sigma-clipped here with the fit's sclip, nclip,
    sclip_low and sclip_high, by the rule the solve used, so the gradient and the
    fitted amplitudes describe one sample set.

    Returns
    -------
    gradient_joint : float
        Weighted-mean gradient ``Σ W_b grad_b / Σ W_b``.
    gradient_error_joint : float or None
        ``sqrt(Σ W_b^2 σ_b^2 / (Σ W_b)^2)``, or None when no per-band
        errors are available.
    per_band_gradients : list[float]
        Length B. Each entry is ``grad_b`` (raw per-band gradient).
    per_band_gradient_errors : list[float|None]
        Length B. Each entry is ``σ_b`` (per-band gradient error) or None.
    """
    x0 = geometry["x0"]
    y0 = geometry["y0"]
    sma = geometry["sma"]
    eps = geometry["eps"]
    pa = geometry["pa"]
    # Sample the gradient rings the same way the harmonic solve sampled its own,
    # so the numerator and the denominator of every geometry correction describe
    # one sample set. Sampling shared-validity under loose validity also made a
    # single fully-masked band collapse the joint gradient to a sentinel.
    loose_validity = bool(config.loose_validity)
    # Both rings are sigma-clipped as the fitted ring is (per band, AND across
    # bands under shared validity; each band on its own under loose validity).
    # Until 1.6.0 neither was, so the gradient described a different sample set
    # from the clipped samples whose amplitudes it divides.
    clip_numpy = (config.sclip, config.nclip, config.sclip_low, config.sclip_high)
    clip_compiled = (
        float(config.sclip_low if config.sclip_low is not None else config.sclip),
        float(config.sclip_high if config.sclip_high is not None else config.sclip),
        int(config.nclip),
    )

    n_bands = image_stack.shape[0]
    # With numba and the mean, each ring is reduced to its per-band mean and the
    # variance of that mean in one compiled call (numba_kernels_mb.ring_statistics,
    # or ring_statistics_loose under loose validity), bit for bit the numbers the
    # separate calls below give. The median, an ellipticity outside [0, 1) and a
    # missing numba keep the separate calls.
    compiled = None
    if config.integrator != "median" and 0.0 <= eps < 1.0:
        if loose_validity and ring_statistics_loose is not None:
            compiled = compiled_loose_read_arguments(
                image_stack, masks_resolved, var_stack, sampling_stack, interpolation_order
            )
        elif not loose_validity and ring_statistics is not None:
            compiled = compiled_read_arguments(
                image_stack, masks_resolved, var_stack, sampling_stack, interpolation_order
            )

    def _ring_statistics(ring_sma, data=None):
        """Per band (mean, variance of the mean, sample count) on one clipped ring; ``None`` for an empty ring."""
        if data is None and compiled is not None:
            return _compiled_ring_means(
                compiled,
                x0,
                y0,
                ring_sma,
                eps,
                pa,
                bool(config.use_eccentric_anomaly),
                var_stack is not None,
                loose=loose_validity,
                clip=clip_compiled,
            )
        if data is None:
            data = extract_isophote_data_multi_prepared(
                image_stack,
                masks_resolved,
                var_stack,
                x0,
                y0,
                ring_sma,
                eps,
                pa,
                use_eccentric_anomaly=config.use_eccentric_anomaly,
                loose_validity=loose_validity,
                sampling_stack=sampling_stack,
                interpolation_order=interpolation_order,
            )
        if _ring_is_empty(data):
            return None
        if loose_validity:
            _, intens_bands, variance_bands, _ = _per_band_sigma_clip_loose(
                data.phi_per_band, data.intens_per_band, data.variances_per_band, *clip_numpy
            )
        else:
            _, _, intens_bands, variance_bands, _ = _per_band_sigma_clip(
                data.angles, data.phi, data.intens, data.variances, *clip_numpy
            )
        statistics = []
        for b in range(n_bands):
            intens_b = intens_bands[b]
            var_b = variance_bands[b] if variance_bands is not None else None
            # Each ring's uncertainty comes from the statistic the gradient
            # actually used, through the same shared helper as single-band
            # ``compute_gradient``.
            statistics.append((*_ring_statistic_and_variance(intens_b, var_b, config.integrator), intens_b.size))
        return statistics

    # The current ring (reusing the caller's samples when it has them).
    statistics_c = _ring_statistics(sma, current_data)
    if statistics_c is None:
        if previous_gradient is not None:
            return previous_gradient * 0.8, None, [], []
        return -1.0, None, [], []

    # The ring at sma + step (linear or geometric).
    if config.linear_growth:
        gradient_sma = sma + config.astep
    else:
        gradient_sma = sma * (1.0 + config.astep)

    statistics_g = _ring_statistics(gradient_sma)
    if statistics_g is None:
        if previous_gradient is not None:
            return previous_gradient * 0.8, None, [], []
        return -1.0, None, [], []

    delta_r = config.astep if config.linear_growth else sma * config.astep

    def _per_band_gradient(statistics_outer, delta_r_b):
        """Per-band two-point gradients and errors against the current ring.

        The retired code paired a reported median with the variance of an
        inverse-variance-weighted mean, which describes a different estimator,
        and under OLS it dropped the median's pi/2 penalty. An infinite ring
        variance means no usable uncertainty rather than an enormous one.
        """
        grads: List[float] = []
        errs: List[Optional[float]] = []
        for b in range(n_bands):
            mean_c, var_mean_c, size_c = statistics_c[b]
            mean_g, var_mean_g, size_g = statistics_outer[b]
            if size_c == 0 or size_g == 0:
                # This band has no usable ring at one of the two radii, while
                # others may. Contribute nothing rather than a NaN gradient.
                grads.append(float("nan"))
                errs.append(None)
                continue
            grads.append((mean_g - mean_c) / delta_r_b)
            if np.isfinite(var_mean_c) and np.isfinite(var_mean_g):
                errs.append(float(np.sqrt(var_mean_c + var_mean_g)) / delta_r_b)
            else:
                errs.append(None)
        return grads, errs

    pool_w = band_weights_arr if pooling_weights is None else np.asarray(pooling_weights, dtype=np.float64)

    def _pool(grads, errs):
        """Weight-combine per-band gradients into the joint scalar + error.

        gradient_joint = Σ W_b grad_b / Σ W_b
        σ²_joint = Σ W²_b σ²_b / (Σ W_b)²   (independent measurements)

        ``W_b`` is ``pooling_weights`` — the weight each band carried in the
        harmonic solve — not the bare band weight, so that the shared amplitude
        and this gradient describe the same weighted average of the bands. A
        band with weight 0 (outside the solve) is left out entirely, error
        included.
        """
        grad_arr = np.asarray(grads, dtype=np.float64)
        # Under loose validity a band can have no usable ring at this radius
        # while others do, or be dropped from the solve; either way it
        # contributes nothing rather than poisoning the sum.
        usable = np.isfinite(grad_arr) & (pool_w > 0.0)
        if not usable.any():
            return float("nan"), None
        weights = pool_w[usable]
        w_sum = float(weights.sum())
        if w_sum <= 0.0:
            return float("nan"), None
        grad = float(np.sum(weights * grad_arr[usable])) / w_sum
        contributing_errs = [e for e, keep in zip(errs, usable) if keep]
        if any(e is None for e in contributing_errs):
            return grad, None
        err_arr = np.array(contributing_errs, dtype=np.float64)
        var_joint = float(np.sum((weights**2) * (err_arr**2))) / (w_sum**2)
        return grad, float(np.sqrt(var_joint))

    per_band_grad, per_band_err = _per_band_gradient(statistics_g, delta_r)
    grad_joint, grad_err_joint = _pool(per_band_grad, per_band_err)
    if not np.isfinite(grad_joint):
        # No band in the solve has samples on both rings, though a band outside
        # it may: the case of an empty ring above.
        if previous_gradient is not None:
            return previous_gradient * 0.8, None, [], []
        return -1.0, None, [], []

    if previous_gradient is None:
        previous_gradient = grad_joint + grad_err_joint if grad_err_joint is not None else grad_joint

    # EFF-1 (single-band parity, review M9): when the first joint gradient
    # looks anomalous, resample at 2x step and use the longer baseline.
    relative_error = (
        abs(grad_err_joint / grad_joint)
        if (grad_err_joint is not None and grad_joint is not None and grad_joint != 0)
        else np.inf
    )
    need_second_gradient = (grad_joint >= (previous_gradient / 3.0)) and (relative_error >= 0.3)

    if need_second_gradient:
        if config.linear_growth:
            gradient_sma_2 = sma + 2 * config.astep
        else:
            gradient_sma_2 = sma * (1.0 + 2 * config.astep)
        statistics_g2 = _ring_statistics(gradient_sma_2)
        if statistics_g2 is not None:
            delta_r_2 = 2 * config.astep if config.linear_growth else sma * 2 * config.astep
            per_band_grad_2, per_band_err_2 = _per_band_gradient(statistics_g2, delta_r_2)
            grad_joint_2, grad_err_joint_2 = _pool(per_band_grad_2, per_band_err_2)
            if np.isfinite(grad_joint_2):
                per_band_grad, per_band_err = per_band_grad_2, per_band_err_2
                grad_joint, grad_err_joint = grad_joint_2, grad_err_joint_2

    # Runaway-gradient decay (single-band parity, review M9).
    if grad_joint >= (previous_gradient / 3.0):
        grad_joint = previous_gradient * 0.8
        grad_err_joint = None

    return grad_joint, grad_err_joint, per_band_grad, per_band_err


def compute_harmonic_gradient_mb(
    image_stack: NDArray[np.float64],
    masks_resolved: List[Optional[NDArray[np.float64]]],
    var_stack: Optional[NDArray[np.float64]],
    geometry: Dict[str, float],
    config: IsosterConfigMB,
    *,
    sampling_stack: Optional[NDArray[np.float64]] = None,
    interpolation_order: int = 1,
) -> List[Optional[float]]:
    """Per-band radial gradient at ``sma`` used to normalize a_n and b_n.

    Multi-band counterpart of :func:`isoster.fitting.compute_harmonic_gradient`,
    with the same definition: a centred difference between the rings just inside
    and just outside ``sma`` on the same ellipse, symmetric in log radius::

        (I_b(sma * (1 + r)) - I_b(sma / (1 + r))) / (sma * (1 + r) - sma / (1 + r))

    with ``r = astep`` for geometric steps and ``r = astep / sma`` for linear
    ones. It is the gradient of the harmonic normalization and of nothing else:
    the geometry steps, the ``maxgerr`` test, the geometry errors and the LSB
    lock keep the pooled one-sided gradient of :func:`compute_joint_gradient`,
    which is shallower than the slope at ``sma`` on any profile that flattens
    outward and made the harmonics too large.

    Both rings are read for all bands at once, in the validity mode of the fit
    (shared or loose), clipped as the fitted ring is, and reduced with a plain
    mean or median (``config.integrator``), as in single-band.

    Args:
        geometry: dict with keys {x0, y0, sma, eps, pa}; the reported ellipse.
        sampling_stack, interpolation_order: the ring-read kernel of the ring at
            ``sma`` (after :func:`ring_sampling_stack`); both rings use it.

    Returns:
        One entry per band: the gradient, or ``None`` when it is not a usable
        denominator (the band has no samples on one of the rings, or the result
        is not a finite negative number). The caller must then report that
        band's harmonics as not measured rather than fall back on another slope.
    """
    sma = geometry["sma"]
    relative_step = config.astep / sma if config.linear_growth else config.astep
    inner_sma, outer_sma = sma / (1.0 + relative_step), sma * (1.0 + relative_step)
    loose_validity = bool(config.loose_validity)
    n_bands = image_stack.shape[0]

    # As in compute_joint_gradient: one compiled call per ring where it applies,
    # here with the clipping of the fit. Under loose validity a band without
    # samples gets a NaN mean, as below.
    compiled = None
    statistics = ring_statistics_loose if loose_validity else ring_statistics
    if statistics is not None and config.integrator != "median" and 0.0 <= geometry["eps"] < 1.0:
        arguments = compiled_loose_read_arguments if loose_validity else compiled_read_arguments
        compiled = arguments(image_stack, masks_resolved, var_stack, sampling_stack, interpolation_order)

    ring_values = []
    for ring_sma in (inner_sma, outer_sma):
        if compiled is not None:
            _, means, _, _ = statistics(
                *compiled,
                float(geometry["x0"]),
                float(geometry["y0"]),
                float(ring_sma),
                float(geometry["eps"]),
                float(geometry["pa"]),
                bool(config.use_eccentric_anomaly),
                float(config.sclip_low if config.sclip_low is not None else config.sclip),
                float(config.sclip_high if config.sclip_high is not None else config.sclip),
                int(config.nclip),
            )
            ring_values.append([float(mean) for mean in means])
            continue
        data = extract_isophote_data_multi_prepared(
            image_stack,
            masks_resolved,
            var_stack,
            geometry["x0"],
            geometry["y0"],
            ring_sma,
            geometry["eps"],
            geometry["pa"],
            use_eccentric_anomaly=config.use_eccentric_anomaly,
            loose_validity=loose_validity,
            sampling_stack=sampling_stack,
            interpolation_order=interpolation_order,
        )
        clip = (config.sclip, config.nclip, config.sclip_low, config.sclip_high)
        if loose_validity:
            intens = _per_band_sigma_clip_loose(
                data.phi_per_band, data.intens_per_band, data.variances_per_band, *clip
            )[1]
        else:
            intens = _per_band_sigma_clip(data.angles, data.phi, data.intens, data.variances, *clip)[2]
        ring_values.append(
            [
                _ring_statistic_and_variance(intens[b], None, config.integrator)[0] if np.size(intens[b]) else np.nan
                for b in range(n_bands)
            ]
        )

    gradients = (np.array(ring_values[1]) - np.array(ring_values[0])) / (outer_sma - inner_sma)
    return [float(g) if np.isfinite(g) and g < 0 else None for g in gradients]


# ---------------------------------------------------------------------------
# Parameter errors from the joint covariance matrix
# ---------------------------------------------------------------------------


class _SolveRows(NamedTuple):
    """The rows of one joint solve, stacked over the bands that entered it.

    ``design`` holds the solved columns in the units of the reported coefficient
    vector (shared columns already multiplied by each band's ``band_scale``), and
    ``columns`` gives each column's position in that vector. ``weights`` are the
    row weights of the solve; ``variances`` the pixel variances when a variance map
    was given. ``row_band`` is the full-list band index of each row and
    ``solve_bands`` the bands in the solve, in row order. Without a variance map,
    ``band_noise`` and ``band_noise_rms`` are, per entry of ``solve_bands``, the
    band's noise variance estimated from its own samples in the two conventions of
    :func:`_noise_variance_from_residuals`; ``None`` with a variance map.
    """

    design: NDArray[np.float64]
    columns: NDArray[np.intp]
    weights: NDArray[np.float64]
    variances: Optional[NDArray[np.float64]]
    row_band: NDArray[np.intp]
    solve_bands: NDArray[np.intp]
    band_noise: Optional[NDArray[np.float64]]
    band_noise_rms: Optional[NDArray[np.float64]]


def _harmonic_columns(angles: NDArray[np.float64], harmonic_orders: Optional[Sequence[int]]) -> NDArray[np.float64]:
    """Shared design columns ``sin, cos, sin 2, cos 2`` then ``sin n, cos n`` per extra order."""
    columns = [np.sin(angles), np.cos(angles), np.sin(2.0 * angles), np.cos(2.0 * angles)]
    for n_order in harmonic_orders or []:
        columns.extend([np.sin(int(n_order) * angles), np.cos(int(n_order) * angles)])
    return np.column_stack(columns) if angles.size else np.empty((0, len(columns)), dtype=np.float64)


def _own_fit_residuals(
    angles: NDArray[np.float64],
    intens: NDArray[np.float64],
    harmonic_orders: Optional[Sequence[int]] = None,
    harmonic_columns: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], int]:
    """Residuals of one band's samples about that band's own harmonic fit, and its parameter count.

    The model is the one a single-band fit of these samples uses: an intercept, the
    first and second harmonics, and the extra orders ``harmonic_orders`` when the
    joint model carries them (``simultaneous_*``, ``shared``). Fitted to this band
    alone, so another band's noise or a shared term set by another band cannot
    leak into it. ``harmonic_columns`` reuses columns already built from
    ``angles`` and ``harmonic_orders``.
    """
    if harmonic_columns is None:
        harmonic_columns = _harmonic_columns(angles, harmonic_orders)
    design = np.hstack([np.ones((intens.size, 1)), harmonic_columns])
    n_params = design.shape[1]
    if intens.size <= n_params:
        return np.zeros_like(intens), n_params
    try:
        # The small normal-equation system is several times faster than lstsq
        # and exact enough for a residual; lstsq handles a singular ring.
        coeffs = np.linalg.solve(design.T @ design, design.T @ intens)
    except np.linalg.LinAlgError:
        coeffs = np.linalg.lstsq(design, intens, rcond=None)[0]
    return intens - design @ coeffs, n_params


def _noise_variance_from_residuals(
    residuals: NDArray[np.float64],
    n_params: int,
    floor: Optional[float] = None,
    rms_convention: bool = False,
) -> float:
    """``sum(r**2) / (N - n_params)``, or ``/ N`` under ``rms_convention``, then the floor.

    The first is the residual variance single-band uses for its geometry errors,
    the second the ``rms**2`` of its ``intens_err = rms/sqrt(N)``. ``0.0`` when no
    degree of freedom is left (the samples carry no information on the noise);
    ``floor`` is the ``sigma_bg**2`` floor.
    """
    dof = residuals.size if rms_convention else residuals.size - n_params
    variance = float(residuals @ residuals) / dof if dof > 0 else 0.0
    return _apply_variance_floor(variance, floor)


def _band_noise_variance(
    angles: NDArray[np.float64],
    intens: NDArray[np.float64],
    harmonic_orders: Optional[Sequence[int]] = None,
    floor: Optional[float] = None,
    rms_convention: bool = False,
) -> float:
    """Noise variance of one band's ring samples, for a fit without a variance map.

    The scatter of the samples about the band's own harmonic fit
    (:func:`_own_fit_residuals`), in the convention of
    :func:`_noise_variance_from_residuals`. Neither the residual of the joint model
    nor a variance pooled over bands will do. The pooled one gave every band the
    same error bar when their noise differed fortyfold (C1). The joint residual of
    a quiet band holds the misfit of shared terms that a noisy band set, whenever
    the band weights do not follow the noise: with OLS, noise 0.05 against 2.0, it
    made the quiet band's error 3.7 times its actual scatter.
    """
    residuals, n_params = _own_fit_residuals(angles, intens, harmonic_orders)
    return _noise_variance_from_residuals(residuals, n_params, floor, rms_convention)


def _solve_rings(
    angles: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    n_bands: int,
    band_indices: Optional[Sequence[int]] = None,
) -> List[Tuple[int, NDArray[np.float64], NDArray[np.float64], Optional[NDArray[np.float64]]]]:
    """``(band, angles, intensities, variances)`` of each band that has samples in a solve.

    Rectangular input (shared validity) is ``angles`` (N,) and ``intens_per_band``
    (B, N). Jagged input (loose validity) is one array per band *in the solve*,
    with ``band_indices`` giving each entry's position in the full band list.
    """
    if isinstance(intens_per_band, np.ndarray):
        shared_angles = np.asarray(angles, dtype=np.float64)
        rings = [
            (b, shared_angles, intens_per_band[b], None if variances_per_band is None else variances_per_band[b])
            for b in range(n_bands)
        ]
    else:
        rings = [
            (
                int(band_indices[p]) if band_indices is not None else p,
                np.asarray(angles[p], dtype=np.float64),
                np.asarray(intens_per_band[p], dtype=np.float64),
                None if variances_per_band is None else np.asarray(variances_per_band[p], dtype=np.float64),
            )
            for p in range(len(intens_per_band))
        ]
    return [ring for ring in rings if ring[2].size]


def _joint_solve_rows(
    angles: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    band_weights_arr: NDArray[np.float64],
    *,
    n_bands: int,
    coupled: bool = True,
    band_indices: Optional[Sequence[int]] = None,
    harmonic_orders: Optional[Sequence[int]] = None,
    band_scale: Optional[NDArray[np.float64]] = None,
    normalize: bool = False,
    floor: Union[None, float, NDArray[np.float64]] = None,
) -> _SolveRows:
    """Rebuild the weighted rows of a joint solve from its samples.

    Input layout as in :func:`_solve_rings`. A row's weight is the one the solve
    gave it: ``w_b``, divided by the pixel variance with a variance map, and by the
    band's sample count under ``normalize``
    (``loose_validity_band_normalization='per_band_count'``). ``harmonic_orders``
    adds the shared higher orders of ``simultaneous_*``. ``coupled=False`` is the
    solve without intercept columns (``fit_per_band_intens_jointly=False``).
    Without a variance map each band's noise is estimated from its own samples
    (:func:`_band_noise_variance`), floored at ``floor``: one variance for every band,
    or a ``(n_bands,)`` array with one per band (1.7.0).
    """
    rings = _solve_rings(angles, intens_per_band, variances_per_band, n_bands, band_indices)
    solve_bands = np.array([ring[0] for ring in rings], dtype=np.intp)
    n_shared = 4 + 2 * len(harmonic_orders or [])
    shared_blocks, weights, variances, row_band, band_noise, band_noise_rms = [], [], [], [], [], []
    for b, ring_angles, ring_intens, ring_variances in rings:
        harmonic = _harmonic_columns(ring_angles, harmonic_orders)
        shared_blocks.append(harmonic * (1.0 if band_scale is None else float(band_scale[b])))
        weight_b = float(band_weights_arr[b]) / (ring_intens.size if normalize else 1.0)
        if ring_variances is not None:
            weights.append(weight_b / ring_variances)
            variances.append(ring_variances)
        else:
            weights.append(np.full(ring_intens.size, weight_b))
            residuals, n_params = _own_fit_residuals(ring_angles, ring_intens, harmonic_columns=harmonic)
            band_floor = _band_floor(floor, b)
            band_noise.append(_noise_variance_from_residuals(residuals, n_params, band_floor))
            band_noise_rms.append(_noise_variance_from_residuals(residuals, n_params, band_floor, rms_convention=True))
        row_band.append(np.full(ring_intens.size, b, dtype=np.intp))
    shared = np.concatenate(shared_blocks) if shared_blocks else np.empty((0, n_shared))
    row_band_arr = np.concatenate(row_band) if row_band else np.empty(0, dtype=np.intp)
    shared_columns = np.arange(n_bands, n_bands + n_shared, dtype=np.intp)
    if coupled:
        indicators = (row_band_arr[:, None] == solve_bands[None, :]).astype(np.float64)
        design = np.hstack([indicators, shared])
        columns = np.concatenate([solve_bands, shared_columns])
    else:
        design, columns = shared, shared_columns
    return _SolveRows(
        design=design,
        columns=columns,
        weights=np.concatenate(weights) if weights else np.empty(0),
        variances=np.concatenate(variances) if variances else None,
        row_band=row_band_arr,
        solve_bands=solve_bands,
        band_noise=np.array(band_noise, dtype=np.float64) if band_noise else None,
        band_noise_rms=np.array(band_noise_rms, dtype=np.float64) if band_noise_rms else None,
    )


def _sandwich_covariance(
    design: NDArray[np.float64],
    weights: NDArray[np.float64],
    bread: NDArray[np.float64],
    row_noise: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Covariance of a weighted least-squares solution for any choice of weights.

    ``(A^T W A)^-1 (A^T W S W A) (A^T W A)^-1`` with ``S`` the noise variance of
    each row. ``(A^T W A)^-1`` alone is the covariance only when ``W`` is exactly
    ``S^-1``; with band weights other than 1 or the per-band-count normalization
    it is off by the weights' scale (C3). This form does not change when every
    weight is multiplied by the same factor.
    """
    scaled = design * (weights * np.sqrt(row_noise))[:, None]
    return bread @ (scaled.T @ scaled) @ bread


def _joint_coefficient_covariance(
    bread: Optional[NDArray[np.float64]],
    angles: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    band_weights_arr: NDArray[np.float64],
    *,
    n_bands: int,
    coupled: bool = True,
    band_indices: Optional[Sequence[int]] = None,
    harmonic_orders: Optional[Sequence[int]] = None,
    band_scale: Optional[NDArray[np.float64]] = None,
    normalize: bool = False,
    floor: Union[None, float, NDArray[np.float64]] = None,
    intercept_rms_convention: bool = False,
) -> Optional[NDArray[np.float64]]:
    """Covariance of a joint solve's coefficients, from each band's own noise.

    ``bread`` is the ``(A^T W A)^-1`` the solver returned, in the units and layout
    of ``coeffs`` (after the geometry rescale), with zero rows for bands dropped
    from the solve. The noise of each sample is its pixel variance when a
    variance map was given, and otherwise its band's own noise variance
    (:func:`_band_noise_variance`). The covariance is the sandwich
    (:func:`_sandwich_covariance`), so it is right for any band weights and for the
    per-band-count normalization, and it does not change when all weights are
    multiplied by one factor: the weights choose how the bands are combined, the
    noise sets the error.

    When the weights are the inverse variances times one common factor ``c``
    (variance maps, equal band weights, no count normalization) the sandwich is
    exactly ``c (A^T W A)^-1``, which is returned directly: the default
    variance-map fit keeps the covariance it always had, bit for bit.

    Without a variance map the noise is counted as single-band counts it for its
    geometry errors, ``sum(r**2)/(N - p)``. ``intercept_rms_convention=True``
    recounts it as ``sum(r**2)/N`` for the intercepts' own variances (the diagonal
    entries ``[b, b]``), the ``rms**2`` of single-band ``intens_err =
    rms/sqrt(N)``: on a complete ring a band's intercept error is then exactly that
    band's single-band ``intens_err``. No other entry changes.

    ``coupled=False`` (intercepts not co-fitted) replaces only the shared block;
    the band entries keep what the solver wrote there (the reported intensity
    errors of that mode are computed from each band's own ring statistic, in
    :func:`_best_iteration_row`). Arguments as in :func:`_joint_solve_rows`.
    Returns ``None`` when there is no ``bread`` or no sample.

    With numba this runs as one compiled call
    (``numba_kernels_mb.joint_error_covariance``), which agrees with the NumPy
    form :func:`_joint_coefficient_covariance_numpy` to rounding (and bit for bit
    in the variance-map shortcut). The NumPy form runs without numba, and for an
    own fit whose normal matrix is singular, which it solves by least squares.
    """
    if bread is None:
        return None
    if (
        variances_per_band is not None
        and coupled
        and not normalize
        and bread.shape[0] == n_bands + 4 + 2 * (0 if harmonic_orders is None else len(harmonic_orders))
        and _every_band_in_solve(intens_per_band, n_bands, band_indices)
    ):
        # The default with variance maps: when the band weights are equal too, the
        # shortcut below covers the whole matrix, w (A^T W A)^-1, bit for bit, and
        # needs none of the samples.
        weights = np.asarray(band_weights_arr, dtype=np.float64)[:n_bands]
        if np.all(weights == weights[0]):
            return bread * weights[0]
    if joint_error_covariance is not None:
        samples = _compiled_error_samples(angles, intens_per_band, variances_per_band, n_bands, band_indices)
        if samples is None:
            return None
        try:
            return joint_error_covariance(
                np.ascontiguousarray(bread, dtype=np.float64),
                *samples,
                np.ascontiguousarray(band_weights_arr, dtype=np.float64),
                np.ones(n_bands) if band_scale is None else np.ascontiguousarray(band_scale, dtype=np.float64),
                _NO_ORDERS
                if harmonic_orders is None or len(harmonic_orders) == 0
                else np.asarray(harmonic_orders, dtype=np.int64),
                variances_per_band is not None,
                bool(coupled),
                bool(normalize),
                _band_floor_array(floor, int(np.size(band_weights_arr))),
                bool(intercept_rms_convention),
            )
        except np.linalg.LinAlgError:
            pass  # a singular own fit: the NumPy form solves it by least squares
    return _joint_coefficient_covariance_numpy(
        bread,
        angles,
        intens_per_band,
        variances_per_band,
        band_weights_arr,
        n_bands=n_bands,
        coupled=coupled,
        band_indices=band_indices,
        harmonic_orders=harmonic_orders,
        band_scale=band_scale,
        normalize=normalize,
        floor=floor,
        intercept_rms_convention=intercept_rms_convention,
    )


def _band_floor_array(floor: Union[None, float, NDArray[np.float64]], n_bands: int) -> NDArray[np.float64]:
    """``floor`` as the ``(n_bands,)`` array the compiled error step reads, NaN for no floor."""
    if floor is None:
        return np.full(n_bands, np.nan)
    return np.ascontiguousarray(np.broadcast_to(np.asarray(floor, dtype=np.float64), (n_bands,)))


def _every_band_in_solve(
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    n_bands: int,
    band_indices: Optional[Sequence[int]] = None,
) -> bool:
    """Whether every one of the ``n_bands`` bands has samples in the solve, in band order.

    Rectangular input has them all as soon as the ring has a sample; jagged input
    when it has one non-empty entry per band and ``band_indices`` (if given) is
    ``0 .. n_bands - 1``.
    """
    if isinstance(intens_per_band, np.ndarray):
        return intens_per_band.shape[1] > 0
    return (
        len(intens_per_band) == n_bands
        and all(np.size(band_intens) for band_intens in intens_per_band)
        and (band_indices is None or all(int(band) == position for position, band in enumerate(band_indices)))
    )


#: Placeholders of the compiled error step: no variance map, no extra harmonic orders.
_NO_VARIANCES = np.empty((0, 0), dtype=np.float64)
_NO_ORDERS = np.empty(0, dtype=np.int64)


def _compiled_error_samples(
    angles: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    n_bands: int,
    band_indices: Optional[Sequence[int]] = None,
) -> Optional[
    Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]
]:
    """The samples of a solve in the layout of ``joint_error_covariance``, or ``None`` without any.

    Returns ``(angles, intens, variances, counts, solve_bands)``. Rectangular input
    (shared validity) passes through without a copy, its angles as one row shared
    by all bands. Jagged input (loose validity) is padded to one row per band; a
    band without samples is left out, as :func:`_solve_rings` leaves it out.
    """
    if isinstance(intens_per_band, np.ndarray):
        n_samples = intens_per_band.shape[1]
        if n_samples == 0:
            return None
        return (
            np.ascontiguousarray(angles, dtype=np.float64).reshape(1, n_samples),
            np.ascontiguousarray(intens_per_band, dtype=np.float64),
            _NO_VARIANCES if variances_per_band is None else np.ascontiguousarray(variances_per_band, dtype=np.float64),
            np.full(n_bands, n_samples, dtype=np.int64),
            np.arange(n_bands, dtype=np.int64),
        )
    sizes = [int(np.size(band_intens)) for band_intens in intens_per_band]
    kept = [position for position, size in enumerate(sizes) if size]
    if not kept:
        return None
    shape = (len(kept), max(sizes))
    angle_rows = np.zeros(shape)
    intens_rows = np.zeros(shape)
    # Padding of 1, never read: the kernel reads counts[p] entries of a row.
    variance_rows = _NO_VARIANCES if variances_per_band is None else np.ones(shape)
    for row, position in enumerate(kept):
        angle_rows[row, : sizes[position]] = angles[position]
        intens_rows[row, : sizes[position]] = intens_per_band[position]
        if variances_per_band is not None:
            variance_rows[row, : sizes[position]] = variances_per_band[position]
    counts = np.array([sizes[position] for position in kept], dtype=np.int64)
    solve_bands = np.array(
        [int(band_indices[position]) if band_indices is not None else position for position in kept], dtype=np.int64
    )
    return angle_rows, intens_rows, variance_rows, counts, solve_bands


def _joint_coefficient_covariance_numpy(
    bread: Optional[NDArray[np.float64]],
    angles: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    band_weights_arr: NDArray[np.float64],
    *,
    n_bands: int,
    coupled: bool = True,
    band_indices: Optional[Sequence[int]] = None,
    harmonic_orders: Optional[Sequence[int]] = None,
    band_scale: Optional[NDArray[np.float64]] = None,
    normalize: bool = False,
    floor: Union[None, float, NDArray[np.float64]] = None,
    intercept_rms_convention: bool = False,
) -> Optional[NDArray[np.float64]]:
    """NumPy form of :func:`_joint_coefficient_covariance`, the reference of its compiled call.

    Rebuilds the stacked rows of the solve (:func:`_joint_solve_rows`) and
    multiplies them out. Used without numba, and when the compiled call meets a
    singular own fit, which this form solves by least squares
    (:func:`_own_fit_residuals`).
    """
    if bread is None:
        return None
    solve_bands = np.array(
        [ring[0] for ring in _solve_rings(angles, intens_per_band, variances_per_band, n_bands, band_indices)],
        dtype=np.intp,
    )
    if solve_bands.size == 0:
        return None
    solve_weights = np.asarray(band_weights_arr, dtype=np.float64)[solve_bands]
    if variances_per_band is not None and not normalize and np.all(solve_weights == solve_weights[0]):
        # Checked before the rows are built: the default variance-map fit
        # needs nothing else.
        shared_columns = np.arange(n_bands, n_bands + 4 + 2 * len(harmonic_orders or []), dtype=np.intp)
        columns = np.concatenate([solve_bands, shared_columns]) if coupled else shared_columns
        block = np.ix_(columns, columns)
        covariance = bread.copy() if not coupled else np.zeros_like(bread)
        covariance[block] = bread[block] * solve_weights[0]
        return covariance
    rows = _joint_solve_rows(
        angles,
        intens_per_band,
        variances_per_band,
        band_weights_arr,
        n_bands=n_bands,
        coupled=coupled,
        band_indices=band_indices,
        harmonic_orders=harmonic_orders,
        band_scale=band_scale,
        normalize=normalize,
        floor=floor,
    )
    block = np.ix_(rows.columns, rows.columns)
    covariance = bread.copy() if not coupled else np.zeros_like(bread)
    if rows.variances is not None:
        covariance[block] = _sandwich_covariance(rows.design, rows.weights, bread[block], rows.variances)
        return covariance

    def per_row(band_values):
        values = np.zeros(n_bands, dtype=np.float64)
        values[rows.solve_bands] = band_values
        return values[rows.row_band]

    # The sandwich as L^T S L, with L = W A (A^T W A)^-1: L also gives the
    # intercepts' variances under the other noise count without a second build.
    influence = (rows.design @ bread[block]) * rows.weights[:, None]
    covariance[block] = influence.T @ (influence * per_row(rows.band_noise)[:, None])
    if intercept_rms_convention and coupled:
        n_solve = rows.solve_bands.size
        intercept = influence[:, :n_solve]
        covariance[rows.solve_bands, rows.solve_bands] = (intercept**2 * per_row(rows.band_noise_rms)[:, None]).sum(
            axis=0
        )
    return covariance


def _compute_parameter_errors_from_joint(
    coeffs: NDArray[np.float64],
    covariance: Optional[NDArray[np.float64]],
    *,
    n_bands: int,
    sma: float,
    eps: float,
    pa: float,
    gradient: float,
    gradient_error: Optional[float],
) -> Tuple[float, float, float, float]:
    """
    Map the covariance of the shared geometric coefficients into geometry errors.

    The shared coefficients (A1, B1, A2, B2) live at indices
    ``[n_bands : n_bands+4]`` of the joint coefficient vector, and ``covariance``
    must already be their covariance (:func:`_joint_coefficient_covariance`, or the
    scaled reference-band covariance in ``harmonic_combination='ref'``). Their
    variances feed the standard Jedrzejewski-1987 error propagation, identical to
    single-band. Returns (x0_err, y0_err, eps_err, pa_err); zeros when there is no
    covariance or no usable gradient.
    """
    # Zero or non-finite gradient only: a fixed floor such as 1e-10 is a flux
    # level, and in small flux units it zeroed the errors of real rings.
    if covariance is None or gradient is None or not np.isfinite(gradient) or gradient == 0:
        return 0.0, 0.0, 0.0, 0.0

    g_err_sq = gradient_error**2 if gradient_error is not None else 0.0
    g_sq = gradient**2

    try:
        errors = np.sqrt(np.diagonal(covariance))

        sig_a1_sq = float(errors[n_bands] ** 2)
        sig_b1_sq = float(errors[n_bands + 1] ** 2)
        sig_a2_sq = float(errors[n_bands + 2] ** 2)
        sig_b2_sq = float(errors[n_bands + 3] ** 2)

        a1 = float(coeffs[n_bands])
        b1 = float(coeffs[n_bands + 1])
        a2 = float(coeffs[n_bands + 2])
        b2 = float(coeffs[n_bands + 3])

        var_major = (sig_b1_sq + (b1**2 / g_sq) * g_err_sq) / g_sq
        var_minor = ((1.0 - eps) ** 2 / g_sq) * (sig_a1_sq + (a1**2 / g_sq) * g_err_sq)

        x0_err = float(np.sqrt(var_minor * np.sin(pa) ** 2 + var_major * np.cos(pa) ** 2))
        y0_err = float(np.sqrt(var_minor * np.cos(pa) ** 2 + var_major * np.sin(pa) ** 2))

        var_eps = (2.0 * (1.0 - eps) / (sma * gradient)) ** 2 * (sig_b2_sq + (b2**2 / g_sq) * g_err_sq)
        eps_err = float(np.sqrt(var_eps))

        if abs(eps) > np.finfo(float).resolution:
            denom = (1.0 - eps) ** 2 - 1.0
            if abs(denom) < 1e-10:
                denom = -1e-10
            var_pa = (2.0 * (1.0 - eps) / (sma * gradient * denom)) ** 2 * (sig_a2_sq + (a2**2 / g_sq) * g_err_sq)
            pa_err = float(np.sqrt(var_pa))
        else:
            pa_err = 0.0

        return x0_err, y0_err, eps_err, pa_err
    except (np.linalg.LinAlgError, ValueError) as e:
        warnings.warn(
            f"_compute_parameter_errors_from_joint failed: {e}. Returning zero errors.",
            RuntimeWarning,
            stacklevel=2,
        )
        return 0.0, 0.0, 0.0, 0.0


# ---------------------------------------------------------------------------
# Per-isophote multi-band fit
# ---------------------------------------------------------------------------


def _reported_covariance(
    *,
    config: IsosterConfigMB,
    n_bands: int,
    loose_validity: bool,
    use_ref_only: bool,
    eval_orders_in_loop: Optional[Sequence[int]],
    band_weights_arr: NDArray[np.float64],
    coeffs: NDArray[np.float64],
    cov_full: Optional[NDArray[np.float64]],
    wls_mode: bool,
    angles,
    phi_solve,
    intens_per_band,
    variances_per_band,
    surviving_idx,
    band_geometry_scale: NDArray[np.float64],
    ref_ols_var_residual: Optional[float],
    intercept_rms_convention: bool = False,
) -> Optional[NDArray[np.float64]]:
    """Covariance of the coefficients one iteration solved for, in the units of ``coeffs``.

    Reference mode fitted the geometry from the reference band alone, without band
    weights: its ``(A^T W A)^-1`` is the covariance under WLS, and under OLS it is
    scaled by that band's own residual variance (:func:`_reference_residual_variance`).
    Every joint mode goes through :func:`_joint_coefficient_covariance`, with the
    samples, weights and model of the solve that produced ``coeffs``;
    ``intercept_rms_convention`` as there.
    """
    if cov_full is None:
        return None
    if use_ref_only:
        if wls_mode:
            return cov_full
        if ref_ols_var_residual is None or not np.isfinite(ref_ols_var_residual):
            return None
        return cov_full * float(ref_ols_var_residual)
    return _joint_coefficient_covariance(
        cov_full,
        phi_solve if loose_validity else angles,
        intens_per_band,
        variances_per_band,
        band_weights_arr,
        n_bands=n_bands,
        coupled=config.fit_per_band_intens_jointly,
        band_indices=surviving_idx if loose_validity else None,
        harmonic_orders=eval_orders_in_loop,
        band_scale=band_geometry_scale,
        normalize=loose_validity and config.loose_validity_band_normalization == "per_band_count",
        floor=_sigma_bg_variance_floor(config),
        intercept_rms_convention=intercept_rms_convention,
    )


def _best_iteration_row(
    *,
    config,
    bands,
    sma,
    debug,
    loose_validity,
    use_ref_only,
    eval_orders_in_loop,
    band_weights_arr,
    x0,
    y0,
    eps,
    pa,
    coeffs,
    cov_full,
    wls_mode,
    grad_joint,
    grad_err_joint,
    per_band_grad,
    per_band_err,
    angles,
    phi_solve,
    intens_per_band,
    variances_per_band,
    model_per_band,
    surviving_idx,
    band_geometry_scale,
    ref_ols_var_residual,
    rms,
    actual_points,
    total_points,
    last_dropped_band_indices,
    last_intens_per_band_loose,
    last_variances_per_band_loose,
    last_phi_per_band_loose=None,
) -> Tuple[Dict[str, object], Optional[NDArray[np.float64]]]:
    """Output row of one iteration: geometry and its errors, per-band intensity, error and scatter.

    ``fit_isophote_mb`` records the arguments each time an iteration becomes the
    best so far and calls this once, when the ring ends, for the iteration it
    reports. Building the row at every improvement cost a tenth of a joint fit,
    and only the last one was ever used. The arguments are the values that
    iteration had; none of them is modified afterwards, so the row is the one
    that iteration would have written.

    Returns the row and the covariance its errors came from
    (:func:`_reported_covariance`), which the ``simultaneous_in_loop`` harmonics
    reuse.
    """
    n_bands = len(bands)
    # Without a variance map single-band reports intens_err = rms/sqrt(N), with
    # the squared residuals over N, and its geometry errors with them over N - p.
    # The fitted intercepts take the first count, the geometry the second, so a
    # complete ring reproduces both single-band numbers exactly.
    covariance = _reported_covariance(
        config=config,
        n_bands=n_bands,
        loose_validity=loose_validity,
        use_ref_only=use_ref_only,
        eval_orders_in_loop=eval_orders_in_loop,
        band_weights_arr=band_weights_arr,
        coeffs=coeffs,
        cov_full=cov_full,
        wls_mode=wls_mode,
        angles=angles,
        phi_solve=phi_solve,
        intens_per_band=intens_per_band,
        variances_per_band=variances_per_band,
        surviving_idx=surviving_idx,
        band_geometry_scale=band_geometry_scale,
        ref_ols_var_residual=ref_ols_var_residual,
        intercept_rms_convention=True,
    )
    if model_per_band is None:
        # The compiled iterations do not return the model; see fit_isophote_mb.
        if loose_validity:
            model_per_band = _loose_model_per_band(
                coeffs, last_phi_per_band_loose, n_bands, band_geometry_scale, eval_orders_in_loop
            )
        else:
            model_per_band = evaluate_joint_model(
                angles, coeffs, n_bands, harmonic_orders=eval_orders_in_loop, band_scale=band_geometry_scale
            )
    if config.compute_errors:
        x0_err, y0_err, eps_err, pa_err = _compute_parameter_errors_from_joint(
            coeffs,
            covariance,
            n_bands=n_bands,
            sma=sma,
            eps=eps,
            pa=pa,
            gradient=grad_joint,
            gradient_error=grad_err_joint if config.use_corrected_errors else None,
        )
    else:
        x0_err = y0_err = eps_err = pa_err = 0.0

    # Per-band reported intensity: use the joint coefficient I0_b
    # (which is the WLS / OLS-fitted background level for that
    # band along this isophote, parallel to single-band's `intens`).
    best_geometry = {
        "sma": sma,
        "x0": x0,
        "y0": y0,
        "eps": eps,
        "pa": pa,
        "x0_err": x0_err,
        "y0_err": y0_err,
        "eps_err": eps_err,
        "pa_err": pa_err,
        "rms": rms,
        "valid": True,
        "use_eccentric_anomaly": config.use_eccentric_anomaly,
        "tflux_e": float("nan"),
        "tflux_c": float("nan"),
        "npix_e": 0,
        "npix_c": 0,
    }
    ref_idx_for_err = bands.index(config.reference_band) if use_ref_only else -1
    # When the per-band intercept is computed post-fit (ref mode for
    # non-ref bands, or fit_per_band_intens_jointly=False for every
    # band), `intens_err_b` is the band's own SEM and does NOT flow
    # through the joint covariance (B3 regression).
    for b_idx, b in enumerate(bands):
        # Loose-validity dropped bands: NaN every per-band field.
        if loose_validity and b_idx in last_dropped_band_indices:
            best_geometry[f"intens_{b}"] = float("nan")
            best_geometry[f"intens_err_{b}"] = float("nan")
            best_geometry[f"rms_{b}"] = float("nan")
            for n_order in config.harmonic_orders:
                # NaN (not 0.0) so downstream consumers can detect
                # the drop — 0.0 reads as a real measurement (M5).
                best_geometry[f"a{int(n_order)}_{b}"] = float("nan")
                best_geometry[f"b{int(n_order)}_{b}"] = float("nan")
                best_geometry[f"a{int(n_order)}_err_{b}"] = float("nan")
                best_geometry[f"b{int(n_order)}_err_{b}"] = float("nan")
            if debug:
                for key in _PER_BAND_DEBUG_KEYS:
                    best_geometry[f"{key}_{b}"] = float("nan")
            continue
        intens_b = float(coeffs[b_idx])
        # Per-band rms from band b residuals; intens_err_b from the
        # diagonal of the solve's covariance at row b, or from the band's
        # own ring statistic (below).
        if loose_validity:
            band_intens_kept = (
                last_intens_per_band_loose[b_idx]
                if last_intens_per_band_loose is not None
                else np.empty(0, dtype=np.float64)
            )
            band_model_kept = model_per_band[b_idx]
            if band_intens_kept.size and band_intens_kept.size == band_model_kept.size:
                rms_b = float(np.std(band_intens_kept - band_model_kept))
            else:
                rms_b = float("nan")
        else:
            rms_b = float(np.std(intens_per_band[b_idx] - model_per_band[b_idx]))
        # A band's intensity error comes from its own ring statistic only
        # when the intercept did not flow through the joint solve. Loose
        # validity used to force that unconditionally, but the two are
        # independent: with `fit_per_band_intens_jointly=True` the jagged
        # solve still fits `I0_b` as a coupled parameter, and its
        # covariance is mapped back into `cov_full` for surviving bands.
        # Taking the direct SEM there ignored the coupling — a measured
        # ~31% underestimate under incomplete angular coverage. Bands
        # dropped at this isophote never reach here; they are NaN-filled
        # above.
        use_direct_sem = (not config.fit_per_band_intens_jointly) or (use_ref_only and b_idx != ref_idx_for_err)
        if use_direct_sem:
            # The reported intens_<b> is this band's own ring statistic,
            # not a joint-solve output, so its error comes from that same
            # statistic — an inverse-variance-weighted mean, a plain mean,
            # or a median. See _per_band_intercept_variance.
            if loose_validity:
                band_intens_kept = (
                    last_intens_per_band_loose[b_idx]
                    if last_intens_per_band_loose is not None
                    else np.empty(0, dtype=np.float64)
                )
                band_var_kept = (
                    last_variances_per_band_loose[b_idx] if last_variances_per_band_loose is not None else None
                )
            else:
                band_intens_kept = intens_per_band[b_idx]
                band_var_kept = variances_per_band[b_idx] if variances_per_band is not None else None
            if int(band_intens_kept.size) <= 0:
                intens_err_b = float("nan")
            else:
                # Without a variance map the scatter is that of the band's
                # samples about its own harmonic fit, the rms a single-band fit
                # of these samples reports. The joint model's residual would
                # carry shared terms another band set.
                band_angles = last_phi_per_band_loose[b_idx] if loose_validity else angles
                residuals_b = (
                    _own_fit_residuals(band_angles, band_intens_kept, eval_orders_in_loop)[0]
                    if band_angles is not None and np.size(band_angles) == band_intens_kept.size
                    else None
                )
                intens_err_b = float(
                    np.sqrt(
                        _per_band_intercept_variance(
                            band_intens_kept,
                            band_var_kept,
                            config.integrator,
                            residuals_b=residuals_b,
                            floor=_band_floor(_sigma_bg_variance_floor(config), b_idx),
                        )
                    )
                )
        elif covariance is not None:
            # A fitted intercept (coupled joint mode, or the reference band in
            # reference mode): its variance is the diagonal entry of the
            # covariance of the solve, built from each band's own noise.
            intens_err_b = float(np.sqrt(max(covariance[b_idx, b_idx], 0.0)))
        else:
            intens_err_b = float("nan")
        best_geometry[f"intens_{b}"] = intens_b
        best_geometry[f"intens_err_{b}"] = intens_err_b
        best_geometry[f"rms_{b}"] = rms_b
        # Harmonic deviation placeholders; computed post-hoc on
        # convergence below. Initialize to zeros for unconverged
        # exit paths (matches single-band convention).
        for n_order in config.harmonic_orders:
            best_geometry[f"a{int(n_order)}_{b}"] = 0.0
            best_geometry[f"b{int(n_order)}_{b}"] = 0.0
            best_geometry[f"a{int(n_order)}_err_{b}"] = 0.0
            best_geometry[f"b{int(n_order)}_err_{b}"] = 0.0
        if debug:
            grad_b = per_band_grad[b_idx] if b_idx < len(per_band_grad) else float("nan")
            err_b = per_band_err[b_idx] if b_idx < len(per_band_err) else None
            grad_r_err_b = (
                abs(err_b / grad_b) if (err_b is not None and grad_b is not None and grad_b != 0.0) else float("nan")
            )
            best_geometry[f"grad_{b}"] = float(grad_b)
            best_geometry[f"grad_error_{b}"] = float(err_b) if err_b is not None else float("nan")
            best_geometry[f"grad_r_error_{b}"] = float(grad_r_err_b)
            best_geometry[f"grad_harmonic_{b}"] = float("nan")
    best_geometry["ndata"] = actual_points
    best_geometry["nflag"] = total_points - actual_points
    if debug:
        # Stage-3 Stage-C: top-level joint gradient scalars, named like the
        # single-band ``grad`` / ``grad_error``. The multi-band lsb_auto_lock
        # trigger reads these (per S3: joint combined gradient). They pool the
        # bands, so with band_noise_normalization (1.7.0, the default) they are
        # in units of each band's noise (dimensionless), not in a flux unit:
        # tooling that reads ``iso['grad']`` as an intensity gradient (for
        # example to turn a normalized harmonic back into a raw amplitude) must
        # use the per-band ``grad_<b>`` or ``grad_harmonic_<b>`` instead.
        best_geometry["grad"] = float(grad_joint) if grad_joint is not None else float("nan")
        best_geometry["grad_error"] = float(grad_err_joint) if grad_err_joint is not None else float("nan")
    return best_geometry, covariance


def _loose_model_per_band(
    coeffs: NDArray[np.float64],
    phi_per_band: Optional[List[NDArray[np.float64]]],
    n_bands: int,
    band_scale: NDArray[np.float64],
    harmonic_orders: Optional[Sequence[int]] = None,
) -> List[NDArray[np.float64]]:
    """Each band's fitted model on its own kept angles, under loose validity.

    ``I0_b + s_b * (A1 sin + B1 cos + A2 sin 2phi + B2 cos 2phi)``, plus the
    shared higher orders of ``simultaneous_in_loop`` when ``harmonic_orders`` is
    given, with ``s_b = band_scale[b]``. A band without samples, or dropped at
    this ring (NaN intercept), gets an empty array.
    """
    A1c, B1c, A2c, B2c = (
        float(coeffs[n_bands]),
        float(coeffs[n_bands + 1]),
        float(coeffs[n_bands + 2]),
        float(coeffs[n_bands + 3]),
    )
    higher_terms = [
        (int(n_order), float(coeffs[n_bands + 4 + 2 * j]), float(coeffs[n_bands + 4 + 2 * j + 1]))
        for j, n_order in enumerate(harmonic_orders or [])
    ]
    phi_per_band = phi_per_band or []
    models: List[NDArray[np.float64]] = []
    for b_idx in range(n_bands):
        if b_idx >= len(phi_per_band) or phi_per_band[b_idx].size == 0 or np.isnan(coeffs[b_idx]):
            models.append(np.empty(0, dtype=np.float64))
            continue
        p_b = phi_per_band[b_idx]
        s_b = float(band_scale[b_idx])
        m_b = float(coeffs[b_idx]) + s_b * (
            A1c * np.sin(p_b) + B1c * np.cos(p_b) + A2c * np.sin(2.0 * p_b) + B2c * np.cos(2.0 * p_b)
        )
        for n_order, an, bn in higher_terms:
            m_b = m_b + s_b * (an * np.sin(n_order * p_b) + bn * np.cos(n_order * p_b))
        models.append(m_b)
    return models


def _stamp_n_valid_per_band(geom: Dict[str, object], bands: Sequence[str], counts: NDArray[np.int64]) -> None:
    """Stamp per-band surviving-sample counts (``n_valid_<b>``) onto a row.

    Also each band's usable fraction (1.6.0), ``usable_fraction_<b>``: the samples left
    after masking, the image edge and clipping over the sample positions of the full ring,
    the same rule as single-band ``usable_fraction``.
    """
    n_samples = ring_sample_count(float(geom["sma"]))  # type: ignore[arg-type]
    for b_idx, b in enumerate(bands):
        geom[f"n_valid_{b}"] = int(counts[b_idx])
        geom[f"usable_fraction_{b}"] = int(counts[b_idx]) / n_samples


def _empty_isophote_dict(
    sma: float,
    x0: float,
    y0: float,
    eps: float,
    pa: float,
    bands: Sequence[str],
    use_eccentric_anomaly: bool,
    stop_code: int,
    niter: int,
    debug: bool,
    harmonic_orders: Sequence[int] = (3, 4),
) -> Dict[str, object]:
    """Build a degenerate isophote row with NaN intensities for every band.

    ``harmonic_orders`` controls which per-band ``a{n}_<b>`` /
    ``b{n}_<b>`` (and matching ``_err``) columns get zero-initialized.
    Defaults to ``(3, 4)`` so existing call sites that do not yet thread
    the config through retain Stage-1 behavior.
    """
    row: Dict[str, object] = {
        "sma": sma,
        "x0": x0,
        "y0": y0,
        "eps": eps,
        "pa": pa,
        "x0_err": 0.0,
        "y0_err": 0.0,
        "eps_err": 0.0,
        "pa_err": 0.0,
        "rms": float("nan"),
        "stop_code": stop_code,
        "niter": niter,
        "valid": False,
        "use_eccentric_anomaly": use_eccentric_anomaly,
        "tflux_e": float("nan"),
        "tflux_c": float("nan"),
        "npix_e": 0,
        "npix_c": 0,
        "ndata": 0,
        "nflag": 0,
    }
    harmonic_keys = _per_band_harmonic_keys_for_orders(harmonic_orders)
    for b in bands:
        for key in _PER_BAND_INTENSITY_KEYS:
            row[f"{key}_{b}"] = float("nan")
        for key in harmonic_keys:
            row[f"{key}_{b}"] = 0.0
        if debug:
            for key in _PER_BAND_DEBUG_KEYS:
                row[f"{key}_{b}"] = float("nan")
        # D9 backport: per-band surviving-sample count (zero on the
        # degenerate "no fit" path).
        row[f"n_valid_{b}"] = 0
        row[f"usable_fraction_{b}"] = 0.0
    return row


def fit_isophote_mb(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    sma: float,
    start_geometry: Dict[str, float],
    config: IsosterConfigMB,
    going_inwards: bool = False,
    previous_geometry: Optional[Dict[str, float]] = None,
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]] = None,
    *,
    image_stack: Optional[NDArray[np.float64]] = None,
    masks_resolved: Optional[List[Optional[NDArray[np.float64]]]] = None,
    var_stack: Optional[NDArray[np.float64]] = None,
    sampling_stack: Optional[NDArray[np.float64]] = None,
    interpolation_order: int = 1,
) -> Dict[str, object]:
    """
    Fit a single multi-band isophote at the given semi-major axis.

    ``sampling_stack`` / ``interpolation_order`` are the ring-read kernel the
    driver prepared once with :func:`prepare_sampling_stack`; a standalone
    caller that passes neither gets the kernel ``config.sampling_interpolation``
    asks for, prepared here (one prefilter per call). The inner and outer
    bilinear fallbacks are applied per ring, as in single-band.

    Mirrors :func:`isoster.fitting.fit_isophote` but with the joint
    design-matrix solver, the combined-scalar radial gradient, per-band
    intensity / harmonic columns, and the experimental-feature reductions
    documented in the Stage-1 plan.
    """
    n_bands = len(config.bands)
    bands = list(config.bands)
    band_weights = config.resolved_band_weights()
    band_weights_arr = np.array([band_weights[b] for b in bands], dtype=np.float64)
    debug = bool(config.debug)

    # Pre-resolve image / mask / variance arrays once. The driver
    # passes pre-resolved arrays through to amortize the cost across
    # all isophote iterations; standalone callers (and the existing
    # tests) hit the resolver here instead.
    if image_stack is None or masks_resolved is None:
        image_stack, masks_resolved, var_stack = prepare_inputs(
            images,
            masks,
            variance_maps,
        )
    elif var_stack is None and variance_maps is not None:
        # Caller passed image_stack and masks but not var_stack: resolve.
        _, _, var_stack = prepare_inputs(images, masks, variance_maps)

    # Ring-read kernel: prepared by the driver, or here for a standalone call.
    if sampling_stack is None:
        sampling_stack, interpolation_order = prepare_sampling_stack(image_stack, config.sampling_interpolation)
    sampling_stack, interpolation_order = ring_sampling_stack(
        config, sma, image_stack, sampling_stack, interpolation_order
    )

    x0 = start_geometry["x0"]
    y0 = start_geometry["y0"]
    eps = start_geometry["eps"]
    pa = start_geometry["pa"]

    stop_code = 0
    niter = 0
    best_geometry: Optional[Dict[str, object]] = None
    # Arguments of _best_iteration_row for the best iteration so far; the row
    # itself (best_geometry) is built from them wherever the ring ends.
    best_row_inputs: Optional[Dict[str, object]] = None
    best_harmonic_inputs: Optional[Dict[str, object]] = None
    converged = False
    min_amplitude = float("inf")
    previous_gradient: Optional[float] = None
    lexceed = False

    if config.convergence_scaling == "sector_area":
        n_samples_for_scale = max(64, int(2.0 * np.pi * sma))
        angular_width = 2.0 * np.pi / n_samples_for_scale
        delta_sma_for_scale = sma * config.astep if not config.linear_growth else config.astep
        convergence_scale = max(1.0, sma * delta_sma_for_scale * angular_width)
    elif config.convergence_scaling == "sqrt_sma":
        convergence_scale = max(1.0, float(np.sqrt(sma)))
    else:
        convergence_scale = 1.0

    prev_geom = (x0, y0, eps, pa)
    stable_count = 0
    cached_gradient: Optional[float] = None
    cached_gradient_error: Optional[float] = None
    cached_per_band_grad: List[float] = []
    cached_per_band_grad_err: List[Optional[float]] = []
    no_improvement_count = 0

    last_per_band_grad: List[float] = []
    # Captures the most recent iteration's joint-solve coefficient vector
    # ``[I0_0, ..., I0_{B-1}, A1, B1, A2, B2]`` so the shared-mode post-hoc
    # higher-order refit can subtract the frozen geometric model. ``None``
    # while the loop has not yet reached the joint solver.
    last_joint_coeffs: Optional[NDArray[np.float64]] = None

    # ISOFIT and forced-photometry handling are out of scope; we always
    # fit a 5-param model in joint or ref form.
    min_points = 6 + n_bands  # Decision D9 for joint mode
    use_ref_only = config.harmonic_combination == "ref"

    loose_validity = bool(config.loose_validity)
    loose_normalize = config.loose_validity_band_normalization == "per_band_count"

    # Section 6: simultaneous_in_loop widens the joint solver every iteration
    # to (B*N, B + 4 + 2*L) where L = len(harmonic_orders). The geometry
    # update math reads coeffs[n_bands..n_bands+3] which is unchanged.
    simul_in_loop = config.multiband_higher_harmonics == "simultaneous_in_loop"
    tail_width = 4 + 2 * len(config.harmonic_orders) if simul_in_loop else 4
    eval_orders_in_loop = list(config.harmonic_orders) if simul_in_loop else None

    # Track the per-band surviving counts for the most recent iteration
    # so we can stamp ``n_valid_<b>`` on the result row.  Under shared
    # validity these all equal ``actual_points``; under loose validity
    # they reflect each band's own surviving count after the per-band
    # sigma clip.
    last_n_valid_per_band = np.zeros(n_bands, dtype=np.int64)
    # The same counts for the best iteration, the one the row reports. ``None``
    # until an iteration has been recorded; the last attempt's counts are
    # written then.
    best_n_valid_per_band: Optional[NDArray[np.int64]] = None
    # Bands dropped at the most recent isophote because they fell
    # below the per-band thresholds.  Empty under shared validity.
    last_dropped_band_indices: List[int] = []
    # Per-band kept arrays from the most recent iteration; needed by
    # the per-band intens_err path under loose validity.
    last_intens_per_band_loose: Optional[List[NDArray[np.float64]]] = None
    last_variances_per_band_loose: Optional[List[NDArray[np.float64]]] = None
    last_phi_per_band_loose: Optional[List[NDArray[np.float64]]] = None

    # --- Outer regularization (step damping) setup, once per isophote ---
    # Same rule as single-band ``isoster.fitting.fit_isophote``: outward rings
    # only, strength with an optional logistic ramp in
    # sma. Skipped under simultaneous_in_loop, whose wider joint solve has
    # no damping hook.
    outer_damp_on = False
    outer_damp_lambda = 0.0
    if config.use_outer_center_regularization and not going_inwards and not simul_in_loop:
        # Tolerances: the centre's is a fraction of sma; eps and PA are absolute.
        _tol = config.outer_reg_tolerance
        outer_damp_tau_center = float(_tol["center"]) * sma
        outer_damp_tau_eps = float(_tol["eps"])
        outer_damp_tau_pa = float(_tol["pa"])
        outer_damp_lambda = config.outer_reg_strength
        if config.outer_reg_sma_onset is not None:
            # Optional logistic ramp in sma; the width defaults to 0.4 * onset.
            _onset = config.outer_reg_sma_onset
            _width = config.outer_reg_sma_width if config.outer_reg_sma_width is not None else 0.4 * _onset
            outer_damp_lambda /= 1.0 + float(np.exp(-(sma - _onset) / _width))
        outer_damp_on = outer_damp_lambda >= 1e-6
    # The amplitude noise is only computed for fits that use a regularization.
    uses_amplitude_noise = outer_damp_on or config.use_central_regularization

    # The read, clipping, joint solve and residual scatter of an iteration run in
    # one compiled call (numba_kernels_mb.joint_ring_iteration) for the joint
    # solve with co-fitted intercepts under shared validity; every other setting
    # keeps the separate functions below, which are also the reference the
    # compiled call is tested against.
    kernel_images = None
    if (
        joint_ring_iteration is not None
        and not loose_validity
        and not use_ref_only
        and not simul_in_loop
        and config.fit_per_band_intens_jointly
    ):
        kernel_images = compiled_read_arguments(
            image_stack, masks_resolved, var_stack, sampling_stack, interpolation_order
        )
    compiled_iteration = kernel_images is not None
    kernel_clip_low = float(config.sclip_low if config.sclip_low is not None else config.sclip)
    kernel_clip_high = float(config.sclip_high if config.sclip_high is not None else config.sclip)
    kernel_unit_scale = np.ones(n_bands, dtype=np.float64)
    # Under loose validity the read and the per-band clipping of an iteration run
    # in one compiled call (numba_kernels_mb.loose_ring_samples), whose samples are
    # those of the separate calls bit for bit; a missing numba and masks the
    # compiled code cannot take keep the separate calls. For the settings the
    # compiled shared-validity iteration supports, the band-drop test, joint solve
    # and scatters join them (numba_kernels_mb.joint_ring_iteration_loose).
    loose_kernel_images = None
    if loose_validity and loose_ring_samples is not None:
        loose_kernel_images = compiled_loose_read_arguments(
            image_stack, masks_resolved, var_stack, sampling_stack, interpolation_order
        )
    loose_compiled_iteration = (
        loose_kernel_images is not None
        and joint_ring_iteration_loose is not None
        and not use_ref_only
        and not simul_in_loop
        and config.fit_per_band_intens_jointly
    )

    # Iteration 0 solves in geometry steps like every later iteration (1.6.0), with
    # per-band gradients measured on its own starting ellipse. It used to solve in
    # raw amplitudes, one harmonic shared in flux units by every band: on a clipped
    # ring the faint band's intercept then absorbed the bright band's harmonics
    # (393 times the truth at a flux ratio of 1e6), and that iteration's max_amp was
    # a different estimator from the later ones it was ranked against.
    # Reference mode solves one band and never rescales, so it needs no seed.
    seed_gradient = None
    if config.geometry_parameterized_solve and not use_ref_only:
        seed_gradient = compute_joint_gradient(
            image_stack,
            masks_resolved,
            var_stack,
            {"x0": x0, "y0": y0, "sma": sma, "eps": eps, "pa": pa},
            config,
            band_weights_arr,
            sampling_stack=sampling_stack,
            interpolation_order=interpolation_order,
        )
        last_per_band_grad = seed_gradient[2]
    # Without a variance map and with every band in the solve, the pooling weights
    # are the band weights, so the seed is the gradient iteration 0 would measure
    # after its solve, bit for bit: it is used as that gradient, at no extra cost.
    if seed_gradient is not None and var_stack is None and not loose_validity:
        cached_gradient, cached_gradient_error, cached_per_band_grad, cached_per_band_grad_err = seed_gradient
    reuse_seed_gradient = cached_gradient is not None

    for i in range(config.maxit):
        niter = i + 1
        # Set when this iteration's solve returned geometry steps rather than
        # amplitudes, so the pooled-gradient rescale below knows to run.
        solved_in_geometry_units = False
        # Per-band factor for reconstructing the fitted model; all ones unless
        # the solve ran in geometry units. See the rescale below.
        band_geometry_scale = np.ones(n_bands, dtype=np.float64)
        # Per-band gradients that turn the shared columns into geometry steps.
        # ``None`` keeps the amplitude parameterisation. The scaling needs a
        # gradient at solve time and the loop only produces one afterwards, so
        # the previous iteration's is used: these are slowly-varying nuisance
        # scale factors, not the estimand. Iteration 0 uses the seed measured on
        # its own ellipse before the loop. Threaded into *every* solver — shared and loose, joint
        # and decoupled, plain and simultaneous — so the parameterisation cannot
        # depend on which other options are set.
        geometry_gradients = (
            np.asarray(last_per_band_grad, dtype=np.float64)
            if (config.geometry_parameterized_solve and last_per_band_grad)
            else None
        )
        # Scatter used by the convergence test. Defaults to the reported `rms`
        # and is replaced by the variance-weighted form under WLS below.
        convergence_rms = float("nan")
        kernel_fit = None
        # Set when the geometry-step solution was converted back to amplitudes.
        geometry_rescaled = False
        # An ellipticity outside [0, 1) is left to the sampler, which rejects it.
        # The factors of _geometry_row_scaling: a band without a finite gradient
        # carries no geometric leverage.
        kernel_shared_scale = (
            kernel_unit_scale
            if geometry_gradients is None
            else np.where(np.isfinite(geometry_gradients), geometry_gradients, 0.0)
        )
        if compiled_iteration and 0.0 <= eps < 1.0:
            try:
                kernel_fit = joint_ring_iteration(
                    *kernel_images,
                    float(x0),
                    float(y0),
                    float(sma),
                    float(eps),
                    float(pa),
                    bool(config.use_eccentric_anomaly),
                    kernel_clip_low,
                    kernel_clip_high,
                    int(config.nclip),
                    band_weights_arr,
                    kernel_shared_scale,
                )
            except np.linalg.LinAlgError:
                kernel_fit = None  # singular fit: the separate functions handle it
        loose_samples = None
        loose_fit = None
        if loose_kernel_images is not None and 0.0 <= eps < 1.0:
            ring_arguments = (
                float(x0),
                float(y0),
                float(sma),
                float(eps),
                float(pa),
                bool(config.use_eccentric_anomaly),
                kernel_clip_low,
                kernel_clip_high,
                int(config.nclip),
            )
            if loose_compiled_iteration:
                try:
                    loose_fit = joint_ring_iteration_loose(
                        *loose_kernel_images,
                        *ring_arguments,
                        int(config.loose_validity_min_per_band_count),
                        float(config.loose_validity_min_per_band_frac),
                        band_weights_arr,
                        kernel_shared_scale,
                        loose_normalize,
                    )
                except np.linalg.LinAlgError:
                    loose_fit = None  # singular fit: the separate functions solve this iteration
            loose_samples = (
                loose_fit[:6] if loose_fit is not None else loose_ring_samples(*loose_kernel_images, *ring_arguments)
            )
        if kernel_fit is None and loose_samples is None:
            data = extract_isophote_data_multi_prepared(
                image_stack,
                masks_resolved,
                var_stack,
                x0,
                y0,
                sma,
                eps,
                pa,
                use_eccentric_anomaly=config.use_eccentric_anomaly,
                loose_validity=loose_validity,
                sampling_stack=sampling_stack,
                interpolation_order=interpolation_order,
            )
            total_points = data.valid_count

        if kernel_fit is not None:
            # The unclipped ring is not kept: the pooled gradient reads it again
            # (same samples) on the iterations that recompute it.
            data = None
            (
                angles,
                intens_per_band,
                kernel_variances,
                total_points,
                coeffs,
                cov_full,
                kernel_rms,
                kernel_weighted_rms,
            ) = kernel_fit
            phi = angles
            variances_per_band = kernel_variances if var_stack is not None else None
            wls_mode = var_stack is not None
            actual_points = len(angles)
            last_n_valid_per_band = np.full(n_bands, actual_points, dtype=np.int64)
            last_dropped_band_indices = []
            last_intens_per_band_loose = None
            last_variances_per_band_loose = None
            last_phi_per_band_loose = None
            surviving_idx = np.arange(n_bands)
            phi_solve = []
            intens_solve = []
            vars_solve = None
        elif loose_validity:
            if loose_samples is not None:
                # The unclipped ring is not kept: the pooled gradient reads it
                # again (same samples) on the iterations that recompute it.
                data = None
                sample_angles, sample_intens, sample_variances, n_valid_before_clip, n_kept, n_samples_tried = (
                    loose_samples
                )
                phi_pb = [sample_angles[b_idx, : n_kept[b_idx]] for b_idx in range(n_bands)]
                intens_pb = [sample_intens[b_idx, : n_kept[b_idx]] for b_idx in range(n_bands)]
                vars_pb = (
                    [sample_variances[b_idx, : n_kept[b_idx]] for b_idx in range(n_bands)]
                    if var_stack is not None
                    else None
                )
                total_points = int(np.sum(n_valid_before_clip))
            else:
                # Per-band independent sigma clip on jagged arrays.
                phi_pb, intens_pb, vars_pb, _n_clipped_loose = _per_band_sigma_clip_loose(
                    data.phi_per_band,  # type: ignore[arg-type]
                    data.intens_per_band,  # type: ignore[arg-type]
                    data.variances_per_band,
                    config.sclip,
                    config.nclip,
                    config.sclip_low,
                    config.sclip_high,
                )
                # M8: express total/actual in matching units under loose
                # validity — sums over bands. data.valid_count is the
                # intersection count; mixing it with the per-band kept sums
                # made nflag negative and left the fflag guard inert.
                total_points = int(np.sum(data.n_valid_per_band))
                n_samples_tried = data.n_samples
            n_valid_after_clip = np.array([int(p.size) for p in phi_pb], dtype=np.int64)
            # Per-band drop logic: a band falling below either the
            # absolute count or the fraction threshold is dropped from
            # the joint solve at this isophote.
            min_count = int(config.loose_validity_min_per_band_count)
            min_frac = float(config.loose_validity_min_per_band_frac)
            n_attempted = max(int(n_samples_tried), 1)
            surviving_mask = (
                loose_fit[6]  # the same test, made by the compiled call on the same counts
                if loose_fit is not None
                else np.array(
                    [(n_b >= min_count) and (n_b / n_attempted >= min_frac) for n_b in n_valid_after_clip], dtype=bool
                )
            )
            surviving_idx = np.where(surviving_mask)[0]
            dropped_idx_list: List[int] = [int(i_b) for i_b in range(n_bands) if not surviving_mask[i_b]]
            actual_points = int(n_valid_after_clip.sum())
            last_n_valid_per_band = n_valid_after_clip
            last_dropped_band_indices = dropped_idx_list
            last_intens_per_band_loose = intens_pb
            last_variances_per_band_loose = vars_pb
            last_phi_per_band_loose = phi_pb

            # Whole-isophote drop: fewer than 2 surviving bands means
            # the joint solve is meaningless.
            if surviving_idx.size < 2:
                if best_row_inputs is not None:
                    best_geometry, _ = _best_iteration_row(**best_row_inputs)
                    best_geometry["stop_code"] = 3
                    best_geometry["niter"] = niter
                    # M13: the end-of-fit n_valid_<b> stamping is bypassed
                    # on this early return.
                    _stamp_n_valid_per_band(
                        best_geometry,
                        bands,
                        last_n_valid_per_band if best_n_valid_per_band is None else best_n_valid_per_band,
                    )
                    return best_geometry
                stop_code = 3
                break

            # Subset jagged arrays to surviving bands.
            phi_solve = [phi_pb[i_b] for i_b in surviving_idx]
            intens_solve = [intens_pb[i_b] for i_b in surviving_idx]
            vars_solve = [vars_pb[i_b] for i_b in surviving_idx] if vars_pb is not None else None

            # The downstream code reads `intens_per_band` (rectangular)
            # to drive evaluate_joint_model + RMS + harmonic stamping.
            # Under loose validity these are jagged; we keep separate
            # lists and skip the rectangular evaluation path later.
            angles = phi_solve[0]  # placeholder for fflag check (unused)
            phi = phi_solve[0]
            intens_per_band = intens_solve  # type: ignore[assignment]
            variances_per_band = vars_solve  # type: ignore[assignment]
        else:
            # Per-band sigma clip + AND across bands (shared validity).
            angles, phi, intens_per_band, variances_per_band, _n_clipped = _per_band_sigma_clip(
                data.angles,
                data.phi,
                data.intens,
                data.variances,
                config.sclip,
                config.nclip,
                config.sclip_low,
                config.sclip_high,
            )
            actual_points = len(angles)
            last_n_valid_per_band = np.full(n_bands, actual_points, dtype=np.int64)
            last_dropped_band_indices = []
            last_intens_per_band_loose = None
            last_variances_per_band_loose = None
            last_phi_per_band_loose = None
            surviving_idx = np.arange(n_bands)
            phi_solve: List[NDArray[np.float64]] = []  # only used in loose path
            intens_solve: List[NDArray[np.float64]] = []
            vars_solve = None

        if total_points > 0 and actual_points < total_points * (1.0 - config.fflag):
            if best_row_inputs is not None:
                best_geometry, _ = _best_iteration_row(**best_row_inputs)
                best_geometry["stop_code"] = 1
                best_geometry["niter"] = niter
                # M13: the end-of-fit n_valid_<b> stamping is bypassed on
                # this early return.
                _stamp_n_valid_per_band(
                    best_geometry,
                    bands,
                    last_n_valid_per_band if best_n_valid_per_band is None else best_n_valid_per_band,
                )
                return best_geometry
            stop_code = 1
            break

        # In ref mode we use the reference band's intensity vector for the
        # 5-param solve; in joint mode we use the (B+4)-column joint solve.
        # Both modes share validation against `min_points`.
        ref_min_points = 6
        # Set by the reference-only solve below; stays None in joint mode, where
        # each band's own noise sets the scale (_joint_coefficient_covariance).
        ref_ols_var_residual: Optional[float] = None
        if use_ref_only:
            if actual_points < ref_min_points:
                stop_code = 3
                break
        else:
            if actual_points < min_points:
                stop_code = 3
                break

        if use_ref_only:
            ref_idx = bands.index(config.reference_band)
            if loose_validity:
                # The solve arrays hold surviving bands only, so locate the
                # reference band by position within them (review M1: indexing
                # by full-list position silently fit the wrong band or
                # crashed, and the lstsq failure was swallowed into zeroed
                # harmonics by fit_first_and_second_harmonics_ref).
                ref_positions = np.flatnonzero(surviving_idx == ref_idx)
                ref_pos = int(ref_positions[0]) if ref_positions.size else None
                if ref_pos is None or intens_solve[ref_pos].size < ref_min_points:
                    # Reference band dropped (or too few samples) at this
                    # isophote: the ref-mode solve is undefined — skip with
                    # a clear stop code instead of fitting the wrong band.
                    if best_row_inputs is not None:
                        best_geometry, _ = _best_iteration_row(**best_row_inputs)
                        best_geometry["stop_code"] = 3
                        best_geometry["niter"] = niter
                        # Stamped here like the other early returns, which
                        # bypass the end-of-fit n_valid_<b> stamping (M13).
                        _stamp_n_valid_per_band(
                            best_geometry,
                            bands,
                            last_n_valid_per_band if best_n_valid_per_band is None else best_n_valid_per_band,
                        )
                        return best_geometry
                    stop_code = 3
                    break
                angles_ref = phi_solve[ref_pos]
                intens_ref = intens_solve[ref_pos]
                variances_ref = vars_solve[ref_pos] if vars_solve is not None else None
            else:
                angles_ref = angles
                intens_ref = intens_per_band[ref_idx]
                variances_ref = variances_per_band[ref_idx] if variances_per_band is not None else None
            coeffs_ref, cov_ref, wls_mode = fit_first_and_second_harmonics_ref(angles_ref, intens_ref, variances_ref)
            # The geometry covariance below comes from this reference-only
            # solve, so its OLS scale must come from the same band's residuals.
            ref_ols_var_residual = (
                None
                if wls_mode
                else _reference_residual_variance(
                    angles_ref, intens_ref, coeffs_ref, _band_floor(_sigma_bg_variance_floor(config), ref_idx)
                )
            )
            # Widen ref coeffs to a full (B + 4,) layout so downstream
            # bookkeeping is uniform with joint mode. Per-band I0_b for
            # non-reference bands comes from the same reducer the decoupled
            # joint path uses, so under WLS it is the inverse-variance-weighted
            # mean whose variance `intens_err_<b>` already reports. A plain
            # `np.mean` here discarded the variance map the caller supplied and
            # left the value and its uncertainty describing different
            # estimators: on a heterogeneous map the reported error understated
            # the reported mean's own error tenfold. Dropped bands (loose
            # validity) stay NaN, matching the loose joint solver's widening
            # below. Ref mode cannot select `integrator='median'` — the config
            # validators exclude that combination — so this is always a mean.
            coeffs = np.zeros(n_bands + 4, dtype=np.float64)
            if loose_validity:
                coeffs[:n_bands] = np.nan
                means_solve = _per_band_mean_or_median_jagged(intens_solve, vars_solve, config.integrator)
                for new_idx, orig_idx in enumerate(surviving_idx):
                    coeffs[orig_idx] = float(means_solve[new_idx])
            else:
                coeffs[:n_bands] = _per_band_mean_or_median(intens_per_band, variances_per_band, config.integrator)
            coeffs[ref_idx] = float(coeffs_ref[0])
            coeffs[n_bands:] = coeffs_ref[1:5]
            # cov: only the harmonic block is meaningful in ref mode.
            if cov_ref is not None:
                cov_full = np.zeros((n_bands + 4, n_bands + 4), dtype=np.float64)
                # Per-band I0 diagonal stub variance, from the same helper that
                # produces `intens_err_<b>`, so the two cannot disagree. The
                # retired form (`mean(v)/N`, the unweighted mean's variance) was
                # a third opinion alongside the plain-mean value and the
                # inverse-variance error. Only the harmonic block is read
                # downstream, but a wrong number here is a trap for the next
                # reader.
                if loose_validity:
                    stub_bands = [
                        (
                            int(orig_idx),
                            intens_solve[new_idx],
                            vars_solve[new_idx] if vars_solve is not None else None,
                        )
                        for new_idx, orig_idx in enumerate(surviving_idx)
                    ]
                else:
                    stub_bands = [
                        (
                            b_idx,
                            intens_per_band[b_idx],
                            variances_per_band[b_idx] if variances_per_band is not None else None,
                        )
                        for b_idx in range(n_bands)
                    ]
                for b_idx, intens_b, var_b in stub_bands:
                    if b_idx == ref_idx:
                        cov_full[b_idx, b_idx] = float(cov_ref[0, 0])
                    else:
                        cov_full[b_idx, b_idx] = _per_band_intercept_variance(intens_b, var_b, config.integrator)
                cov_full[n_bands:, n_bands:] = cov_ref[1:5, 1:5]
            else:
                cov_full = None
        elif loose_validity:
            n_surviving = int(surviving_idx.size)
            surviving_weights = band_weights_arr[surviving_idx]
            # Geometry parameterisation, restricted to the bands in this solve.
            if geometry_gradients is not None:
                solve_gradients = np.asarray(geometry_gradients, dtype=np.float64)[surviving_idx]
                solved_in_geometry_units = True
            else:
                solve_gradients = None
            if loose_fit is not None:
                # Solved by the compiled call, widened to all bands already.
                coeffs, cov_full = loose_fit[7], loose_fit[8]
                wls_mode = var_stack is not None
            elif simul_in_loop:
                coeffs_sub, cov_sub, wls_mode = fit_simultaneous_joint_loose(
                    phi_solve,
                    intens_solve,
                    surviving_weights,
                    config.harmonic_orders,
                    vars_solve,
                    normalize=loose_normalize,
                    fit_per_band_intens_jointly=config.fit_per_band_intens_jointly,
                    integrator=config.integrator,
                    per_band_gradients=solve_gradients,
                )
            else:
                coeffs_sub, cov_sub, wls_mode = fit_first_and_second_harmonics_joint_loose(
                    phi_solve,
                    intens_solve,
                    surviving_weights,
                    vars_solve,
                    normalize=loose_normalize,
                    fit_per_band_intens_jointly=config.fit_per_band_intens_jointly,
                    integrator=config.integrator,
                    per_band_gradients=solve_gradients,
                )
            if loose_fit is None:
                # Widen the surviving-bands solution back to a full coefficient
                # vector with NaN for dropped bands. Trailing block is
                # (B+4) wide for the standard solver, (B+4+2L) for simultaneous.
                coeffs = np.full(n_bands + tail_width, np.nan, dtype=np.float64)
                for new_idx, orig_idx in enumerate(surviving_idx):
                    coeffs[orig_idx] = coeffs_sub[new_idx]
                coeffs[n_bands:] = coeffs_sub[n_surviving:]
                if cov_sub is not None:
                    # Review fix H2: widen the FULL surviving-bands covariance
                    # block (including the surviving-band cross-correlations
                    # cov_sub[i, j] for i ≠ j) into the full ``(n_bands +
                    # tail_width)``-square matrix. The previous version
                    # dropped the off-diagonals, which would silently bias
                    # downstream cross-band uncertainty propagation. Dropped
                    # bands stay at zero (their I0_b is NaN — no cov
                    # information to propagate). The geometric ↔ surviving-
                    # band cross-block (cov_sub[surviving rows, n_surviving:])
                    # is also preserved at the surviving bands' original-index
                    # rows / cols.
                    cov_full = np.zeros(
                        (n_bands + tail_width, n_bands + tail_width),
                        dtype=np.float64,
                    )
                    for new_i, orig_i in enumerate(surviving_idx):
                        for new_j, orig_j in enumerate(surviving_idx):
                            cov_full[orig_i, orig_j] = cov_sub[new_i, new_j]
                        # Cross-block: row orig_i (intercept) ↔ trailing geom.
                        cov_full[orig_i, n_bands:] = cov_sub[new_i, n_surviving:]
                        cov_full[n_bands:, orig_i] = cov_sub[n_surviving:, new_i]
                    # Trailing geometric block (shared across bands).
                    cov_full[n_bands:, n_bands:] = cov_sub[n_surviving:, n_surviving:]
                else:
                    cov_full = None
        else:
            if geometry_gradients is not None:
                solved_in_geometry_units = True
            if kernel_fit is not None:
                pass  # coeffs, cov_full and wls_mode come from the compiled call
            elif simul_in_loop:
                coeffs, cov_full, wls_mode = fit_simultaneous_joint(
                    angles,
                    intens_per_band,
                    band_weights_arr,
                    config.harmonic_orders,
                    variances_per_band,
                    fit_per_band_intens_jointly=config.fit_per_band_intens_jointly,
                    integrator=config.integrator,
                    per_band_gradients=geometry_gradients,
                )
            else:
                coeffs, cov_full, wls_mode = fit_first_and_second_harmonics_joint(
                    angles,
                    intens_per_band,
                    band_weights_arr,
                    variances_per_band,
                    fit_per_band_intens_jointly=config.fit_per_band_intens_jointly,
                    integrator=config.integrator,
                    per_band_gradients=geometry_gradients,
                )

        if cov_full is None:
            # The harmonic solve was singular and returned placeholder zeros,
            # which would pass the convergence test as a perfect ellipse. The
            # samples cannot constrain the model, the case of too few points
            # (single-band parity).
            stop_code = 3
            break

        A1 = float(coeffs[n_bands])
        B1 = float(coeffs[n_bands + 1])
        A2 = float(coeffs[n_bands + 2])
        B2 = float(coeffs[n_bands + 3])
        last_joint_coeffs = coeffs

        # Combined gradient.
        if (i == 0 and not reuse_seed_gradient) or (
            i > 0
            and (not config.use_lazy_gradient or no_improvement_count >= 3 or cached_gradient_error is None or lexceed)
        ):
            geom = {"x0": x0, "y0": y0, "sma": sma, "eps": eps, "pa": pa}
            # Pool the per-band gradients with the weights each band carried in
            # the harmonic solve above, using the post-clipping variances that
            # solve actually saw. Under OLS this reduces to band_weights_arr.
            #
            # Reference mode fits the harmonics from the reference band alone,
            # so that band's solve weight is 1 and every other band's is 0.
            # Expressing it as a one-hot pooling weight makes the geometry
            # denominator, the gradient error, the runaway check, the maxgerr
            # gate and the reported `grad` all describe the same band. Dividing
            # a reference-band coefficient by an all-band pooled gradient
            # recovered 0.182 against a truth of 0.100 — in OLS as well as WLS.
            if use_ref_only:
                pooling_weights = np.zeros(n_bands, dtype=np.float64)
                pooling_weights[bands.index(config.reference_band)] = 1.0
            else:
                pooling_weights = joint_gradient_pooling_weights(
                    band_weights_arr,
                    vars_solve if loose_validity else variances_per_band,
                    n_bands,
                    band_indices=surviving_idx if loose_validity else None,
                )
            grad_joint, grad_err_joint, per_band_grad, per_band_err = compute_joint_gradient(
                image_stack,
                masks_resolved,
                var_stack,
                geom,
                config,
                band_weights_arr,
                previous_gradient=previous_gradient,
                current_data=data,
                pooling_weights=pooling_weights,
                sampling_stack=sampling_stack,
                interpolation_order=interpolation_order,
            )
            cached_gradient = grad_joint
            cached_gradient_error = grad_err_joint
            cached_per_band_grad = per_band_grad
            cached_per_band_grad_err = per_band_err
            if no_improvement_count >= 3:
                no_improvement_count = 0
        else:
            grad_joint = cached_gradient
            grad_err_joint = cached_gradient_error
            per_band_grad = cached_per_band_grad
            per_band_err = cached_per_band_grad_err

        if solved_in_geometry_units and grad_joint is not None and np.isfinite(grad_joint):
            # Convert the geometry steps back into amplitude-equivalent
            # coefficients by multiplying by the same pooled gradient the
            # downstream geometry update divides by. That update then recovers
            # the fitted step exactly, and every consumer — max_amp, the
            # convergence test, the harmonic attachers, the covariance-based
            # geometry errors — keeps working unchanged in its own units. The
            # only thing that differs is the *value*, which now carries the
            # minimum-variance band weighting.
            geometry_rescaled = True
            scale = np.ones(coeffs.size, dtype=np.float64)
            # Every shared column was scaled by grad_b in the solve, including
            # the simultaneous higher-order block, so all of them come back.
            scale[n_bands:] = float(grad_joint)
            # The rescale puts the shared block in the units the geometry update
            # and error propagation expect, but band b's *fitted* amplitude is
            # delta*grad_b, not delta*grad_joint. Anything that reconstructs the
            # model needs this per-band factor, or the residuals it computes are
            # not the residuals of the fit that was performed.
            band_geometry_scale = np.ones(n_bands, dtype=np.float64)
            if geometry_gradients is not None and grad_joint:
                gradients_used = np.asarray(geometry_gradients, dtype=np.float64)
                band_geometry_scale = np.where(np.isfinite(gradients_used), gradients_used, 0.0) / float(grad_joint)
            coeffs = coeffs * scale
            if cov_full is not None:
                cov_full = cov_full * np.outer(scale, scale)
            A1 = float(coeffs[n_bands])
            B1 = float(coeffs[n_bands + 1])
            A2 = float(coeffs[n_bands + 2])
            B2 = float(coeffs[n_bands + 3])
            last_joint_coeffs = coeffs

        last_per_band_grad = per_band_grad

        if grad_err_joint is not None:
            previous_gradient = grad_joint

        if grad_joint == 0.0 or grad_joint is None:
            stop_code = -1
            break

        # Gradient-error gate (mirrors single-band behavior).
        gradient_relative_error: Optional[float]
        if grad_err_joint is not None and grad_joint < 0.0:
            gradient_relative_error = abs(grad_err_joint / grad_joint)
        else:
            gradient_relative_error = None
        if not going_inwards:
            if config.permissive_geometry and gradient_relative_error is None:
                pass
            elif gradient_relative_error is None or gradient_relative_error > config.maxgerr or grad_joint >= 0.0:
                if lexceed:
                    stop_code = -1
                    break
                lexceed = True

        # RMS of the joint model fit (per-band-stacked residuals).
        # Under loose validity, ``intens_per_band`` is a jagged list and
        # the bands sample at potentially different angles, so we
        # evaluate the model per band on each band's own *post-clip*
        # kept angles (must match the post-clip intensities; using the
        # pre-clip ``data.phi_per_band`` here silently produces shape
        # mismatches that turn the residual concat into NaN, which then
        # blocks the convergence test from ever firing).
        if loose_fit is not None and (geometry_rescaled or not solved_in_geometry_units):
            # The compiled call measured both scatters about the model it fitted,
            # as the shared-validity one does below; the model itself is evaluated
            # for the output row only (_best_iteration_row).
            model_per_band = None
            rms = float(loose_fit[9])
            if np.isfinite(loose_fit[10]):
                convergence_rms = float(loose_fit[10])
        elif loose_validity:
            model_per_band_loose = _loose_model_per_band(
                coeffs, last_phi_per_band_loose, n_bands, band_geometry_scale, eval_orders_in_loop
            )
            residual_chunks: List[NDArray[np.float64]] = []
            weight_chunks: List[NDArray[np.float64]] = []
            # Bands are skipped when empty, so chunk order is not band order.
            ref_chunk_index: Dict[int, int] = {}
            intens_post_clip = last_intens_per_band_loose or []
            for b_idx, m_b in enumerate(model_per_band_loose):
                if m_b.size == 0:
                    continue  # no samples, or dropped at this ring
                i_b = intens_post_clip[b_idx]
                # Both arrays now come from the same post-clip kept set
                # so the size match is guaranteed; the explicit check
                # is a defensive guard.
                if i_b.size == m_b.size:
                    ref_chunk_index[b_idx] = len(residual_chunks)
                    residual_chunks.append(i_b - m_b)
                    # Weight this band's residuals exactly as the solve weighted
                    # its data: the band weight, the per-sample inverse variance
                    # under WLS, and the per-band-count normalisation when it is
                    # enabled. Without this the jagged path compared a weighted
                    # amplitude against an unweighted scatter and the stopping
                    # decision moved with a band's flux units.
                    w_b = float(band_weights_arr[b_idx])
                    if loose_normalize and i_b.size:
                        w_b /= float(i_b.size)
                    var_b = vars_pb[b_idx] if vars_pb is not None else None
                    if var_b is not None and var_b.size == i_b.size:
                        weight_chunks.append(w_b / np.asarray(var_b, dtype=np.float64))
                    else:
                        weight_chunks.append(np.full(i_b.size, w_b, dtype=np.float64))
            rms = float(np.std(np.concatenate(residual_chunks))) if residual_chunks else float("nan")
            if residual_chunks:
                if use_ref_only:
                    # Reference mode drives geometry from one band, so only that
                    # band's residuals may decide when the fit stops. The
                    # rectangular branch already did this; the jagged branch
                    # pooled every band, which let a passive band's noise move
                    # the iteration count under loose validity.
                    ref_pos = ref_chunk_index.get(ref_idx)
                    if ref_pos is not None:
                        res_ref = residual_chunks[ref_pos]
                        w_ref = weight_chunks[ref_pos]
                        w_sum = float(np.sum(w_ref))
                        if np.isfinite(w_sum) and w_sum > 0.0:
                            convergence_rms = float(np.sqrt(np.sum(w_ref * res_ref**2) / w_sum))
                else:
                    res_all = np.concatenate(residual_chunks)
                    w_all = np.concatenate(weight_chunks)
                    w_sum = float(np.sum(w_all))
                    if np.isfinite(w_sum) and w_sum > 0.0:
                        convergence_rms = float(np.sqrt(np.sum(w_all * res_all**2) / w_sum))
            model_per_band = model_per_band_loose  # type: ignore[assignment]
        elif kernel_fit is not None and (geometry_rescaled or not solved_in_geometry_units):
            # The compiled call measured both scatters about the model it fitted.
            # (Without the rescale the separate code below evaluates the model
            # with unit band factors, which is what it then has to reproduce.)
            # The model itself is only needed for the output row, which
            # evaluates it for the one iteration it reports.
            model_per_band = None
            rms = float(kernel_rms)
            if np.isfinite(kernel_weighted_rms):
                convergence_rms = float(kernel_weighted_rms)
        else:
            model_per_band = evaluate_joint_model(
                angles,
                coeffs,
                n_bands,
                harmonic_orders=eval_orders_in_loop,
                band_scale=band_geometry_scale,
            )
            residuals_flat = (intens_per_band - model_per_band).reshape(-1)
            rms = float(np.std(residuals_flat))
            if use_ref_only:
                # Reference mode fits the harmonics from the reference band
                # alone, so the convergence comparison has to be against that
                # band's residuals. Pooling every band let a passive band's
                # noise decide when the fit stopped: holding the reference
                # image fixed and making another band noisy moved the iteration
                # count. `rms` stays the all-band diagnostic it is documented as.
                ref_residual = intens_per_band[ref_idx] - model_per_band[ref_idx]
                if variances_per_band is not None:
                    ref_weights = 1.0 / variances_per_band[ref_idx]
                    ref_weight_sum = float(np.sum(ref_weights))
                    if np.isfinite(ref_weight_sum) and ref_weight_sum > 0.0:
                        convergence_rms = float(np.sqrt(np.sum(ref_weights * ref_residual**2) / ref_weight_sum))
                else:
                    convergence_rms = float(np.std(ref_residual))
            elif variances_per_band is not None:
                # Convergence compares the shared harmonic amplitude — which the
                # solve produced under per-sample weights w_b/var_{b,i} — against
                # this scatter. An unweighted pooled scatter is in raw flux units
                # and is dominated by whichever band happens to carry the largest
                # numbers, so the comparison changed by a factor of 8 under a pure
                # change of one band's flux units. Weighting the scatter the same
                # way the solve weighted the data puts both sides in one unit
                # system. Reduces to the plain rms under OLS with equal band
                # weights, so the default path is untouched; `rms` itself is a
                # reported column and stays the physical ring dispersion.
                convergence_weights = np.repeat(
                    band_weights_arr, intens_per_band.shape[1]
                ) / variances_per_band.reshape(-1)
                weight_sum = float(np.sum(convergence_weights))
                if np.isfinite(weight_sum) and weight_sum > 0.0:
                    convergence_rms = float(np.sqrt(np.sum(convergence_weights * residuals_flat**2) / weight_sum))

        if not np.isfinite(convergence_rms):
            # No variance map: the solve weighted by band weight alone, which
            # the plain scatter already matches when those weights are equal.
            convergence_rms = rms

        harmonics = [A1, B1, A2, B2]
        if config.fix_center:
            harmonics[0] = 0.0
            harmonics[1] = 0.0
        if config.fix_pa:
            harmonics[2] = 0.0
        if config.fix_eps:
            harmonics[3] = 0.0
        max_idx = int(np.argmax(np.abs(harmonics)))
        max_amp = harmonics[max_idx]

        # 1-sigma error of a shared geometry harmonic amplitude on this ring:
        # root mean of the four geometry-harmonic variances of the joint
        # solve, read from the same covariance block and with the same OLS
        # scale as the reported geometry errors. It is in the units of
        # max_amp, and both regularizations are measured against it, which
        # makes them independent of the images' flux units.
        sigma_amp = 0.0
        if uses_amplitude_noise:
            n_ring_samples = sum(int(np.size(band_intens)) for band_intens in intens_per_band)
            if cov_full is not None and use_ref_only:
                # Reference mode: the reference band's own solve, exact under
                # WLS, scaled by that band's residual variance under OLS.
                sigma_amp = float(np.sqrt(np.mean(np.diagonal(cov_full)[n_bands : n_bands + 4])))
                if not wls_mode:
                    sigma_amp *= float(np.sqrt(ref_ols_var_residual)) if ref_ols_var_residual is not None else rms
            elif cov_full is not None:
                # The covariance the reported geometry errors come from: each
                # band's own noise, and independent of the overall weight scale.
                # Identical to (A^T W A)^-1 for variance maps with equal band
                # weights of 1.
                amplitude_covariance = _joint_coefficient_covariance(
                    cov_full,
                    phi_solve if loose_validity else angles,
                    intens_per_band,
                    variances_per_band,
                    band_weights_arr,
                    n_bands=n_bands,
                    coupled=config.fit_per_band_intens_jointly,
                    band_indices=surviving_idx if loose_validity else None,
                    harmonic_orders=eval_orders_in_loop,
                    band_scale=band_geometry_scale,
                    normalize=loose_normalize,
                    floor=_sigma_bg_variance_floor(config),
                )
                sigma_amp = (
                    float(np.sqrt(np.mean(np.diagonal(amplitude_covariance)[n_bands : n_bands + 4])))
                    if amplitude_covariance is not None
                    else rms * float(np.sqrt(2.0 / max(n_ring_samples, 1)))
                )
            else:
                sigma_amp = rms * float(np.sqrt(2.0 / max(n_ring_samples, 1)))

        # Central regularization: among the iterations of this ring, prefer
        # one whose geometry is close to the previous ring's. The penalty is
        # in amplitude-noise units, so multiply by sigma_amp to get flux
        # units. Zero when the feature is off, on the first isophote, or
        # above ~3x the threshold SMA.
        central_reg_penalty = _compute_central_regularization_penalty_mb(
            {"x0": x0, "y0": y0, "eps": eps, "pa": pa},
            previous_geometry,
            sma,
            config,
        )
        effective_amp = abs(max_amp) + sigma_amp * central_reg_penalty
        if effective_amp < min_amplitude:
            min_amplitude = effective_amp
            no_improvement_count = 0

            # The output row is built once, when the ring ends (_best_iteration_row).
            best_row_inputs = dict(
                config=config,
                bands=bands,
                sma=sma,
                debug=debug,
                loose_validity=loose_validity,
                use_ref_only=use_ref_only,
                eval_orders_in_loop=eval_orders_in_loop,
                band_weights_arr=band_weights_arr,
                x0=x0,
                y0=y0,
                eps=eps,
                pa=pa,
                coeffs=coeffs,
                cov_full=cov_full,
                wls_mode=wls_mode,
                grad_joint=grad_joint,
                grad_err_joint=grad_err_joint,
                per_band_grad=per_band_grad,
                per_band_err=per_band_err,
                angles=angles,
                phi_solve=phi_solve,
                intens_per_band=intens_per_band,
                variances_per_band=variances_per_band,
                model_per_band=model_per_band,
                surviving_idx=surviving_idx,
                band_geometry_scale=band_geometry_scale,
                ref_ols_var_residual=ref_ols_var_residual,
                rms=rms,
                actual_points=actual_points,
                total_points=total_points,
                last_dropped_band_indices=last_dropped_band_indices,
                last_intens_per_band_loose=last_intens_per_band_loose,
                last_variances_per_band_loose=last_variances_per_band_loose,
                last_phi_per_band_loose=last_phi_per_band_loose,
            )
            # The samples and the solve of this iteration. The harmonics of the
            # reported ellipse are measured from them after the loop, so they
            # belong to the same iteration as the geometry and the intensities.
            best_n_valid_per_band = last_n_valid_per_band
            best_jagged = loose_validity and last_intens_per_band_loose is not None
            best_harmonic_inputs = dict(
                coeffs=last_joint_coeffs,
                angles=(last_phi_per_band_loose or []) if best_jagged else angles,
                intens=last_intens_per_band_loose if best_jagged else intens_per_band,
                variances=last_variances_per_band_loose if best_jagged else variances_per_band,
                jagged=best_jagged,
                band_scale=band_geometry_scale,
                dropped=set(last_dropped_band_indices),
                gradient_relative_error=gradient_relative_error,
                per_band_grad=per_band_grad,
                per_band_err=per_band_err,
            )
        else:
            no_improvement_count += 1

        # Effective rms for convergence check (decision D17 — sigma_bg honored
        # in multi-band even though variance maps already encode pixel noise).
        # Under WLS this is the variance-weighted scatter, so the convergence
        # comparison stops depending on a band's flux units; identical to `rms`
        # under OLS with equal band weights.
        # Floor the *weighted* scatter. Flooring `rms` here silently undid the
        # weighting whenever sigma_bg was set. The floor is sigma_bg itself, a
        # per-sample noise like the scatter (1.6.0, C20; sigma_bg / sqrt(N) before,
        # which rarely acted).
        # A per-band sigma_bg (1.7.0) is pooled like the scatter (_convergence_sigma_bg).
        effective_rms = (
            convergence_rms
            if config.sigma_bg is None
            else max(convergence_rms, _convergence_sigma_bg(config, band_weights_arr))
        )

        if abs(max_amp) < config.conver * convergence_scale * effective_rms and i >= config.minit:
            stop_code = 0
            converged = True
            break

        # Geometry update (Jedrzejewski-1987, joint gradient denominator).
        damping = config.geometry_damping
        if grad_err_joint is not None and abs(grad_joint) > 0.0:
            grad_snr = abs(grad_joint / grad_err_joint)
            snr_damping = float(np.clip(grad_snr / 3.0, 0.1, 1.0))
            damping *= snr_damping

        if outer_damp_on:
            # sigma_amp / tolerance: multiplied by a step-per-amplitude coefficient it
            # gives (1-sigma uncertainty of the parameter) / (its tolerance).
            reg_center = sigma_amp / outer_damp_tau_center
            reg_eps = sigma_amp / outer_damp_tau_eps
            reg_pa = sigma_amp / outer_damp_tau_pa

        if config.geometry_update_mode == "simultaneous":
            # All four parameters update each iteration.
            if not config.fix_center:
                coeff_c_minor = (1.0 - eps) / grad_joint
                coeff_c_major = 1.0 / grad_joint
                aux_minor = -A1 * coeff_c_minor * damping
                aux_major = -B1 * coeff_c_major * damping
                if outer_damp_on:
                    alpha_minor = _tikhonov_alpha(coeff_c_minor * reg_center, outer_damp_lambda)
                    alpha_major = _tikhonov_alpha(coeff_c_major * reg_center, outer_damp_lambda)
                    aux_minor = (1.0 - alpha_minor) * aux_minor
                    aux_major = (1.0 - alpha_major) * aux_major
                if config.clip_max_shift is not None:
                    max_iter_shift = max(config.clip_max_shift, 0.05 * sma)
                    shift_len = float(np.sqrt(aux_minor**2 + aux_major**2))
                    if shift_len > max_iter_shift:
                        scale = max_iter_shift / shift_len
                        aux_minor *= scale
                        aux_major *= scale
                x0 += -aux_minor * np.sin(pa) + aux_major * np.cos(pa)
                y0 += aux_minor * np.cos(pa) + aux_major * np.sin(pa)
            if not config.fix_pa:
                denom = (1.0 - eps) ** 2 - 1.0
                if abs(denom) < 1e-10:
                    denom = -1e-10
                coeff_pa = 2.0 * (1.0 - eps) / sma / grad_joint / denom
                pa_corr = A2 * coeff_pa * damping
                if outer_damp_on:
                    alpha_pa = _tikhonov_alpha(coeff_pa * reg_pa, outer_damp_lambda)
                    pa_corr = (1.0 - alpha_pa) * pa_corr
                if config.clip_max_pa is not None:
                    pa_corr = float(np.clip(pa_corr, -config.clip_max_pa, config.clip_max_pa))
                pa = (pa + pa_corr) % np.pi
            if not config.fix_eps:
                coeff_eps = 2.0 * (1.0 - eps) / sma / grad_joint
                eps_corr = B2 * coeff_eps * damping
                if outer_damp_on:
                    alpha_eps = _tikhonov_alpha(coeff_eps * reg_eps, outer_damp_lambda)
                    eps_corr = (1.0 - alpha_eps) * eps_corr
                if config.clip_max_eps is not None:
                    eps_corr = float(np.clip(eps_corr, -config.clip_max_eps, config.clip_max_eps))
                eps = min(eps - eps_corr, 0.95)
                if eps < 0.0:
                    eps = min(-eps, 0.95)
                    pa = (pa + np.pi / 2) % np.pi
                if eps == 0.0:
                    eps = 0.05
        else:
            # 'largest' mode: update only the geometry parameter with the
            # largest |harmonic|.
            if max_idx == 0 and not config.fix_center:
                coeff = (1.0 - eps) / grad_joint
                aux = -max_amp * coeff * damping
                if outer_damp_on:
                    alpha = _tikhonov_alpha(coeff * reg_center, outer_damp_lambda)
                    aux = (1.0 - alpha) * aux
                if config.clip_max_shift is not None:
                    aux = float(np.clip(aux, -config.clip_max_shift, config.clip_max_shift))
                x0 -= aux * np.sin(pa)
                y0 += aux * np.cos(pa)
            elif max_idx == 1 and not config.fix_center:
                coeff = 1.0 / grad_joint
                aux = -max_amp * coeff * damping
                if outer_damp_on:
                    alpha = _tikhonov_alpha(coeff * reg_center, outer_damp_lambda)
                    aux = (1.0 - alpha) * aux
                if config.clip_max_shift is not None:
                    aux = float(np.clip(aux, -config.clip_max_shift, config.clip_max_shift))
                x0 += aux * np.cos(pa)
                y0 += aux * np.sin(pa)
            elif max_idx == 2 and not config.fix_pa:
                denom = (1.0 - eps) ** 2 - 1.0
                if abs(denom) < 1e-10:
                    denom = -1e-10
                coeff = 2.0 * (1.0 - eps) / sma / grad_joint / denom
                pa_corr = max_amp * coeff * damping
                if outer_damp_on:
                    alpha = _tikhonov_alpha(coeff * reg_pa, outer_damp_lambda)
                    pa_corr = (1.0 - alpha) * pa_corr
                if config.clip_max_pa is not None:
                    pa_corr = float(np.clip(pa_corr, -config.clip_max_pa, config.clip_max_pa))
                pa = (pa + pa_corr) % np.pi
            elif max_idx == 3 and not config.fix_eps:
                coeff = 2.0 * (1.0 - eps) / sma / grad_joint
                eps_corr = max_amp * coeff * damping
                if outer_damp_on:
                    alpha = _tikhonov_alpha(coeff * reg_eps, outer_damp_lambda)
                    eps_corr = (1.0 - alpha) * eps_corr
                if config.clip_max_eps is not None:
                    eps_corr = float(np.clip(eps_corr, -config.clip_max_eps, config.clip_max_eps))
                eps = min(eps - eps_corr, 0.95)
                if eps < 0.0:
                    eps = min(-eps, 0.95)
                    pa = (pa + np.pi / 2) % np.pi
                if eps == 0.0:
                    eps = 0.05

        if config.geometry_convergence and i >= config.minit:
            gx0, gy0, geps, gpa = prev_geom
            delta_x0 = abs(x0 - gx0) / max(sma, 1.0)
            delta_y0 = abs(y0 - gy0) / max(sma, 1.0)
            delta_eps = abs(eps - geps)
            delta_pa_raw = abs(pa - gpa)
            delta_pa = min(delta_pa_raw, np.pi - delta_pa_raw) / np.pi
            max_delta = max(delta_x0, delta_y0, delta_eps, delta_pa)
            if max_delta < config.geometry_tolerance:
                stable_count += 1
            else:
                stable_count = 0
            if stable_count >= config.geometry_stable_iters:
                stop_code = 0
                converged = True
                break

        prev_geom = (x0, y0, eps, pa)

    # Wrap up.
    best_covariance: Optional[NDArray[np.float64]] = None
    if best_row_inputs is not None:
        best_geometry, best_covariance = _best_iteration_row(**best_row_inputs)
    if best_geometry is None:
        best_geometry = _empty_isophote_dict(
            sma,
            x0,
            y0,
            eps,
            pa,
            bands,
            config.use_eccentric_anomaly,
            stop_code if stop_code != 0 else 2,
            niter,
            debug,
            harmonic_orders=config.harmonic_orders,
        )

    if niter >= config.maxit and stop_code == 0 and not converged:
        stop_code = 2

    # Harmonics of the reported ellipse, measured once, from the best iteration's
    # samples. They are kept only on rings that stopped with code 0 or 2 and
    # whose pooled gradient passes the fitter's own test (inward rings, the one
    # tolerated exceedance and permissive geometry let a ring converge without
    # it); every other ring keeps the zeros it was initialized with, as in
    # single-band. Each band is normalized by a gradient measured for that
    # purpose on the reported ellipse (compute_harmonic_gradient_mb); a band
    # without a usable one has zero harmonics too.
    if config.compute_deviations and best_harmonic_inputs is not None:
        kept = best_harmonic_inputs
        harmonic_gradients: List[Optional[float]] = [None] * n_bands
        relative_error = kept["gradient_relative_error"]
        if stop_code in (0, 2) and relative_error is not None and relative_error <= config.maxgerr:
            harmonic_gradients = compute_harmonic_gradient_mb(
                image_stack,
                masks_resolved,
                var_stack,
                {key: float(best_geometry[key]) for key in ("x0", "y0", "sma", "eps", "pa")},
                config,
                sampling_stack=sampling_stack,
                interpolation_order=interpolation_order,
            )
            if config.multiband_higher_harmonics == "independent":
                # Each band is divided by its own gradient, so each band must
                # pass the test on its own: the pooled gradient can be well
                # measured while one faint band's is noise.
                for b_idx in range(n_bands):
                    grad_b = kept["per_band_grad"][b_idx] if b_idx < len(kept["per_band_grad"]) else None
                    err_b = kept["per_band_err"][b_idx] if b_idx < len(kept["per_band_err"]) else None
                    band_measured = (
                        grad_b is not None
                        and err_b is not None
                        and grad_b < 0.0
                        and abs(err_b / grad_b) <= config.maxgerr
                    )
                    if not band_measured:
                        harmonic_gradients[b_idx] = None
        if any(gradient is not None for gradient in harmonic_gradients):
            _attach_higher_harmonics_dispatch(
                best_geometry,
                bands,
                config,
                kept["coeffs"],
                kept["angles"],
                kept["intens"],
                kept["variances"],
                sma,
                [gradient if gradient is not None else 0.0 for gradient in harmonic_gradients],
                band_weights_arr,
                jagged=kept["jagged"],
                covariance=best_covariance,
                band_scale=kept["band_scale"],
                dropped_band_indices=kept["dropped"],
            )
            # The simultaneous modes write one raw amplitude into every band; a
            # band that has no gradient to normalize it by reports zero instead.
            unmeasured = [
                b_idx for b_idx in range(n_bands) if harmonic_gradients[b_idx] is None and b_idx not in kept["dropped"]
            ]
            _zero_init_per_band_higher_harmonics(
                best_geometry,
                [bands[b_idx] for b_idx in unmeasured],
                list(config.harmonic_orders),
                None,
            )
        if debug:
            for b_idx, b in enumerate(bands):
                # A band dropped at this ring has no harmonics, hence no gradient either.
                gradient = None if b_idx in kept["dropped"] else harmonic_gradients[b_idx]
                best_geometry[f"grad_harmonic_{b}"] = gradient if gradient is not None else float("nan")

    if config.full_photometry:
        # Per-band aperture totals: same elliptical aperture, B independent
        # photometric integrations. tflux_e / tflux_c columns are written
        # per band as `tflux_e_<b>`, `tflux_c_<b>`.
        for b_idx, b in enumerate(bands):
            mask_b = None
            if isinstance(masks, np.ndarray):
                mask_b = masks
            elif masks is not None:
                mask_b = masks[b_idx]
            tflux_e_b, tflux_c_b, npix_e_b, npix_c_b = compute_aperture_photometry(
                np.asarray(images[b_idx]),
                mask_b,
                float(best_geometry["x0"]),
                float(best_geometry["y0"]),
                float(best_geometry["sma"]),
                float(best_geometry["eps"]),
                float(best_geometry["pa"]),
            )
            best_geometry[f"tflux_e_{b}"] = float(tflux_e_b)
            best_geometry[f"tflux_c_{b}"] = float(tflux_c_b)
            best_geometry[f"npix_e_{b}"] = int(npix_e_b)
            best_geometry[f"npix_c_{b}"] = int(npix_c_b)

    best_geometry["stop_code"] = stop_code
    best_geometry["niter"] = niter
    # D9 backport: stamp per-band surviving-sample counts. Under shared
    # validity these all equal ``ndata``; under loose validity they
    # reflect each band's own kept count after sigma clipping.
    _stamp_n_valid_per_band(
        best_geometry, bands, last_n_valid_per_band if best_n_valid_per_band is None else best_n_valid_per_band
    )
    if config.fix_center and config.fix_eps and config.fix_pa:
        _fixed_shape_band_averages(
            best_geometry, bands, config, image_stack, masks_resolved, var_stack, sampling_stack, interpolation_order
        )
    return best_geometry


def _fixed_shape_band_averages(
    row: Dict[str, object],
    bands: Sequence[str],
    config: IsosterConfigMB,
    image_stack: NDArray[np.float64],
    masks_resolved: List[Optional[NDArray[np.float64]]],
    var_stack: Optional[NDArray[np.float64]],
    sampling_stack: NDArray[np.float64],
    interpolation_order: int,
) -> None:
    """Per-band numbers of a ring whose shape is fully fixed: a single-band fit of each band (decision 4).

    With the centre, ellipticity and PA all fixed (by the user or by the LSB lock) the
    bands share nothing but the ellipse, so each band reports what a single-band fit
    of that band reports on it: its own sigma clipping (no AND across bands), the
    average of its clipped samples (:func:`isoster.fitting._ring_average`), and the
    scatter about its own five-term fit. The joint solve, whose shared harmonic terms
    are in raw flux units on its first iteration, let a bright band's harmonics leak
    into a faint band's intercept once clipping broke the ring's symmetry (review C4:
    1671 against 3.71 at flux ratio 1e6). The samples are those the ring read for the
    band: under shared validity a sample masked in any band is gone from every band,
    as in the joint fit. ``n_valid_<b>`` and ``usable_fraction_<b>`` follow the band's
    own clipping. Bands without a finite intensity (dropped, failed ring) are left as
    they are.
    """
    data = extract_isophote_data_multi_prepared(
        image_stack,
        masks_resolved,
        var_stack,
        float(row["x0"]),  # type: ignore[arg-type]
        float(row["y0"]),  # type: ignore[arg-type]
        float(row["sma"]),  # type: ignore[arg-type]
        float(row["eps"]),  # type: ignore[arg-type]
        float(row["pa"]),  # type: ignore[arg-type]
        config.use_eccentric_anomaly,
        loose_validity=config.loose_validity,
        sampling_stack=sampling_stack,
        interpolation_order=interpolation_order,
    )
    if data.intens_per_band is not None:
        angles, intens, variances = data.phi_per_band, data.intens_per_band, data.variances_per_band
    else:
        angles = [data.angles] * len(bands)
        intens = list(data.intens)
        variances = list(data.variances) if data.variances is not None else None
    angles, intens, variances, _ = _per_band_sigma_clip_loose(
        angles, intens, variances, config.sclip, config.nclip, config.sclip_low, config.sclip_high
    )
    n_samples = ring_sample_count(float(row["sma"]))  # type: ignore[arg-type]
    for b_idx, b in enumerate(bands):
        intens_b = intens[b_idx]
        if not np.isfinite(row[f"intens_{b}"]) or intens_b.size < MIN_RING_SAMPLES:  # type: ignore[arg-type]
            continue
        variances_b = variances[b_idx] if variances is not None else None
        coeffs, _ = fit_first_and_second_harmonics(angles[b_idx], intens_b, variances=variances_b)
        rms_b = float(np.std(intens_b - harmonic_function(angles[b_idx], coeffs)))
        row[f"intens_{b}"], row[f"intens_err_{b}"] = _ring_average(
            intens_b, variances_b, config.integrator, rms_b, _sigma_bg_of_band(config, b)
        )
        row[f"rms_{b}"] = rms_b
        row[f"n_valid_{b}"] = int(intens_b.size)
        row[f"usable_fraction_{b}"] = intens_b.size / n_samples


def _attach_per_band_harmonics(
    geom: Dict[str, object],
    bands: Sequence[str],
    angles: NDArray[np.float64],
    intens_per_band: NDArray[np.float64],
    variances_per_band: Optional[NDArray[np.float64]],
    sma: float,
    per_band_grad: Sequence[float],
    *,
    harmonic_orders: Sequence[int] = (3, 4),
    dropped_band_indices: Optional[set] = None,
) -> None:
    """Compute per-band a_n, b_n for each n in ``harmonic_orders`` and write them into ``geom``.

    Each band uses its own intensity vector and its own gradient,
    matching the single-band ``compute_deviations`` path. Note
    ``compute_deviations`` returns Bender-normalized coefficients
    (divided by ``sma*|grad|``), so these columns are stored
    *normalized* — unlike the shared/joint modes, which store raw
    coefficients for per-band normalization at plotting time (D16).
    Plotters must not normalize these a second time (review P1).

    Bands in ``dropped_band_indices`` (loose validity) are skipped so
    their columns keep the NaN drop marker written by the caller
    (review M5).

    Default ``harmonic_orders=(3, 4)`` reproduces Stage-1 behavior
    bit-for-bit; callers wanting orders 5, 6, ... pass them explicitly.
    """
    # The loose-validity caller passes per-band jagged ``angles`` /
    # ``intens_per_band`` / ``variances_per_band`` lists, where each
    # band's arrays may have different lengths.  The shared-validity
    # caller passes a single ``angles`` array (length N) and a
    # rectangular ``(B, N)`` ``intens_per_band``.  We accept both:
    angles_is_list = isinstance(angles, list)
    orders_list = [int(n) for n in harmonic_orders]
    dropped = dropped_band_indices or set()
    # With numba every band and order is fitted by the compiled call
    # (numba_kernels_mb.harmonic_deviations): all bands at once when they share one
    # sample set, one call per band when each has its own (loose validity). The
    # fits it flags and a missing numba use compute_deviations below.
    compiled: List[Optional[Tuple[NDArray[np.float64], NDArray[np.bool_]]]] = [None] * len(bands)
    if harmonic_deviations is not None and orders_list:
        gradients = np.array(
            [float(per_band_grad[b_idx]) if b_idx < len(per_band_grad) else 0.0 for b_idx in range(len(bands))]
        )
        orders_array = np.array(orders_list, dtype=np.int64)
        # (first band, last band + 1, angles, intensities, variances) of each call.
        if angles_is_list:
            rings = [
                (
                    b_idx,
                    b_idx + 1,
                    angles[b_idx],
                    intens_per_band[b_idx].reshape(1, -1),
                    variances_per_band[b_idx].reshape(1, -1) if variances_per_band is not None else None,
                )
                for b_idx in range(len(bands))
                if b_idx not in dropped and 0 < np.size(intens_per_band[b_idx]) == np.size(angles[b_idx])
            ]
        elif (
            isinstance(intens_per_band, np.ndarray)
            and intens_per_band.ndim == 2
            and intens_per_band.shape[1] == np.size(angles)
        ):
            rings = [(0, len(bands), angles, intens_per_band, variances_per_band)]
        else:
            rings = []
        for first, last, ring_angles, ring_intens, ring_variances in rings:
            try:
                values, usable = harmonic_deviations(
                    ring_angles,
                    ring_intens,
                    ring_variances if ring_variances is not None else ring_intens,
                    ring_variances is not None,
                    orders_array,
                    float(sma),
                    gradients[first:last],
                )
            except np.linalg.LinAlgError:
                # A singular fit or a non-finite sample: compute_deviations handles
                # every order of these bands (zeros with a warning, or NaN), as in 1.5.1.
                continue
            for position in range(last - first):
                compiled[first + position] = (values[position], usable[position])
    for b_idx, b in enumerate(bands):
        if b_idx in dropped:
            continue  # keep the caller's NaN drop marker (M5)
        if angles_is_list:
            ang_b = angles[b_idx]  # type: ignore[index]
        else:
            ang_b = angles
        intens_b = intens_per_band[b_idx]
        var_b = variances_per_band[b_idx] if variances_per_band is not None else None
        grad_b = float(per_band_grad[b_idx]) if b_idx < len(per_band_grad) else 0.0
        if intens_b.size == 0 or ang_b.size != intens_b.size:
            for n_order in orders_list:
                geom[f"a{n_order}_{b}"] = 0.0
                geom[f"b{n_order}_{b}"] = 0.0
                geom[f"a{n_order}_err_{b}"] = 0.0
                geom[f"b{n_order}_err_{b}"] = 0.0
            continue
        for order_index, n_order in enumerate(orders_list):
            if compiled[b_idx] is not None and compiled[b_idx][1][order_index]:
                a, c, a_err, b_err = compiled[b_idx][0][order_index]
            else:
                a, c, a_err, b_err = compute_deviations(
                    ang_b,
                    intens_b,
                    sma,
                    grad_b,
                    n_order,
                    variances=var_b,
                )
            geom[f"a{n_order}_{b}"] = float(a)
            geom[f"b{n_order}_{b}"] = float(c)
            geom[f"a{n_order}_err_{b}"] = float(a_err)
            geom[f"b{n_order}_err_{b}"] = float(b_err)


def _zero_init_per_band_higher_harmonics(
    geom: Dict[str, object],
    bands: Sequence[str],
    orders: Sequence[int],
    dropped_band_indices: Optional[set] = None,
) -> None:
    """Write zeros into every per-band higher-order column for the given orders.

    Mirrors the ``_empty_isophote_dict`` initialization but is callable on
    an already-built geometry dict. Used by the shared-mode refit when the
    solve fails or there are insufficient surviving rows.

    Bands in ``dropped_band_indices`` (loose validity) get NaN instead of
    0.0 so downstream consumers can detect the drop (review M5).
    """
    dropped = dropped_band_indices or set()
    for b_idx, b in enumerate(bands):
        fill = float("nan") if b_idx in dropped else 0.0
        for n_order in orders:
            geom[f"a{int(n_order)}_{b}"] = fill
            geom[f"b{int(n_order)}_{b}"] = fill
            geom[f"a{int(n_order)}_err_{b}"] = fill
            geom[f"b{int(n_order)}_err_{b}"] = fill


def _attach_shared_higher_harmonics(
    geom: Dict[str, object],
    bands: Sequence[str],
    last_coeffs: Optional[NDArray[np.float64]],
    angles: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    sma: float,
    per_band_grad: Sequence[float],
    *,
    harmonic_orders: Sequence[int],
    band_weights_arr: NDArray[np.float64],
    jagged: bool,
    dropped_band_indices: Optional[set] = None,
    var_residual_floor: Union[None, float, NDArray[np.float64]] = None,
    band_scale: Optional[NDArray[np.float64]] = None,
) -> None:
    """Compute SHARED higher-order harmonic coefficients and write per-band columns.

    Locked design (Section 6, Q-R4-1): re-fit ONLY higher-order coefficients
    (n in ``harmonic_orders``); freeze (A1, B1, A2, B2) and per-band ``I0_b``
    at their converged-iteration values from ``last_coeffs``. The post-hoc
    design matrix has shape ``(B_eff*N_b, 2*L)`` where ``L = len(harmonic_orders)``
    and one (sin/cos) pair of columns per order is shared across all bands.

    What is shared is the dimensionless *shape*, not the raw amplitude. Each
    band's higher-order columns are scaled by ``-sma * grad_b``, so the fitted
    coefficient is the Bender-normalised amplitude directly; Schema 1 stores
    raw values, so each band's ``a{n}_{b}``, ``b{n}_{b}``, ``a{n}_err_{b}``,
    ``b{n}_err_{b}`` columns receive that shared coefficient converted back
    through the band's own scale. The per-band columns therefore **differ**
    across bands, and the invariant to check is that they all normalise to one
    value under the per-band Bender normalisation applied at plotting time
    (D16). Writing one identical raw value instead — which the two
    ``simultaneous_*`` modes still do — cannot represent a shared shape once
    the per-band gradients differ, and makes the reported normalised amplitude
    depend on the bands' arbitrary flux units. See ``docs/10-multiband.md``,
    "Shared higher harmonics mean a shared *shape*".

    Parameters
    ----------
    last_coeffs : (B + 4,) float64
        Last iteration's joint-solve coefficient vector ``[I0_0, ..., I0_{B-1},
        A1, B1, A2, B2]``. Frozen as the geometric model that residuals
        subtract before fitting higher orders. Falls back to per-band
        independent fits if ``None`` or wrongly shaped.
    angles : (N,) ndarray (shared validity) or list of (N_b,) ndarrays (jagged)
        Per-pixel sample angles. Set ``jagged=True`` for the loose-validity
        per-band layout.
    band_weights_arr : (B,) float64
        Per-band scalar weights (already resolved). Each band's row block in
        the post-hoc design matrix is row-scaled by ``w_b / variance_b``
        (WLS) or by ``w_b`` (OLS), composing with the joint solver's D12
        convention.
    dropped_band_indices : set of int, optional
        Loose-validity bands that were dropped at this isophote. Their per-band
        rows are skipped in the joint refit; their ``a{n}_<b>`` columns stay
        at zero (the surrounding caller marks ``intens_<b>`` NaN already).
    """
    n_bands = len(bands)
    if n_bands == 0:
        return

    orders_list = list(harmonic_orders)
    L = len(orders_list)
    if L == 0:
        return

    # Default per-band columns to zero up front so any early-exit path leaves
    # a self-consistent geom dict.
    _zero_init_per_band_higher_harmonics(geom, bands, orders_list, dropped_band_indices)

    # Need converged-iteration coefficients to subtract the frozen geometric
    # model. If unavailable (degenerate maxit fallback), fall through to the
    # per-band independent fit so we still produce sensible higher-order
    # numbers rather than silently zeroing everything.
    if last_coeffs is None or last_coeffs.size < n_bands + 4:
        _attach_per_band_harmonics(
            geom,
            bands,
            angles,
            intens_per_band,
            variances_per_band,
            sma,
            per_band_grad,
            harmonic_orders=orders_list,
            dropped_band_indices=dropped_band_indices,
        )
        return

    A1 = float(last_coeffs[n_bands])
    B1 = float(last_coeffs[n_bands + 1])
    A2 = float(last_coeffs[n_bands + 2])
    B2 = float(last_coeffs[n_bands + 3])

    dropped: set = dropped_band_indices or set()

    band_shape_scale: Dict[int, float] = {}
    rows_a: List[NDArray[np.float64]] = []
    rows_y: List[NDArray[np.float64]] = []
    rows_w: List[NDArray[np.float64]] = []
    # Each row's noise variance: the pixel variance, or the band's own noise.
    rows_variance: List[NDArray[np.float64]] = []
    solve_band_weights: List[float] = []
    wls_mode = variances_per_band is not None

    for b_idx in range(n_bands):
        if b_idx in dropped:
            continue
        if jagged:
            ang_b = angles[b_idx]  # type: ignore[index]
            int_b = intens_per_band[b_idx]  # type: ignore[index]
            var_b = (
                variances_per_band[b_idx]  # type: ignore[index]
                if variances_per_band is not None
                else None
            )
        else:
            ang_b = angles  # type: ignore[assignment]
            int_b = intens_per_band[b_idx]
            var_b = (
                variances_per_band[b_idx]  # type: ignore[index]
                if variances_per_band is not None
                else None
            )
        if int_b is None or int_b.size == 0 or ang_b.size != int_b.size:
            continue
        if not np.isfinite(last_coeffs[b_idx]):
            # Loose-validity band that ended up NaN'd in the joint coeffs.
            continue

        i0_b = float(last_coeffs[b_idx])
        s_b = 1.0 if band_scale is None else float(np.asarray(band_scale)[b_idx])
        geom_pred = i0_b + s_b * (
            A1 * np.sin(ang_b) + B1 * np.cos(ang_b) + A2 * np.sin(2.0 * ang_b) + B2 * np.cos(2.0 * ang_b)
        )
        residual_b = int_b - geom_pred

        a_b = np.empty((ang_b.size, 2 * L), dtype=np.float64)
        for j, n_order in enumerate(orders_list):
            a_b[:, 2 * j] = np.sin(int(n_order) * ang_b)
            a_b[:, 2 * j + 1] = np.cos(int(n_order) * ang_b)
        # Solve for a shared *shape* coefficient, not a shared raw amplitude.
        # A common shape deviation produces raw amplitude
        # ``A_n_raw = -A_n_norm * sma * grad_b``, so one shared raw value cannot
        # describe one shared shape once the bands' gradients differ — and the
        # per-band Bender normalisation then divides by each band's own gradient
        # and returns different answers. Scaling each band's columns by
        # ``-sma * grad_b`` makes the fitted coefficient the dimensionless
        # Bender-normalised amplitude directly, which is what "shared" means.
        grad_b = float(per_band_grad[b_idx]) if b_idx < len(per_band_grad) else 0.0
        shape_scale = -sma * grad_b
        if not np.isfinite(shape_scale) or shape_scale == 0.0:
            # No usable gradient: this band carries no shape information. Its
            # columns are zero, so it contributes nothing rather than a NaN.
            shape_scale = 0.0
        a_b = a_b * shape_scale
        band_shape_scale[b_idx] = shape_scale

        w_band = float(band_weights_arr[b_idx]) if b_idx < band_weights_arr.size else 1.0
        if var_b is not None:
            row_w = w_band / var_b
        else:
            row_w = np.full(ang_b.size, w_band, dtype=np.float64)

        rows_a.append(a_b)
        rows_y.append(residual_b)
        rows_w.append(row_w)
        solve_band_weights.append(w_band)
        if var_b is not None:
            rows_variance.append(np.asarray(var_b, dtype=np.float64))
        else:
            # The band's own noise: its samples about its own fit with the
            # geometric and these higher orders (single-band convention).
            band_noise = _band_noise_variance(ang_b, int_b, orders_list, _band_floor(var_residual_floor, b_idx))
            rows_variance.append(np.full(ang_b.size, band_noise))

    if not rows_a:
        return

    a_full = np.concatenate(rows_a, axis=0)
    y_full = np.concatenate(rows_y, axis=0)
    w_full = np.concatenate(rows_w, axis=0)

    n_rows = a_full.shape[0]
    if n_rows < 2 * L:
        # Underdetermined; per-band columns already zeroed.
        return

    aw = a_full * w_full[:, None]
    atwa = aw.T @ a_full
    atwy = aw.T @ y_full

    try:
        coeffs_higher = np.linalg.solve(atwa, atwy)
        atwa_inv = np.linalg.inv(atwa)
    except np.linalg.LinAlgError:
        return
    if wls_mode and all(weight == solve_band_weights[0] for weight in solve_band_weights):
        # Weights are the inverse variances times one factor: the sandwich below
        # reduces exactly to this.
        cov_higher = atwa_inv * solve_band_weights[0]
    else:
        # Each band's own noise (pixel variances, or its own residual variance
        # with the same sigma_bg floor as every other error of the row), and a
        # covariance that does not depend on the overall scale of the weights.
        cov_higher = _sandwich_covariance(a_full, w_full, atwa_inv, np.concatenate(rows_variance))
    errors_higher = np.sqrt(np.maximum(np.diagonal(cov_higher), 0.0))

    # The solve returned dimensionless shared shape coefficients. Schema 1 stores
    # *raw* per-band amplitudes (plotting applies the Bender normalisation), so
    # convert back with each band's own scale. Every band then normalises to the
    # same shared value, which is the property that makes the mode meaningful and
    # independent of a band's flux units.
    for j, n_order in enumerate(orders_list):
        shared_a = float(coeffs_higher[2 * j])
        shared_b = float(coeffs_higher[2 * j + 1])
        shared_a_err = float(errors_higher[2 * j])
        shared_b_err = float(errors_higher[2 * j + 1])
        for b_idx, b in enumerate(bands):
            if b_idx in dropped:
                continue
            scale = band_shape_scale.get(b_idx, 0.0)
            geom[f"a{int(n_order)}_{b}"] = shared_a * scale
            geom[f"b{int(n_order)}_{b}"] = shared_b * scale
            geom[f"a{int(n_order)}_err_{b}"] = shared_a_err * abs(scale)
            geom[f"b{int(n_order)}_err_{b}"] = shared_b_err * abs(scale)


def _attach_simultaneous_higher_harmonics_from_coeffs(
    geom: Dict[str, object],
    bands: Sequence[str],
    last_coeffs: Optional[NDArray[np.float64]],
    covariance: Optional[NDArray[np.float64]],
    *,
    harmonic_orders: Sequence[int],
    dropped_band_indices: Optional[set] = None,
) -> None:
    """Stamp shared higher-order coefficients straight from the wider iteration coeffs.

    Used by ``simultaneous_in_loop`` mode where the iteration-loop joint
    solver already returned a ``(B + 4 + 2*L,)`` coefficient vector every
    iteration. No additional solve is needed at convergence; we only need to
    write the shared coefficients into per-band columns so Schema 1 stays
    bit-compatible.

    ``covariance`` is the covariance of ``last_coeffs``, the one the row's
    geometry and intensity errors came from (:func:`_reported_covariance`): each
    band's own noise, the complete fitted model, the ``sigma_bg`` floor, and no
    dependence on the overall weight scale. One solve, one error scale. Without
    it (or with the wrong shape) the errors are zero.

    Per-band columns ``a{n}_{b}``, ``b{n}_{b}`` carry the identical shared
    value across bands; corresponding error columns carry the joint-solve
    standard error (also shared across bands).
    """
    n_bands = len(bands)
    orders = list(harmonic_orders)
    L = len(orders)

    _zero_init_per_band_higher_harmonics(geom, bands, orders, dropped_band_indices)
    if last_coeffs is None or last_coeffs.size < n_bands + 4 + 2 * L:
        return

    if covariance is not None and covariance.shape == (n_bands + 4 + 2 * L, n_bands + 4 + 2 * L):
        errs = np.sqrt(np.maximum(np.diagonal(covariance), 0.0))
    else:
        errs = np.zeros(n_bands + 4 + 2 * L, dtype=np.float64)

    dropped: set = dropped_band_indices or set()
    for j, n_order in enumerate(orders):
        a_n = float(last_coeffs[n_bands + 4 + 2 * j])
        b_n = float(last_coeffs[n_bands + 4 + 2 * j + 1])
        a_n_err = float(errs[n_bands + 4 + 2 * j])
        b_n_err = float(errs[n_bands + 4 + 2 * j + 1])
        for b_idx, b in enumerate(bands):
            if b_idx in dropped:
                continue
            geom[f"a{int(n_order)}_{b}"] = a_n
            geom[f"b{int(n_order)}_{b}"] = b_n
            geom[f"a{int(n_order)}_err_{b}"] = a_n_err
            geom[f"b{int(n_order)}_err_{b}"] = b_n_err


def _attach_simultaneous_original_post_hoc(
    geom: Dict[str, object],
    bands: Sequence[str],
    config: IsosterConfigMB,
    angles: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    band_weights_arr: NDArray[np.float64],
    *,
    jagged: bool,
    dropped_band_indices: Optional[set] = None,
) -> None:
    """Run ONE post-hoc joint solve over (I0_b, A1, B1, A2, B2, A_n, B_n).

    Implements ``simultaneous_original`` (Ciambur 2015 original variant):
    the iteration loop ran the standard 5-parameter joint solver
    (B + 4 columns), and after convergence we solve the wider
    (B + 4 + 2L) system once over the converged-geometry samples to get
    higher-order coefficients fitted simultaneously with all geometry
    nuisance parameters. The (A1, B1, A2, B2) values from this post-hoc
    solve typically agree with the converged-loop values to numerical
    precision; we accept the post-hoc values for the higher-order
    columns but do NOT change the converged geometry parameters
    (x0, y0, eps, pa) on ``geom``.

    Per-band columns receive the identical shared higher-order
    coefficients (and shared errors).
    """
    n_bands = len(bands)
    orders = list(config.harmonic_orders)
    L = len(orders)
    _zero_init_per_band_higher_harmonics(geom, bands, orders, dropped_band_indices)
    if L == 0 or n_bands == 0:
        return

    dropped: set = dropped_band_indices or set()
    normalize = jagged and config.loose_validity_band_normalization == "per_band_count"
    floors = _sigma_bg_variance_floor(config)
    if jagged:
        # Surviving-band subset for the loose-validity post-hoc solve.
        surviving_idx = [b for b in range(n_bands) if b not in dropped]
        if not surviving_idx:
            return
        solve_angles = [angles[b] for b in surviving_idx]  # type: ignore[index]
        solve_intens = [intens_per_band[b] for b in surviving_idx]  # type: ignore[index]
        solve_variances = (
            [variances_per_band[b] for b in surviving_idx]  # type: ignore[index]
            if variances_per_band is not None
            else None
        )
        solve_weights = band_weights_arr[np.array(surviving_idx, dtype=np.int64)]
        # The solve renumbers its bands 0 .. n_solve - 1, so their floors follow.
        solve_floors = floors[np.array(surviving_idx, dtype=np.int64)] if floors is not None else None
        coeffs_post, bread_post, _wls = fit_simultaneous_joint_loose(
            solve_angles,
            solve_intens,
            solve_weights,
            orders,
            solve_variances,
            normalize=normalize,
            fit_per_band_intens_jointly=config.fit_per_band_intens_jointly,
            integrator=config.integrator,
        )
        n_solve = len(surviving_idx)
    else:
        solve_angles, solve_intens, solve_variances = angles, intens_per_band, variances_per_band
        solve_weights = band_weights_arr
        solve_floors = floors
        coeffs_post, bread_post, _wls = fit_simultaneous_joint(
            angles,
            intens_per_band,
            band_weights_arr,
            orders,
            variances_per_band,
            fit_per_band_intens_jointly=config.fit_per_band_intens_jointly,
            integrator=config.integrator,
        )
        n_solve = n_bands
    a_n_block = coeffs_post[n_solve + 4 :]
    # Errors from the covariance of this solve, built from each band's own noise
    # (the rule of the iteration loop; see _joint_coefficient_covariance).
    covariance = (
        _joint_coefficient_covariance(
            bread_post,
            solve_angles,
            solve_intens,
            solve_variances,
            solve_weights,
            n_bands=n_solve,
            coupled=config.fit_per_band_intens_jointly,
            harmonic_orders=orders,
            normalize=normalize,
            floor=solve_floors,
        )
        if bread_post is not None and bread_post.shape[0] >= n_solve + 4 + 2 * L
        else None
    )
    if covariance is not None:
        errs_block = np.sqrt(np.maximum(np.diagonal(covariance)[n_solve + 4 :], 0.0))
    else:
        errs_block = np.zeros(2 * L, dtype=np.float64)

    for j, n_order in enumerate(orders):
        a_n = float(a_n_block[2 * j])
        b_n = float(a_n_block[2 * j + 1])
        a_n_err = float(errs_block[2 * j])
        b_n_err = float(errs_block[2 * j + 1])
        for b_idx, b in enumerate(bands):
            if b_idx in dropped:
                continue
            geom[f"a{int(n_order)}_{b}"] = a_n
            geom[f"b{int(n_order)}_{b}"] = b_n
            geom[f"a{int(n_order)}_err_{b}"] = a_n_err
            geom[f"b{int(n_order)}_err_{b}"] = b_n_err


def _attach_higher_harmonics_dispatch(
    geom: Dict[str, object],
    bands: Sequence[str],
    config: IsosterConfigMB,
    last_coeffs: Optional[NDArray[np.float64]],
    angles: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    intens_per_band: Union[NDArray[np.float64], List[NDArray[np.float64]]],
    variances_per_band: Union[None, NDArray[np.float64], List[NDArray[np.float64]]],
    sma: float,
    per_band_grad: Sequence[float],
    band_weights_arr: NDArray[np.float64],
    *,
    jagged: bool,
    covariance: Optional[NDArray[np.float64]] = None,
    dropped_band_indices: Optional[set] = None,
    band_scale: Optional[NDArray[np.float64]] = None,
) -> None:
    """Pick the higher-order harmonic attachment path based on config.

    ``covariance`` is the covariance of ``last_coeffs`` (:func:`_reported_covariance`);
    only ``simultaneous_in_loop`` reads it.

    Routing per Section 6:

    - ``'independent'`` (default): per-band, per-order, uncoupled across bands.
      Reproduces the Stage-1 ``_attach_per_band_harmonics`` behavior bit-for-bit.
    - ``'shared'``: ONE post-hoc joint refit with shared higher-order
      coefficients across bands; freezes (A1,B1,A2,B2) and per-band I0_b at
      the converged-loop values.
    - ``'simultaneous_in_loop'``: per-iteration joint solve already produced
      shared higher-order coefficients; just stamp them from ``last_coeffs``.
    - ``'simultaneous_original'``: ONE post-hoc joint solve over the wider
      ``(B + 4 + 2L)`` system; refits all coefficients simultaneously.
    """
    mode = getattr(config, "multiband_higher_harmonics", "independent")
    if mode == "shared":
        _attach_shared_higher_harmonics(
            geom,
            bands,
            last_coeffs,
            angles,
            intens_per_band,
            variances_per_band,
            sma,
            per_band_grad,
            harmonic_orders=config.harmonic_orders,
            band_weights_arr=band_weights_arr,
            jagged=jagged,
            dropped_band_indices=dropped_band_indices,
            var_residual_floor=_sigma_bg_variance_floor(config),
            band_scale=band_scale,
        )
    elif mode == "simultaneous_in_loop":
        _attach_simultaneous_higher_harmonics_from_coeffs(
            geom,
            bands,
            last_coeffs,
            covariance,
            harmonic_orders=config.harmonic_orders,
            dropped_band_indices=dropped_band_indices,
        )
    elif mode == "simultaneous_original":
        _attach_simultaneous_original_post_hoc(
            geom,
            bands,
            config,
            angles,
            intens_per_band,
            variances_per_band,
            band_weights_arr,
            jagged=jagged,
            dropped_band_indices=dropped_band_indices,
        )
    else:
        # 'independent' (default).
        _attach_per_band_harmonics(
            geom,
            bands,
            angles,
            intens_per_band,
            variances_per_band,
            sma,
            per_band_grad,
            harmonic_orders=config.harmonic_orders,
            dropped_band_indices=dropped_band_indices,
        )


# ---------------------------------------------------------------------------
# Forced multi-band photometry helper (used by the driver's central pixel
# and template fallback paths)
# ---------------------------------------------------------------------------


def forced_short_band_indices(intens_per_band: Sequence[NDArray[np.float64]]) -> set:
    """Bands of a forced ring with fewer than ``MIN_RING_SAMPLES`` clipped samples.

    Such a band has no harmonics (NaN) in forced photometry; see
    :func:`extract_forced_photometry_mb` for what happens to its statistic and the row.
    Accepts the rectangular (shared validity) and the jagged (loose validity) layout.
    """
    return {b_idx for b_idx, band in enumerate(intens_per_band) if len(band) < MIN_RING_SAMPLES}


def extract_forced_photometry_mb(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    x0: float,
    y0: float,
    sma: float,
    eps: float,
    pa: float,
    bands: Sequence[str],
    config: IsosterConfigMB,
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]] = None,
    *,
    return_ring_data: bool = False,
    image_stack: Optional[NDArray[np.float64]] = None,
    masks_resolved: Optional[List[Optional[NDArray[np.float64]]]] = None,
    var_stack: Optional[NDArray[np.float64]] = None,
    sampling_stack: Optional[NDArray[np.float64]] = None,
    interpolation_order: int = 1,
) -> Union[Dict[str, object], Tuple[Dict[str, object], object]]:
    """
    Single-isophote forced multi-band extraction (no fitting).

    The driver's template path passes the pre-resolved stacks and the ring-read
    kernel it prepared once (``sampling_stack`` / ``interpolation_order`` from
    :func:`prepare_sampling_stack`), so forced rings read with the same kernel
    as a free fit, inner and outer fallbacks included. Without them the ring is
    resolved from ``images`` on every call and read with the kernel
    ``config.sampling_interpolation`` asks for.

    Ring samples are sigma-clipped with ``config.sclip`` / ``nclip``
    (shared-validity AND across bands) before any statistics, mirroring
    the single-band forced path and the iteration loop.

    Used by the driver as the central-pixel record for ``minsma == 0.0``
    growth and as a defensive fallback when an isophote fails the
    iterative fit. Produces the same per-isophote dict layout as
    :func:`fit_isophote_mb` with ``stop_code=0`` and ``niter=0``.

    Stage-H.1: when ``return_ring_data=True``, returns a
    ``(geom, ring_data)`` tuple where ``ring_data`` is the
    ``MultiIsophoteData`` of the *clipped* ring (or None on empty
    extraction). The forced-photometry orchestrator uses this to compute
    per-band harmonic deviations post-hoc with neighbor-derived per-band
    gradients, mirroring the iteration loop's
    ``_attach_per_band_harmonics`` path. Default ``False`` preserves
    bit-identical behavior for all existing callers.
    """
    debug = bool(config.debug)
    band_list = list(bands)
    loose_validity = bool(config.loose_validity)
    if image_stack is None or masks_resolved is None:
        image_stack, masks_resolved, var_stack = prepare_inputs(images, masks, variance_maps)
    elif var_stack is None and variance_maps is not None:
        _, _, var_stack = prepare_inputs(images, masks, variance_maps)
    if sampling_stack is None:
        sampling_stack, interpolation_order = prepare_sampling_stack(image_stack, config.sampling_interpolation)
    sampling_stack, interpolation_order = ring_sampling_stack(
        config, sma, image_stack, sampling_stack, interpolation_order
    )
    data = extract_isophote_data_multi_prepared(
        image_stack,
        masks_resolved,
        var_stack,
        x0,
        y0,
        sma,
        eps,
        pa,
        use_eccentric_anomaly=config.use_eccentric_anomaly,
        loose_validity=loose_validity,
        sampling_stack=sampling_stack,
        interpolation_order=interpolation_order,
    )
    # Sigma-clip the ring samples before any statistics, mirroring the
    # single-band forced path and the iteration loop. Without this,
    # ~sclip-sigma outliers (unmasked companions, cosmic rays) entered
    # intens_<b>/rms_<b> directly (review M4). No-op when nclip=0.
    #
    # Forced photometry runs no joint solve — every band's intensity, rms and
    # error is computed independently in the per-band loop below — so there is
    # no rectangular design matrix to preserve and loose validity needs nothing
    # beyond keeping each band's own samples.
    if loose_validity:
        phi_pb, intens_pb, vars_pb, _n_clipped = _per_band_sigma_clip_loose(
            data.phi_per_band if data.phi_per_band is not None else [data.phi] * len(band_list),
            data.intens_per_band if data.intens_per_band is not None else list(data.intens),
            data.variances_per_band,
            config.sclip,
            config.nclip,
            config.sclip_low,
            config.sclip_high,
        )
        # Legacy rectangular views are unused under loose validity; the per-band
        # lists below carry the truth.
        angles_c = phi_c = np.concatenate(phi_pb) if phi_pb else np.empty(0, dtype=np.float64)
        intens_c = intens_pb
        variances_c = vars_pb
        per_band_empty = [arr.size == 0 for arr in intens_pb]
    else:
        angles_c, phi_c, intens_c, variances_c, _n_clipped = _per_band_sigma_clip(
            data.angles,
            data.phi,
            data.intens,
            data.variances,
            config.sclip,
            config.nclip,
            config.sclip_low,
            config.sclip_high,
        )
        per_band_empty = [angles_c.size == 0] * len(band_list)

    # Under shared validity an empty intersection ends the isophote. Under loose
    # validity it ends only when *every* band is empty: a band fully masked at
    # this radius must not discard the bands that still have usable samples.
    if all(per_band_empty):
        empty = _empty_isophote_dict(
            sma,
            x0,
            y0,
            eps,
            pa,
            band_list,
            config.use_eccentric_anomaly,
            stop_code=3,
            niter=0,
            debug=debug,
            harmonic_orders=config.harmonic_orders,
        )
        if return_ring_data:
            return empty, None
        return empty

    geom: Dict[str, object] = {
        "sma": sma,
        "x0": x0,
        "y0": y0,
        "eps": eps,
        "pa": pa,
        "x0_err": 0.0,
        "y0_err": 0.0,
        "eps_err": 0.0,
        "pa_err": 0.0,
        "rms": float("nan"),
        "stop_code": 0,
        "niter": 0,
        "valid": True,
        "use_eccentric_anomaly": config.use_eccentric_anomaly,
        "tflux_e": float("nan"),
        "tflux_c": float("nan"),
        "npix_e": 0,
        "npix_c": 0,
    }
    # Written on every row, debug or not, like the fitted rows, the central pixel
    # and the empty rows: a column present on only some rows is masked in FITS.
    # Under loose validity the bands no longer share one kept set, so ``ndata``
    # reports the total across bands and ``nflag`` the total rejected;
    # ``n_valid_<b>`` below carries each band's own count.
    if loose_validity:
        attempted = data.n_samples * len(band_list)
        kept = int(sum(arr.size for arr in intens_c))
        geom["ndata"] = kept
        geom["nflag"] = attempted - kept
    else:
        geom["ndata"] = data.valid_count
        geom["nflag"] = data.n_samples - data.valid_count

    # Like a free fit and single-band forced photometry (1.6.0), a band needs
    # MIN_RING_SAMPLES samples after clipping. When every band falls short (always
    # the case under shared validity, where the bands share one sample set) the row
    # is single-band's stop code 3: not valid, each band's statistic still reported
    # from the samples there are, harmonics NaN. When only some bands fall short
    # (loose validity), those bands are dropped as the free fit drops a band: NaN
    # statistic and harmonics, their counts kept; the row stays valid for the rest.
    short_bands = forced_short_band_indices(intens_c)
    every_band_short = len(short_bands) == len(band_list)
    if every_band_short:
        geom["stop_code"] = 3
        geom["valid"] = False

    for b_idx, b in enumerate(band_list):
        intens_b = intens_c[b_idx]
        n_b = int(len(intens_b))
        if n_b == 0 or (b_idx in short_bands and not every_band_short):
            # Loose validity only: this band has too few usable samples at this
            # radius while others do. NaN marks the absence, matching the
            # dropped-band convention in the fitted rows (M5); 0.0 would read
            # as a real measurement.
            geom[f"intens_{b}"] = float("nan")
            geom[f"intens_err_{b}"] = float("nan")
            geom[f"rms_{b}"] = float("nan")
            geom[f"n_valid_{b}"] = n_b
            geom[f"usable_fraction_{b}"] = n_b / ring_sample_count(float(geom["sma"]))  # type: ignore[arg-type]
            for n_order in config.harmonic_orders:
                geom[f"a{int(n_order)}_{b}"] = float("nan")
                geom[f"b{int(n_order)}_{b}"] = float("nan")
                geom[f"a{int(n_order)}_err_{b}"] = float("nan")
                geom[f"b{int(n_order)}_err_{b}"] = float("nan")
            if debug:
                geom[f"grad_{b}"] = float("nan")
                geom[f"grad_error_{b}"] = float("nan")
                geom[f"grad_r_error_{b}"] = float("nan")
                geom[f"grad_harmonic_{b}"] = float("nan")
            continue
        # The single-band forced average (_ring_average), band by band: the
        # inverse-variance weighted mean with a variance map, the median under the
        # median integrator (1.6.0: also with a variance map, as a free fit), else the
        # mean; without a variance map the error uses the population std (ddof=0) and
        # the Gaussian-asymptotic sqrt(pi/2) for the median. One sample has no scatter:
        # NaN, not 0.0, which would read as a measured certainty.
        v_b = variances_c[b_idx] if variances_c is not None else None
        intens_val, intens_err = _ring_average(
            intens_b, v_b, config.integrator, float(np.std(intens_b)), _sigma_bg_of_band(config, b)
        )
        if v_b is None and n_b < 2:
            intens_err = float("nan")
        # rms_<b> reports the ring-intensity dispersion (population std,
        # ddof=0). This conflates noise with any unmodeled harmonic
        # signal but matches the iteration-loop's rms convention; H4 is
        # only about the standard-error scaling above, not rms.
        rms_b = float(np.std(intens_b))
        geom[f"intens_{b}"] = intens_val
        geom[f"intens_err_{b}"] = intens_err
        geom[f"rms_{b}"] = rms_b
        # Per-band surviving-sample count, matching the fitted rows (M13)
        geom[f"n_valid_{b}"] = n_b
        geom[f"usable_fraction_{b}"] = n_b / ring_sample_count(float(geom["sma"]))  # type: ignore[arg-type]
        # Too few samples to fit harmonics: NaN, not the 0.0 placeholder that the
        # orchestrator overwrites on measured bands.
        placeholder = float("nan") if b_idx in short_bands else 0.0
        for n_order in config.harmonic_orders:
            geom[f"a{int(n_order)}_{b}"] = placeholder
            geom[f"b{int(n_order)}_{b}"] = placeholder
            geom[f"a{int(n_order)}_err_{b}"] = placeholder
            geom[f"b{int(n_order)}_err_{b}"] = placeholder
        if debug:
            geom[f"grad_{b}"] = float("nan")
            geom[f"grad_error_{b}"] = float("nan")
            geom[f"grad_r_error_{b}"] = float("nan")
            geom[f"grad_harmonic_{b}"] = float("nan")
    if return_ring_data:
        # Return the clipped ring so the orchestrator's post-hoc harmonics
        # are computed on the same outlier-free samples as the statistics.
        if loose_validity:
            # Jagged layout: the per-band lists carry the clipped samples and
            # the rectangular fields are left as the sampler's intersection
            # view, matching MultiIsophoteData's documented loose contract.
            counts = np.array([arr.size for arr in intens_c], dtype=np.int64)
            ring = replace(
                data,
                radii=np.full(int(counts.max()) if counts.size else 0, sma, dtype=np.float64),
                intens_per_band=intens_c,
                phi_per_band=[np.asarray(p, dtype=np.float64) for p in phi_pb],
                variances_per_band=variances_c,
                n_valid_per_band=counts,
            )
        else:
            ring = replace(
                data,
                angles=angles_c,
                phi=phi_c,
                intens=intens_c,
                radii=np.full(angles_c.size, sma, dtype=np.float64),
                variances=variances_c,
                valid_count=int(angles_c.size),
                n_valid_per_band=np.full(len(band_list), int(angles_c.size), dtype=np.int64),
            )
        return geom, ring
    return geom
