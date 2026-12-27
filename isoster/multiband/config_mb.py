"""
Multi-band isoster configuration (``IsosterConfigMB``).

Sibling of :class:`isoster.config.IsosterConfig` with a deliberately
reduced field set, plus multi-band-only fields. There is **no
inheritance** between the two classes: changes to ``IsosterConfig`` do
not propagate automatically. This is intentional — the multi-band path
is free to evolve independently of the single-band path, and a field
that exists in both is a field whose multi-band semantics were decided
deliberately rather than inherited by accident. See
``docs/agent/plan-2026-04-29-multiband-feasibility.md`` (decision D23)
for the rationale.

Excluded fields (deliberately not copied):

- ``simultaneous_harmonics`` and ``isofit_mode`` (single-band ISOFIT
  API; the multi-band path uses the ``multiband_higher_harmonics``
  enum instead, see plan section 6).
- ``lsb_sma_threshold`` and the ``adaptive`` integrator option
  (single-band switches to the median integrator below an SMA
  threshold; the multi-band path instead switches integrator on the
  LSB auto-lock via ``lsb_auto_lock_integrator``).

All other single-band feature families are implemented here with
multi-band semantics: LSB auto-lock (``lsb_auto_lock_*``), outer
regularization (``use_outer_center_regularization`` and
``outer_reg_*``), central regularization (``central_reg_*``), and
curve-of-growth photometry (``compute_cog``). See the field
descriptions below.
"""

import re
import warnings
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config import _check_outer_reg_tolerance, _reject_removed_options, _set_field_quietly

# Band-name regex: must start with a letter, then letters/digits/underscores
# only. Hyphens and other punctuation are rejected so that band strings
# can be used verbatim as FITS column suffixes (e.g. ``intens_g``,
# ``intens_HSC_G``). See decision D8.
_BAND_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _per_band_values(
    field_name: str, value: Union[None, Dict[str, float], List[float]], bands: List[str]
) -> Optional[Dict[str, float]]:
    """Check a per-band field (dict keyed by band, or list aligned with ``bands``) and return it as a dict.

    Every band needs exactly one value, and each value must be a positive finite
    number. ``None`` passes through. Shared by ``band_weights``, ``band_noise`` and a
    per-band ``sigma_bg``, so their error messages read alike.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        missing = set(bands) - set(value.keys())
        extra = set(value.keys()) - set(bands)
        if missing:
            raise ValueError(
                f"{field_name} is missing keys for bands {sorted(missing)}. When {field_name} is a "
                f"dict, every band in `bands` must have a corresponding key."
            )
        if extra:
            raise ValueError(f"{field_name} contains keys {sorted(extra)} that are not in `bands` {bands!r}.")
        values = [value[band] for band in bands]
    else:
        if len(value) != len(bands):
            raise ValueError(
                f"{field_name} list has length {len(value)} but `bands` has length {len(bands)}. "
                f"The list form of {field_name} must align with `bands` element-for-element."
            )
        values = list(value)
    for band, entry in zip(bands, values):
        if not (isinstance(entry, (int, float)) and entry > 0 and entry == entry and entry != float("inf")):
            raise ValueError(
                f"{field_name}[{band!r}] = {entry!r} is not a positive finite float. Each value must be > 0 and finite."
            )
    return {band: float(entry) for band, entry in zip(bands, values)}


class IsosterConfigMB(BaseModel):
    """
    Configuration for multi-band isoster.

    The fitter consumes multiple aligned same-pixel-grid images of the
    same target, fits a single shared geometry per SMA, and reports
    per-band intensities and per-band harmonic deviations. See
    ``docs/10-multiband.md`` for the full user-facing reference.

    **Maturity.** The default configuration — shared validity, joint
    per-band intercepts, ``geometry_parameterized_solve=True`` and
    ``multiband_higher_harmonics='independent'``, in OLS or WLS — is
    supported as of 2026-08-15. Two options sit outside that guarantee,
    in different ways, and the difference matters:

    * ``multiband_higher_harmonics`` in
      ``{'simultaneous_in_loop', 'simultaneous_original'}`` is
      **experimental** and emits a ``UserWarning`` when selected.
    * ``loose_validity=True`` is **supported but non-default**. It is
      correct and tested end to end and does *not* warn; it is off by
      default only because turning it on changes every result on data with
      per-band masks. It is a masking-policy choice, not an unfinished
      feature.

    The B=5 path has synthetic coverage only.

    **Stop codes** are inherited from single-band isoster (see
    :class:`isoster.config.IsosterConfig`).

    **Validation** follows the single-band config: an unknown (for example
    misspelt) field name raises an error, and a value assigned after
    construction is validated like one given at construction, model checks
    included.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # --- Multi-band-only fields ---

    bands: List[str] = Field(
        ...,
        min_length=1,
        description="Ordered list of band names. Must match the input images "
        "list element-for-element. Each name must match the regex "
        "``^[A-Za-z][A-Za-z0-9_]*$`` (letter then letters/digits/underscores). "
        "No duplicates. The strings appear verbatim as FITS column suffixes, "
        "e.g. ``bands=['g', 'r']`` produces ``intens_g`` and ``intens_r``.",
    )
    reference_band: str = Field(
        ...,
        description="Name of the band used for driver scalar decisions: ``sma0`` "
        "initial-guess fallback, first-isophote-retry intensity interpretation, the "
        "image and mask of the first-isophote moment rescue, single-scalar "
        "gradient/SNR for QA plotting. Must be one of ``bands``. Under the default "
        "harmonic_combination='joint' it does not affect the joint geometry or the "
        "per-band intensity columns; under harmonic_combination='ref' the geometry, "
        "the gradient and its maxgerr test come from this band alone.",
    )
    band_weights: Optional[Union[Dict[str, float], List[float]]] = Field(
        default=None,
        description="Per-band scalar weights ``w_b`` for the joint normal "
        "equations. Each band's row block contributes ``A_b^T W_b A_b`` with "
        "``W_b = w_b · I`` in OLS, or ``W_b = diag(w_b / variance_b(pixel))`` "
        "in WLS. Either a dict keyed by band name (every band must have a key) "
        "or a list aligned with ``bands`` (length ``B``). Each weight must be "
        "positive and finite. ``None`` (default) means uniform weights "
        "``w_b = 1.0``. With ``band_noise_normalization=True`` (default since 1.7.0) the "
        "solve sees each band in units of its own noise ``s_b``, so a weight is a relative "
        "preference on top of the noise weighting: the effective weight is ``w_b / s_b**2``.",
    )
    band_noise_normalization: bool = Field(
        default=True,
        description="Make the joint fit independent of each band's flux units (1.7.0).\n\n"
        "Before the fit each band's image is divided by its own noise scale ``s_b`` (its "
        "variance map by ``s_b**2``, a per-band ``sigma_bg`` by ``s_b``); the fitter runs "
        "on these noise-unit images, and every output column in a band's flux units is "
        "multiplied back by ``s_b``. Multiplying one band's image (and its variance map) "
        "by a constant then changes nothing in the geometry, the iteration counts or the "
        "stop codes, and scales that band's flux columns by the constant.\n\n"
        "``s_b`` is ``band_noise[b]`` when given. Otherwise, with variance maps, the "
        "square root of the median of the band's usable variances; without them, "
        "``1.4826 * MAD / sqrt(6)`` of the second differences ``I(x-2) - 2 I(x) + I(x+2)`` "
        "of usable pixels two apart (rows and columns), measured on a strided subsample of "
        "about 20 000 differences; variance maps are preferred for resampled coadds, whose "
        "pixel-to-pixel noise the image estimate can misread. The image estimate leaves out "
        "blank runs (five equal pixels in a row: an area without data filled with zeros or a "
        "constant) and warns, naming the band, when they are more than 10 % of its stencils. "
        "A noise-free galaxy does not read as zero noise (its profile's curvature is read as "
        "noise), so pass ``band_noise`` or variance maps for noise-free mocks. "
        "If the estimate is zero or not finite (a map without a usable entry; an image all "
        "masked or blank, or flat or planar without noise) the scale falls back, with a "
        "warning naming the source used, to the image's second differences (with maps), then "
        "to a robust spread of the band's pixel values; both scale with the band's flux, so "
        "the fit stays unit-independent. Only the last resort, 1.0 (a constant or empty "
        "band), does not. The scales used are reported in "
        "``result['band_noise_scales']`` and how each was obtained in "
        "``result['band_noise_sources']``.\n\n"
        "The pooled columns ``grad``, ``grad_error`` and ``rms`` are then in units of each "
        "band's noise (dimensionless). ``band_weights`` keep their meaning as a relative "
        "preference: the effective weight is ``w_b / s_b**2``, so weights already set to "
        "``1 / sigma_b**2`` by hand would count the noise twice.\n\n"
        "``False`` gives the 1.6.0 fit, to rounding since 1.8.0 (the geometry then moves when one "
        "band's units change). Transitional: planned for removal after a release or two. With one band "
        "the fit is single-band isoster, which does not depend on the flux units, and the "
        "setting has no effect.",
    )
    band_noise: Optional[Union[Dict[str, float], List[float]]] = Field(
        default=None,
        description="Each band's noise per pixel, in that band's flux units, used as the "
        "noise scale ``s_b`` of ``band_noise_normalization`` instead of the estimate "
        "(1.7.0). A dict keyed by band name (every band) or a list aligned with ``bands``; "
        "each value positive and finite. Ignored when ``band_noise_normalization=False``.",
    )
    harmonic_combination: Literal["joint", "ref"] = Field(
        default="joint",
        description="Strategy for combining per-band harmonic information into "
        "the geometry update. ``'joint'`` (default): solve a single "
        "``(B + 4)``-column design matrix once per iteration (B per-band "
        "intercepts plus four shared geometry columns), with per-band "
        "``I0_b`` nuisance parameters and shared ``(A1, B1, A2, B2)`` "
        "geometric coefficients. ``'ref'``: drive geometry from the reference "
        "band only; other bands are passive (post-hoc intensity and harmonic "
        "extraction). Use ``'ref'`` for debugging or when the joint solver "
        "is suspected of misbehaving.",
    )
    geometry_parameterized_solve: bool = Field(
        default=True,
        description="Fit shared *geometry steps* instead of a shared harmonic "
        "amplitude.\n\n"
        "A common geometry step ``delta`` produces a ring harmonic of amplitude "
        "``delta * grad_b`` in band ``b``, so one shared amplitude across bands "
        "is a misspecified model whenever the bands have different radial "
        "gradients: it fits ``delta`` times a weight-averaged gradient, which "
        "then has to be divided back out by a separately pooled gradient. With "
        "``True`` each band's harmonic columns are scaled by that band's "
        "gradient, so the shared parameters are the geometry steps themselves.\n\n"
        "Effect: the effective per-band weight becomes ``w_b * grad_b**2 / "
        "var_b`` (minimum-variance) rather than ``w_b / var_b``. Measured on "
        "synthetic truth, this cuts the scatter of the recovered geometry by "
        "roughly 25% wherever the two weightings disagree — on HSC g/r/i the "
        "amplitude weighting was close to inverted against the bands' "
        "information content — and changes nothing where they agree. It also "
        "improves OLS, where the amplitude form weights bands equally "
        "regardless of how much geometric signal each carries.\n\n"
        "The scaling uses the previous iteration's per-band gradients, which "
        "are slowly-varying nuisance scale factors; the first iteration of each "
        "isophote falls back to the amplitude form.\n\n"
        "Threaded into every solve path — shared and loose validity, joint and "
        "decoupled intercepts, plain and simultaneous higher harmonics — so the "
        "parameterisation does not depend on which other options are set.\n\n"
        "Default ``True`` since 2026-08-15. Set ``False`` to reproduce earlier "
        "results or to compare the two parameterisations. With ``False`` the "
        "shared amplitude is in raw flux units, so a bright band's harmonics "
        "leak into a faint band's intercept on partial rings; the fit warns "
        "when the bands' intensities at the first ring differ by more than "
        "``AMPLITUDE_SOLVE_FLUX_RATIO_WARNING`` (30; 1.6.0).",
    )
    fit_per_band_intens_jointly: bool = Field(
        default=True,
        description="Controls how per-band ``intens_<b>`` (a.k.a. the "
        "per-band intercept ``I0_b``) is computed at each isophote.\n"
        "\n"
        "When ``True`` (default, ``'joint'`` / coupled mode), the joint "
        "design matrix carries ``B`` per-band intercept columns alongside "
        "the shared ``(A1, B1, A2, B2)`` geometric harmonics, giving a "
        "``(B*N, B + 4)`` weighted-least-squares system. ``intens_<b>`` "
        "comes directly from the matrix solve, so the per-band intercept "
        "is co-fit with the harmonic deformations: on partial rings "
        "(masked sectors, loose validity) the joint solve absorbs the "
        "harmonic-shape coupling between bands and corrects each band's "
        "intercept accordingly. On full rings, ``sin(nφ)`` and ``cos(nφ)`` "
        "are mathematically orthogonal to the constant column over "
        "``[0, 2π]`` and the joint coefficient is numerically equivalent "
        "to the per-band inverse-variance-weighted mean.\n"
        "\n"
        "When ``False`` (``'ring_mean'`` / decoupled mode), the per-band "
        "intercept columns are dropped from the design matrix. "
        "``intens_<b>`` is computed independently as the per-band "
        "inverse-variance-weighted ring mean (or simple mean under OLS) "
        "and the geometric ``(A1, B1, A2, B2)`` solve runs on "
        "``intens - mean`` residuals. Use this when you have already "
        "subtracted sky upstream and want to interpret each band's "
        "intercept as a pure ring statistic decoupled from the harmonic "
        "fit. Mutually exclusive with ``harmonic_combination='ref'`` "
        "(ref-mode side-steps the joint solve entirely)."
        "\n\n"
        "**Note on integrator scope:** with ``integrator='mean'`` "
        "(default), both modes report a (weighted) ring mean for "
        "``intens_<b>`` — full rings are numerically identical since "
        "``sin(nφ)``/``cos(nφ)`` are orthogonal to the constant "
        "column over ``[0, 2π]``. With ``integrator='median'``, "
        "``intens_<b>`` is the per-band ring median — but only in "
        "this decoupled mode: the median is non-linear and cannot "
        "ride inside the joint matrix solve, so the validator "
        "hard-errors on ``integrator='median'`` combined with "
        "``fit_per_band_intens_jointly=True``. See the ``integrator`` "
        "field description for the full scope.",
    )

    # --- D9 backport: per-band loose validity ---
    loose_validity: bool = Field(
        default=False,
        description="Relax the cross-band shared-validity AND. With "
        "``False`` (default), a sample is dropped from every band if any "
        "band fails (mask, NaN, non-positive variance) at that location. "
        "With ``True``, each band keeps its own surviving samples; the "
        "joint design matrix becomes block-diagonal in the per-band "
        "intercept columns and uses each band's own kept angles. A band "
        "that falls below the per-band thresholds at a given isophote is "
        "dropped from the joint solve at that isophote (its ``intens_<b>`` "
        "is reported as NaN); the surviving bands still constrain the "
        "shared geometry. Whole-isophote ``stop_code=3`` only fires when "
        "fewer than 2 bands survive. Decision D9 backport (locked "
        "2026-05-01).",
    )
    loose_validity_min_per_band_count: int = Field(
        default=6,
        ge=1,
        description="Per-band absolute minimum surviving-sample count "
        "under loose validity. A band with fewer than this many kept "
        "samples at a given isophote is dropped from the joint solve at "
        "that isophote. Default 6 mirrors the single-band 5-parameter "
        "minimum + 1 sample of slack. Ignored when ``loose_validity=False``.",
    )
    loose_validity_min_per_band_frac: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Per-band minimum surviving-sample fraction under "
        "loose validity (kept / sampled). A band below this fraction at a "
        "given isophote is dropped from the joint solve at that isophote. "
        "Default 0.2. Ignored when ``loose_validity=False``.",
    )
    loose_validity_band_normalization: Literal["none", "per_band_count"] = Field(
        default="none",
        description="Per-band normalization of the joint harmonic solve "
        "under loose validity. ``'none'`` (default): ``w_b`` (divided by the "
        "sample's variance with variance maps) weights every row of band "
        "``b``, so a band contributes in proportion to its own kept-sample "
        "count ``N_b``. ``'per_band_count'``: each band's rows are further "
        "weighted by ``1/N_b`` (its design-matrix block row-scaled by "
        "``√(1/N_b)``), so without variance maps a band's total weight in "
        "the solve is ``w_b`` whatever its ``N_b``. Use it to keep the "
        "user-specified ``band_weights`` meaning across mask-induced "
        "per-band sample-count differences. The setting acts on the solve "
        "only: the combined gradient is pooled with the same per-band "
        "weights in both settings (``w_b`` without variance maps, "
        "``w_b · Σ 1/var`` over the band's kept samples with them) and does "
        "not use ``N_b``. Requires ``loose_validity=True`` (rejected at "
        "construction otherwise — meaningless under shared validity since "
        "all ``N_b`` are identical).",
    )

    # --- Geometry initialization (copied from IsosterConfig) ---
    x0: Optional[float] = Field(
        None,
        allow_inf_nan=False,
        description="Initial center x coordinate. If None, uses the middle of the pixel grid, (w - 1) / 2.",
    )
    y0: Optional[float] = Field(
        None,
        allow_inf_nan=False,
        description="Initial center y coordinate. If None, uses the middle of the pixel grid, (h - 1) / 2.",
    )
    eps: float = Field(0.2, ge=0.0, lt=1.0, allow_inf_nan=False, description="Initial ellipticity.")
    pa: float = Field(0.0, allow_inf_nan=False, description="Initial position angle in radians.")

    # --- SMA grid (copied) ---
    sma0: float = Field(10.0, gt=0.0, description="Starting semi-major axis length.")
    minsma: float = Field(0.0, ge=0.0, allow_inf_nan=False, description="Minimum SMA to fit.")
    maxsma: Optional[float] = Field(
        None, gt=0.0, allow_inf_nan=False, description="Maximum SMA to fit. If None, uses image hypotenuse/2."
    )
    astep: float = Field(0.1, gt=0.0, description="Step size for SMA growth.")
    linear_growth: bool = Field(False, description="If True, sma = sma + astep. Else sma = sma * (1 + astep).")

    # --- Iteration / convergence (copied) ---
    maxit: int = Field(50, gt=0, description="Maximum iterations per isophote.")
    minit: int = Field(6, gt=0, description="Minimum iterations per isophote.")
    conver: float = Field(0.05, gt=0.0, description="Convergence threshold (max harmonic amplitude / rms).")
    convergence_scaling: Literal["none", "sector_area", "sqrt_sma"] = Field(
        default="sector_area",
        description="Scale convergence threshold with SMA. See "
        ":class:`isoster.config.IsosterConfig` for option meanings.",
    )
    sigma_bg: Optional[Union[float, Dict[str, float], List[float]]] = Field(
        default=None,
        description="Explicit background noise level (sigma) per pixel. As in single-band: a "
        "lower bound on the scatter in the convergence test and, without a variance map, on "
        "each band's noise behind every geometry and intensity error.\n\n"
        "A scalar (> 0) is the same raw number in every band, as before 1.7.0. A dict keyed "
        "by band name (every band) or a list aligned with ``bands`` gives each band its own "
        "value, in that band's flux units (each positive and finite; 1.7.0). With "
        "``band_noise_normalization=True`` each value is divided by its band's noise scale "
        "before the fit, like the image. The convergence test floors the pooled scatter at "
        "the band-weighted quadratic mean ``sqrt(sum(w_b sigma_b**2) / sum(w_b))`` of the "
        "values (the reference band's own value under ``harmonic_combination='ref'``), which "
        "is the scalar itself when every band has the same value.",
    )
    use_corrected_errors: bool = Field(
        default=True,
        description="Include the gradient uncertainty term in geometric error "
        "propagation. Same semantics as single-band.",
    )
    use_lazy_gradient: bool = Field(
        default=True,
        description="Use lazy gradient evaluation (gradient cached across "
        "iterations unless convergence stalls). Same semantics as single-band.",
    )

    # --- Geometry update control (copied) ---
    geometry_damping: float = Field(0.7, gt=0.0, le=1.0, description="Damping factor for geometry updates.")
    clip_max_shift: Optional[float] = Field(5.0, gt=0.0, description="Max center shift per iteration (pixels).")
    clip_max_pa: Optional[float] = Field(0.5, gt=0.0, description="Max PA change per iteration (radians).")
    clip_max_eps: Optional[float] = Field(0.1, gt=0.0, description="Max ellipticity change per iteration.")
    geometry_convergence: bool = Field(
        default=False,
        description="Enable secondary convergence based on geometry stability.",
    )
    geometry_tolerance: float = Field(0.01, gt=0.0, description="Threshold for geometry convergence.")
    geometry_stable_iters: int = Field(3, ge=2, description="Consecutive stable iterations required.")
    geometry_update_mode: Literal["largest", "simultaneous"] = Field(
        default="largest",
        description="Geometry update strategy: ``'largest'`` (coordinate descent) "
        "or ``'simultaneous'`` (update all four geometry parameters per iteration).",
    )

    # --- Quality control (copied) ---
    sclip: float = Field(3.0, gt=0.0, description="Sigma clipping threshold.")
    nclip: int = Field(1, ge=0, description="Number of sigma clipping iterations.")
    sclip_low: Optional[float] = Field(None, description="Lower sigma clipping threshold.")
    sclip_high: Optional[float] = Field(None, description="Upper sigma clipping threshold.")
    fflag: float = Field(0.5, ge=0.0, le=1.0, description="Maximum fraction of flagged data.")
    maxgerr: float = Field(0.5, gt=0.0, description="Maximum relative error in local radial gradient.")

    # --- Geometry constraints (copied) ---
    fix_center: bool = Field(False, description="Fix center coordinates during fitting.")
    fix_pa: bool = Field(False, description="Fix position angle during fitting.")
    fix_eps: bool = Field(False, description="Fix ellipticity during fitting.")

    # --- Higher-order harmonics (multiband_higher_harmonics enum) ---
    multiband_higher_harmonics: Literal[
        "independent",
        "shared",
        "simultaneous_in_loop",
        "simultaneous_original",
    ] = Field(
        default="independent",
        description="Strategy for higher-order (n>=3) harmonic fitting "
        "across bands. ``'independent'`` (default): per-band post-hoc "
        "fits, one per band per order, uncoupled across bands "
        "(reproduces Stage-1 behavior bit-identically). ``'shared'``: "
        "after joint geometry has converged, run ONE post-hoc joint "
        "WLS/OLS solve for a higher-order coefficient shared across all "
        "bands; (A1, B1, A2, B2) and per-band ``I0_b`` stay frozen at "
        "their converged-loop values. ``'simultaneous_in_loop'``: "
        "extend the joint design matrix every iteration to "
        "``(B*N, B + 4 + 2*len(harmonic_orders))`` with shared "
        "higher-order columns; all coefficients fit jointly inside the "
        "iteration loop (Ciambur 2015 in-loop variant). "
        "``'simultaneous_original'``: standard 5-param iteration loop, "
        "then ONE post-hoc joint solve over all orders simultaneously "
        "(Ciambur 2015 original variant).\n\n"
        "**What the Schema-1 columns hold differs by mode**, and "
        "``result['harmonics_shared']`` is the flag that says which "
        "convention applies. Under ``'independent'`` the per-band "
        "``a3_<b>``, ... columns are already Bender-normalised (the "
        "single-band ``compute_deviations`` solver normalises at fit "
        "time) and must not be normalised again. Under ``'shared'`` they "
        "are raw and **band-distinct**: the solve fits one dimensionless "
        "shape (each band's columns scaled by ``-sma*grad_b``) and "
        "converts back through each band's own scale, so the invariant is "
        "that they all normalise to one value. Under ``'simultaneous_*'`` "
        "they are raw: one intensity residual shared by every band in the "
        "units the solve reads, which is each band's noise units under "
        "``band_noise_normalization`` (1.7.0; stored as that amplitude "
        "times each band's noise scale, so band-distinct) and raw flux "
        "units otherwise (identical across bands, 1.6.0). Either way it "
        "is a shared residual rather than a shared shape — one of the two "
        "reasons those modes keep their experimental warning. "
        "Section 6 of plan-2026-04-29-multiband-feasibility.md.",
    )
    harmonic_orders: List[int] = Field(
        default_factory=lambda: [3, 4],
        description="Higher-order harmonic orders fit for isophote "
        "deviations under all ``multiband_higher_harmonics`` modes. "
        "Default ``[3, 4]`` matches the Stage-1 hardcoded behavior. "
        "Each entry must be an int >= 3 (orders 1 and 2 are reserved "
        "for the geometric harmonics driving the iteration loop). "
        "Duplicates are rejected; the list is unique-sorted on "
        "construction. Mirrors the single-band "
        "``IsosterConfig.harmonic_orders`` field.",
    )

    # --- Outputs / features (copied, with multi-band restrictions) ---
    compute_errors: bool = Field(True, description="Calculate parameter errors.")
    compute_deviations: bool = Field(True, description="Calculate higher-order harmonic deviations (a3, b3, a4, b4).")
    full_photometry: bool = Field(False, description="Calculate flux integration metrics (tflux_e, etc.).")
    compute_cog: bool = Field(
        default=False,
        description="Calculate per-band curve-of-growth photometry. When "
        "True, the driver runs a multi-band CoG over the assembled "
        "isophote list after the inward + outward sweeps complete and "
        "stamps the following columns onto each row dict (and thereby "
        "into the Schema-1 ISOPHOTES table):\n"
        "\n"
        "  - **per-band**: ``cog_<b>`` (cumulative flux through this "
        "isophote in band ``b``), ``cog_annulus_<b>`` (annular flux for "
        "this isophote in band ``b``).\n"
        "  - **shared**: ``area_annulus`` (annular area in pixel², "
        "geometry-only), ``flag_cross`` (bool, isophote crossing flag), "
        "``flag_negative_area`` (bool, negative-annular-area flag).\n"
        "\n"
        "Per-band columns appear when ``compute_cog=True``; Schema 1 "
        "stays additive otherwise. The shared columns mirror single-"
        "band semantics; per-band columns are unique to multi-band and "
        "match the Stage-3 Stage-D decision (plan section 7 S7) to put "
        "CoG output in the main per-isophote table rather than a "
        "separate HDU.",
    )
    debug: bool = Field(
        False,
        description="Include debug info in results (per-band gradient columns). ndata and nflag are "
        "written on every row regardless.",
    )

    # --- Integrator (restricted: no 'adaptive'; the multi-band path switches
    # --- integrator on the LSB auto-lock via lsb_auto_lock_integrator instead) ---
    integrator: Literal["mean", "median"] = Field(
        default="mean",
        description="Integration method for flux statistics derived from a "
        "single ring of pixels. ``'adaptive'`` is intentionally not "
        "supported: single-band's SMA-threshold switch "
        "(``lsb_sma_threshold``) has no multi-band counterpart — the "
        "locked-region integrator is set by ``lsb_auto_lock_integrator`` "
        "instead.\n"
        "\n"
        "**Affects three distinct quantities** (Stage-3, plan Section 7 S1–S2):\n"
        "  (a) per-band gradient computation (``compute_joint_gradient``);\n"
        "  (b) forced-photometry fallback used by the driver for the "
        "central pixel and as a fail-safe when the iterative fit cannot "
        "converge;\n"
        "  (c) per-band ``intens_<b>`` at converged isophotes — but ONLY "
        "in the decoupled intercept mode (``fit_per_band_intens_jointly="
        "False``). The matrix-mode joint LS solve cannot host a median "
        "(non-linear), so ``integrator='median'`` is gated to the "
        "decoupled path: the validator hard-errors on "
        "``integrator='median' ∧ fit_per_band_intens_jointly=True``. In "
        "the decoupled path with ``integrator='median'``, "
        "``intens_<b>`` is the per-band median of the ring samples "
        "(plain ``np.median``; sample sigma-clipping has already been "
        "applied upstream by the sclip/nclip pipeline). With "
        "``integrator='mean'``, both intercept modes give a "
        "(weighted) ring mean — full rings are numerically identical "
        "since ``sin(nφ)``/``cos(nφ)`` are orthogonal to the constant "
        "column over ``[0, 2π]``.",
    )

    # --- Eccentric anomaly sampling (copied) ---
    use_eccentric_anomaly: bool = Field(
        default=False,
        description="Use eccentric anomaly for uniform ellipse sampling "
        "(recommended for ε > 0.3). Same semantics as single-band.",
    )

    # --- Ring sampling kernel (copied, 1.1.0) ---
    sampling_interpolation: str = Field(
        "cubic",
        pattern="^(bilinear|cubic)$",
        description="Interpolation used to read every band along each ellipse. 'cubic' "
        "(default, as in single-band since 1.1.0) reads prefiltered cubic B-spline "
        "coefficients, computed once per band; 'bilinear' averages the four surrounding "
        "pixels and overestimates a steep convex profile between pixel centres. Same "
        "semantics, fallbacks and costs as the single-band field; variance maps and masks "
        "are always read bilinearly and nearest-pixel respectively.",
    )
    sampling_cubic_min_sma: float = Field(
        0.0,
        ge=0.0,
        description="With sampling_interpolation='cubic', rings with sma below this value "
        "(pixels) are still read bilinearly. Same semantics as single-band.",
    )
    sampling_cubic_max_sma: float = Field(
        0.0,
        ge=0.0,
        description="With sampling_interpolation='cubic', rings with sma above this value "
        "(pixels) are read bilinearly instead. Same semantics as single-band.",
    )

    # --- Permissive geometry mode (copied) ---
    permissive_geometry: bool = Field(
        default=False,
        description="Enable permissive geometry updates (photutils-style). Same semantics as single-band.",
    )

    # --- First-isophote robustness (copied) ---
    max_retry_first_isophote: int = Field(
        default=3,
        ge=0,
        le=20,
        description="Maximum retry attempts for the first isophote. Same semantics as single-band, "
        "including the second-moment rescue (moments of the reference band); 0 disables both.",
    )
    first_isophote_fail_count: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Consecutive initial-isophote failures before declaring "
        "FIRST_FEW_ISOPHOTE_FAILURE. Same semantics as single-band.",
    )

    # --- Stage-3 Stage-F: central-region geometry regularization ---
    # Same rule as the single-band central_reg_* family. Geometry is shared
    # across bands, so there is no per-band choice to make.
    use_central_regularization: bool = Field(
        default=False,
        description="Stabilize the innermost rings. Among the iterations of a "
        "ring, the fit prefers one whose geometry is close to the previous "
        "ring's: a penalty for the change is added to the harmonic amplitude "
        "that ranks the iterations. The penalty fades with radius as "
        "``exp(-(sma / central_reg_sma_threshold)^2)``. Same rule as "
        "single-band.",
    )
    central_reg_sma_threshold: float = Field(
        default=5.0,
        gt=0.0,
        description="SMA threshold (pixels) for central regularization. "
        "Penalty strength decays as ``exp(-(sma/threshold)²)`` and is "
        "essentially zero beyond ~3× threshold.",
    )
    central_reg_strength: float = Field(
        default=1.0,
        ge=0.0,
        description="Strength of the central regularization at sma=0, in "
        "units of the ring's harmonic-amplitude noise per unit squared "
        "geometry change (pixels for the center, dimensionless for eps, "
        "radians for pa). Measuring the penalty in noise units makes it "
        "independent of the images' flux units. 0 = off, 1 = moderate, "
        "10 = strong.",
    )
    central_reg_weights: Dict[str, float] = Field(
        default_factory=lambda: {"eps": 1.0, "pa": 1.0, "center": 1.0},
        description="Per-axis weights for the central-region penalty. "
        "Default ``{eps: 1, pa: 1, center: 1}`` damps eps / PA / center "
        "uniformly. Unknown keys are rejected; valid keys: ``eps``, "
        "``pa``, ``center``.",
    )

    # --- Outer regularization: same rule and fields as single-band ---
    use_outer_center_regularization: bool = Field(
        default=False,
        description="Enable the outer regularization: on outward rings, each "
        "geometry step (center, eps, pa) is shrunk according to how well the "
        "ring's data constrain that parameter. Where the data fix a parameter "
        "much better than ``outer_reg_tolerance`` the ring moves freely; "
        "where they do not, it stays near the previous ring. The rule "
        "compares the joint fit's own noise with a tolerance, so the fit does "
        "not change when all images are multiplied by a constant. Geometry "
        "is never frozen (unlike ``lsb_auto_lock``). Skipped under "
        "``multiband_higher_harmonics='simultaneous_in_loop'``. Disabled by "
        "default.",
    )
    outer_reg_strength: float = Field(
        default=3.0,
        ge=0.0,
        description="Strength of the outer regularization. With s = (1-sigma "
        "uncertainty of a parameter on this ring) / (its tolerance), the step "
        "is multiplied by ``1 / (1 + strength * s^2)``. Default 3.0 "
        "as in single-band; 10 is a stronger setting.",
    )
    outer_reg_tolerance: Dict[str, float] = Field(
        default_factory=lambda: {"center": 0.05, "eps": 0.05, "pa": 0.1},
        description="Geometry change the data must be able to detect before a "
        "ring moves freely: ``center`` as a fraction of sma, ``eps`` "
        "dimensionless, ``pa`` in radians. A ring whose 1-sigma uncertainty "
        "on a parameter equals the tolerance has that step halved at "
        "strength 1. All three keys are required and must be positive; "
        "``float('inf')`` leaves that parameter undamped.",
    )
    outer_reg_sma_onset: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Optional radius (pixels) at which the outer "
        "regularization switches on. ``None`` (default): the full strength "
        "applies at every outward ring, and the noise scaling alone keeps "
        "bright rings free. When set, the strength is multiplied by the "
        "logistic ramp ``1 / (1 + exp(-(sma - onset) / width))``.",
    )
    outer_reg_sma_width: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Width (pixels) of the logistic ramp; only used when "
        "``outer_reg_sma_onset`` is set. ``None`` (default) means "
        "``0.4 * outer_reg_sma_onset``.",
    )

    # --- Stage-3 Stage-C: automatic LSB geometry lock (lsb_auto_lock_*) ---
    # Backport of single-band lsb_auto_lock. Once the joint combined
    # gradient degrades, freeze the shared geometry and switch the
    # remaining outward isophotes to the configured locked integrator.
    # Mirrors single-band semantics; trigger surface is the joint
    # combined gradient (plan S3); lock anchor is the converged shared
    # geometry (S4) — no per-band lock state.
    lsb_auto_lock: bool = Field(
        default=False,
        description="Enable automatic LSB geometry lock on the outward "
        "sweep. When True, fitting starts in free-geometry mode; once "
        "the joint combined gradient quality degrades (relative joint "
        "gradient error above ``lsb_auto_lock_maxgerr`` for "
        "``lsb_auto_lock_debounce`` consecutive outward isophotes, or "
        "a stop_code=-1 hits), the lock commits: remaining outward "
        "isophotes inherit the anchor's shared geometry (frozen "
        "``x0``, ``y0``, ``eps``, ``pa``) and switch to the configured "
        "``lsb_auto_lock_integrator``. Inward growth and the central "
        "pixel are unaffected. Trigger surface is the **joint combined "
        "gradient** (plan section 7 S3): tune ``reference_band`` and "
        "``band_weights`` to influence which band(s) drive the trigger.\n"
        "\n"
        "**Designed for massive ellipticals / cD galaxies with extended "
        "LSB envelopes** — the regime where the inner geometry is the "
        "best estimate of the outer envelope's geometry and a hard lock "
        "is the right LSB stabilizer. **Do NOT enable by default on "
        "arbitrary galaxy types**: on systems with genuine outer-disc "
        "geometry evolution (barred galaxies, S0/spiral systems with "
        "a real bulge → disc transition, BCG → ICL transitions), the "
        "lock will pin the outer envelope to the inner geometry and "
        "obscure real structural change. For those targets, "
        "either leave the lock off, or raise ``lsb_auto_lock_maxgerr`` "
        "(e.g. to 0.5, matching the free-fit ``maxgerr``) so the lock "
        "delays firing until the gradient is genuinely lost. Default "
        "False.",
    )
    lsb_auto_lock_maxgerr: float = Field(
        default=0.3,
        gt=0.0,
        description="Trigger threshold on the relative joint gradient "
        "error ``|grad_err_joint / grad_joint|``. The lock commits when "
        "this threshold is exceeded on ``lsb_auto_lock_debounce`` "
        "consecutive outward isophotes. Default 0.3 is stricter than "
        "the free-fit ``maxgerr`` (0.5) so the lock fires before a "
        "stop_code=-1 would have.",
    )
    lsb_auto_lock_debounce: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Consecutive triggered outward isophotes required "
        "before the LSB lock commits. Debounces single-isophote noise "
        "spikes. The lock anchor is the isophote immediately BEFORE "
        "the streak. Default 2 mirrors single-band.",
    )
    lsb_auto_lock_integrator: Literal["mean", "median"] = Field(
        default="median",
        description="Integrator used for the locked-region isophotes. "
        "Default ``'median'`` for robustness against contaminants that "
        "the fixed-geometry path would otherwise average in. When set "
        "to ``'median'``, the validator requires "
        "``fit_per_band_intens_jointly=False`` (plan S1: median cannot "
        "ride inside the matrix-mode joint LS solve) so the lock-fire "
        "path produces a config the fitter accepts.",
    )

    # --- Read-only field surfaced after driver entry ---
    # ``variance_mode`` is auto-derived from whether ``variance_maps`` is
    # provided to ``fit_image_multiband``. It is exposed as a config field
    # so the resolved-config record (saved to the FITS CONFIG HDU)
    # captures it. Users do not set it directly; the driver assigns it
    # before serialization.
    variance_mode: Optional[Literal["wls", "ols"]] = Field(
        default=None,
        description="Auto-derived: 'wls' when variance maps are provided to "
        "the driver, 'ols' otherwise. Users should not set this directly.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_renamed_fields(cls, data):
        """Hard-error on the old ``fix_per_band_background_to_zero`` field.

        Renamed to :attr:`fit_per_band_intens_jointly` (with inverted
        polarity) in the Section 6 cleanup. The multi-band path is
        pre-production so we take a clean break: the old name is no
        longer accepted and there's no auto-translation. Users see an
        error pointing at the new field, which says more than the
        generic ``extra="forbid"`` rejection of any other unknown name.
        """
        if isinstance(data, dict) and "fix_per_band_background_to_zero" in data:
            old = data["fix_per_band_background_to_zero"]
            new = "fit_per_band_intens_jointly={}".format(not bool(old))
            raise ValueError(
                f"`fix_per_band_background_to_zero` has been renamed to "
                f"`fit_per_band_intens_jointly` with inverted polarity. "
                f"Replace `fix_per_band_background_to_zero={old!r}` with "
                f"`{new}`. See `fit_per_band_intens_jointly` in "
                f"docs/10-multiband.md for the rationale."
            )
        # Options removed in 1.3.0 raise the same error as in single-band.
        return _reject_removed_options(data)

    @model_validator(mode="after")
    def _check_multiband_consistency(self):
        """Validate multi-band-specific consistency rules."""
        # --- bands: regex + uniqueness (D8) ---
        for band in self.bands:
            if not _BAND_NAME_RE.match(band):
                raise ValueError(
                    f"band name {band!r} does not match the required regex "
                    f"'^[A-Za-z][A-Za-z0-9_]*$'. Band names must start with a "
                    f"letter and contain only letters, digits, and underscores. "
                    f"Hyphens and other punctuation are not allowed because "
                    f"band names appear verbatim as FITS column suffixes."
                )
        if len(set(self.bands)) != len(self.bands):
            seen = set()
            duplicates = [b for b in self.bands if b in seen or seen.add(b)]
            raise ValueError(f"bands contains duplicates: {duplicates}. Each band name must be unique.")

        # --- reference_band must be in bands (D3) ---
        if self.reference_band not in self.bands:
            raise ValueError(f"reference_band {self.reference_band!r} must be one of bands {self.bands!r}.")

        # --- per-band values: band_weights (D12), band_noise and a per-band sigma_bg (1.7.0) ---
        for field_name in ("band_weights", "band_noise"):
            _per_band_values(field_name, getattr(self, field_name), self.bands)
        if isinstance(self.sigma_bg, (dict, list)):
            _per_band_values("sigma_bg", self.sigma_bg, self.bands)
        elif self.sigma_bg is not None and not self.sigma_bg > 0.0:
            raise ValueError(f"sigma_bg = {self.sigma_bg!r} must be > 0.")

        # --- iteration consistency (copied from single-band) ---
        if self.maxsma is not None and self.maxsma < self.minsma:
            raise ValueError(f"maxsma ({self.maxsma}) must be greater than minsma ({self.minsma}).")
        if self.minit > self.maxit:
            raise ValueError(f"minit ({self.minit}) must be <= maxit ({self.maxit}).")

        # Loose validity needs at least two bands. The joint solve requires two
        # surviving bands to be meaningful, so at B=1 every isophote would fail
        # with stop_code=3 partway through the fit. Rejecting here turns that
        # into an immediate, explanatory error instead of a silent whole-image
        # failure.
        if self.loose_validity and len(self.bands) < 2:
            raise ValueError(
                "loose_validity=True requires at least 2 bands; got "
                f"{len(self.bands)} ({self.bands}). Per-band validity only has "
                "meaning when bands can disagree, and the joint solve needs two "
                "surviving bands, so a single-band run would fail every isophote "
                "with stop_code=3. Use loose_validity=False, or fit this band "
                "with single-band isoster (isoster.fit_image)."
            )

        # --- D11 backport: the ``ring_mean`` intercept mode
        # (fit_per_band_intens_jointly=False) is incompatible with
        # ref-mode harmonic combination: ref-mode bypasses the joint
        # solver entirely so the column-drop is meaningless.
        if (not self.fit_per_band_intens_jointly) and self.harmonic_combination == "ref":
            raise ValueError(
                "fit_per_band_intens_jointly=False is incompatible with "
                "harmonic_combination='ref': ref-mode bypasses the joint "
                "design matrix entirely, so the per-band-intercept-column "
                "drop has nothing to act on. Either set "
                "fit_per_band_intens_jointly=True or pick "
                "harmonic_combination='joint'."
            )

        # --- Stage-3 S1: integrator='median' requires the decoupled
        # intercept mode. The matrix-mode joint LS cannot host a median
        # (non-linear); see plan section 7.2 S1 for the rejected Path-B
        # alternative (post-hoc median replacement) and why Path A was
        # chosen instead.
        # One band is fitted by single-band isoster (no joint solve), where the
        # median is legal.
        if self.integrator == "median" and self.fit_per_band_intens_jointly and len(self.bands) > 1:
            raise ValueError(
                "integrator='median' requires fit_per_band_intens_jointly="
                "False. The matrix-mode joint LS solve carries per-band "
                "intercept columns whose values come from a linear "
                "least-squares solve, which cannot represent a median. "
                "Use fit_per_band_intens_jointly=False to switch to the "
                "decoupled intercept mode where intens_<b> is computed "
                "as a per-band median of the ring samples, or stay on "
                "integrator='mean' to keep the matrix-mode solve."
            )

        # --- D9 backport: per-band-count normalization only makes sense
        # under loose validity (all N_b are identical under shared validity).
        if self.loose_validity_band_normalization == "per_band_count" and not self.loose_validity:
            raise ValueError(
                "loose_validity_band_normalization='per_band_count' requires "
                "loose_validity=True. Under shared validity all bands have "
                "the same N_b and the per-band-count renormalization is a "
                "no-op."
            )

        # --- Section 6: multiband_higher_harmonics validation ---
        # harmonic_orders must be a non-empty list of ints >= 3 with no
        # duplicates; unique-sort in place so downstream code can rely on
        # ascending order.
        if not isinstance(self.harmonic_orders, list) or len(self.harmonic_orders) == 0:
            raise ValueError(f"harmonic_orders must be a non-empty list of ints >= 3, got {self.harmonic_orders!r}.")
        for n in self.harmonic_orders:
            if not isinstance(n, int) or isinstance(n, bool) or n < 3:
                raise ValueError(
                    f"harmonic_orders entries must be ints >= 3 (orders 1 "
                    f"and 2 are reserved for geometric harmonics); got "
                    f"{self.harmonic_orders!r}."
                )
        if len(set(self.harmonic_orders)) != len(self.harmonic_orders):
            seen: set = set()
            duplicates = [n for n in self.harmonic_orders if n in seen or seen.add(n)]
            raise ValueError(f"harmonic_orders contains duplicates {duplicates}; each order must appear at most once.")
        # Unique-sort in place, without validating the assignment again.
        _set_field_quietly(self, "harmonic_orders", sorted(self.harmonic_orders))

        # Hard-error: shared/simultaneous_* modes are incompatible with
        # ref-mode harmonic combination, which bypasses the joint solver.
        if self.multiband_higher_harmonics != "independent" and self.harmonic_combination == "ref":
            raise ValueError(
                f"multiband_higher_harmonics={self.multiband_higher_harmonics!r} "
                f"is incompatible with harmonic_combination='ref': ref-mode "
                f"bypasses the joint design matrix entirely, so the "
                f"shared/simultaneous higher-order modes have nothing to "
                f"act on. Either set multiband_higher_harmonics='independent' "
                f"or pick harmonic_combination='joint'."
            )

        # Soft warning when a simultaneous_* mode is selected: single-band
        # benchmarks have flagged in-loop joint harmonic fitting as
        # unreliable; users should validate on PGC006669 + asteris before
        # trusting the output.
        if self.multiband_higher_harmonics in (
            "simultaneous_in_loop",
            "simultaneous_original",
        ):
            warnings.warn(
                f"multiband_higher_harmonics={self.multiband_higher_harmonics!r} "
                f"is experimental: the single-band equivalent "
                f"(IsosterConfig.simultaneous_harmonics=True) has shown "
                f"benchmark regressions. Multi-band may behave better thanks "
                f"to the joint constraint, but validate on the asteris and "
                f"PGC006669 demos before trusting the output. Consider "
                f"multiband_higher_harmonics='shared' as the lower-risk "
                f"alternative.",
                UserWarning,
                stacklevel=2,
            )

        # --- soft warnings parallel to single-band V2/V3 ---
        if self.maxsma is not None and self.maxsma < self.sma0:
            warnings.warn(
                f"maxsma ({self.maxsma}) < sma0 ({self.sma0}): only one isophote + inward sweep will be produced.",
                UserWarning,
                stacklevel=2,
            )
        if self.minsma >= self.sma0:
            warnings.warn(
                f"minsma ({self.minsma}) >= sma0 ({self.sma0}): inward loop will not run.",
                UserWarning,
                stacklevel=2,
            )
        if self.geometry_update_mode == "simultaneous" and self.geometry_damping > 0.7:
            warnings.warn(
                "geometry_damping > 0.7 with geometry_update_mode='simultaneous' may cause oscillations; consider 0.5.",
                UserWarning,
                stacklevel=2,
            )
        if self.geometry_convergence and self.maxit < self.minit + self.geometry_stable_iters:
            warnings.warn(
                f"maxit ({self.maxit}) < minit + geometry_stable_iters "
                f"({self.minit + self.geometry_stable_iters}): "
                f"geometry convergence can never trigger.",
                UserWarning,
                stacklevel=2,
            )

        # --- Stage-3 Stage-F: central-region regularization sanity ---
        # Always-on hard error: central_reg_weights must use known keys
        # even when the feature is off (catches typos before the user
        # toggles use_central_regularization=True). Single-band
        # behavior matches.
        valid_central_axes = {"eps", "pa", "center"}
        unknown_central = set(self.central_reg_weights.keys()) - valid_central_axes
        if unknown_central:
            raise ValueError(
                f"central_reg_weights contains unknown keys: "
                f"{sorted(unknown_central)}. Valid keys: "
                f"{sorted(valid_central_axes)}."
            )

        # --- Outer regularization sanity ---
        _check_outer_reg_tolerance(self.outer_reg_tolerance)
        if self.use_outer_center_regularization:
            if self.outer_reg_sma_onset is not None and self.outer_reg_sma_onset < self.sma0:
                warnings.warn(
                    f"outer_reg_sma_onset ({self.outer_reg_sma_onset}) < sma0 "
                    f"({self.sma0}): the outer regularization is already at "
                    f"more than half strength on the first outward ring, so "
                    f"the onset has little effect.",
                    UserWarning,
                    stacklevel=2,
                )
            # Damped steps rarely bring the harmonic amplitude under the
            # convergence threshold, so a ring would run to maxit while its
            # geometry has already settled. Geometry-stability convergence
            # ends such rings as soon as the geometry stops moving.
            if not self.geometry_convergence:
                warnings.warn(
                    "use_outer_center_regularization=True auto-enables "
                    "geometry_convergence=True: damped steps end a ring "
                    "through geometry stability, and without it many outer "
                    "rings would run to maxit with no change to the recorded "
                    "geometry. To keep "
                    "geometry_convergence=False, disable "
                    "use_outer_center_regularization instead.",
                    UserWarning,
                    stacklevel=2,
                )
                _set_field_quietly(self, "geometry_convergence", True)

        # --- Stage-3 Stage-C: lsb_auto_lock validators ---
        # The lock is meaningful only when starting from free geometry —
        # mirror single-band's hard-error on fix_*. Section 7.5 item 2.
        if self.lsb_auto_lock:
            conflicting = [name for name in ("fix_center", "fix_pa", "fix_eps") if getattr(self, name)]
            if conflicting:
                raise ValueError(
                    f"lsb_auto_lock=True conflicts with "
                    f"{', '.join(conflicting)}=True: the auto-lock requires "
                    f"free geometry at the start of outward growth. Either "
                    f"disable lsb_auto_lock or unfreeze the listed "
                    f"geometry parameter(s)."
                )
            # Section 7.5 item 3: the locked-region clone would set
            # integrator='median' AND keep fit_per_band_intens_jointly,
            # which the median check above rejects. Catch the illegal
            # combination at config construction so the lock-fire path
            # cannot trip the validator at clone time. One band is fitted
            # by single-band isoster (no joint solve), where a median lock
            # is legal.
            if self.lsb_auto_lock_integrator == "median" and self.fit_per_band_intens_jointly and len(self.bands) > 1:
                raise ValueError(
                    "lsb_auto_lock=True with lsb_auto_lock_integrator='median' "
                    "(its default) needs fit_per_band_intens_jointly=False. "
                    "Beyond the lock radius the rings are reduced with the "
                    "median, and the joint fit of all bands "
                    "(fit_per_band_intens_jointly=True, the default) solves "
                    "for each band's intensity by least squares, which cannot "
                    "give a median. Set fit_per_band_intens_jointly=False "
                    "(each band's intensity from its own ring, so the median "
                    "is possible), or lsb_auto_lock_integrator='mean' (keeps "
                    "the joint fit)."
                )
            # Soft warning + auto-enable debug: the lock trigger reads
            # top-level grad / grad_error scalars that the fitter only
            # writes when debug=True (mirrors single-band).
            if not self.debug:
                warnings.warn(
                    "lsb_auto_lock=True requires the joint gradient "
                    "diagnostics on each isophote; debug will be enabled "
                    "internally for this fit.",
                    UserWarning,
                    stacklevel=2,
                )
                _set_field_quietly(self, "debug", True)

        return self

    def resolved_band_weights(self) -> Dict[str, float]:
        """
        Return ``band_weights`` as a normalized ``{band: weight}`` dict.

        When ``band_weights`` is ``None`` returns uniform 1.0 for every
        band. Useful for downstream code that wants a single canonical
        form regardless of how the user constructed the config.
        """
        if self.band_weights is None:
            return {b: 1.0 for b in self.bands}
        if isinstance(self.band_weights, dict):
            return {b: float(self.band_weights[b]) for b in self.bands}
        return {b: float(w) for b, w in zip(self.bands, self.band_weights)}

    def resolved_sigma_bg(self) -> Optional[Dict[str, float]]:
        """Return ``sigma_bg`` as a ``{band: sigma}`` dict, or ``None`` when unset.

        A scalar gives every band the same value (the ``sigma_bg`` object itself, so a
        floor built from it is the one 1.6.0 built). The values are in the units of the
        images the fitter reads.
        """
        if self.sigma_bg is None:
            return None
        if isinstance(self.sigma_bg, (dict, list)):
            return _per_band_values("sigma_bg", self.sigma_bg, self.bands)
        return {b: self.sigma_bg for b in self.bands}

    def resolved_band_noise(self) -> Optional[Dict[str, float]]:
        """Return ``band_noise`` as a ``{band: noise}`` dict, or ``None`` when unset."""
        return _per_band_values("band_noise", self.band_noise, self.bands)
