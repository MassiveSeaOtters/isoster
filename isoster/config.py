import warnings
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Options removed in 1.3.0: the pull toward an inner reference geometry, and the
# per-parameter weights (redundant with the per-parameter tolerances).
_REMOVED_OPTIONS = ("outer_reg_mode", "outer_reg_ref_sma_factor", "outer_reg_weights")


def _reject_removed_options(data):
    """Raise a clear error when a config is built with an option that no longer exists."""
    if isinstance(data, dict):
        for name in _REMOVED_OPTIONS:
            if name in data:
                raise ValueError(
                    f"`{name}` was removed in 1.3.0: the outer regularization now only damps "
                    f"geometry steps against the ring's own noise (see outer_reg_strength and "
                    f"outer_reg_tolerance; a tolerance of infinity leaves that parameter undamped). "
                    f"Delete `{name}` from the configuration."
                )
    return data


def _set_field_quietly(model, name, value):
    """Set a field from inside a model validator without validating the assignment again.

    The configs validate every assignment (``validate_assignment=True``), which
    re-runs the model validators; a validator that switches a field on through a
    normal assignment would call itself again. Recording the field as set keeps
    ``model_fields_set`` the same as a construction-time assignment left it.
    """
    model.__dict__[name] = value
    model.__pydantic_fields_set__.add(name)


def revalidate_config(config):
    """Validate a config object once more, at the start of a fit, and return the checked copy.

    ``model_copy(update=...)`` and edits of ``__dict__`` skip pydantic's validation, so a
    copied config can carry a value the constructor rejects (``maxsma=inf``, which never
    ends the outward growth; ``minsma > maxsma``; repeated harmonic orders; a
    ``reference_band`` outside ``bands``) or a misspelt key, which the fit would ignore.
    Every stored entry, misspelt keys included (``model_dump`` would drop them), is
    validated again. For a config the constructor accepted the copy is equal to it. The
    soft warnings were given when the config was built and are not repeated here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return type(config).model_validate(dict(config.__dict__))


def _check_unique_harmonic_orders(orders):
    """Raise when an order appears twice: the design matrix would have two equal columns.

    With a repeated order the ISOFIT solve is singular, and before 1.6.0 that
    failure came back as zero coefficients, so every ring reported intens 0.0
    and stop code 0.
    """
    if len(set(orders)) != len(orders):
        seen: set = set()
        duplicates = [n for n in orders if n in seen or seen.add(n)]
        raise ValueError(f"harmonic_orders contains duplicates {duplicates}; each order must appear at most once.")


def _check_outer_reg_tolerance(tolerance):
    """Validate the keys and values of ``outer_reg_tolerance``."""
    axes = {"center", "eps", "pa"}
    if set(tolerance.keys()) != axes:
        raise ValueError(f"outer_reg_tolerance must have exactly the keys {sorted(axes)}, got {sorted(tolerance)}")
    for axis, value in tolerance.items():
        if not float(value) > 0.0:
            raise ValueError(f"outer_reg_tolerance[{axis!r}] must be positive, got {value}")


class IsosterConfig(BaseModel):
    """
    Configuration for isoster fitting.

    This Pydantic model defines all tunable parameters for the isophote fitting algorithm,
    including geometry initialization, fitting control, quality control, and output options.

    **Stop Codes:**
    Fitting results include a 'stop_code' field indicating termination condition:
    - 0: Success (converged)
    - 1: Too many flagged pixels (>fflag threshold)
    - 2: Maximum iteration count reached without convergence
    - 3: Too few points (<6)
    - -1: Gradient error (invalid or unreliable)

    See docs/01-user-guide.md (Stop Codes (Canonical Reference)) for detailed documentation.

    **Validation.** An unknown (for example misspelt) field name raises an error
    instead of being ignored, and a value assigned after construction is
    validated like one given at construction, model checks included: switching
    ``use_outer_center_regularization`` on by assignment also switches
    ``geometry_convergence`` on.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # Geometry initialization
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

    # SMA control
    sma0: float = Field(10.0, gt=0.0, description="Starting semi-major axis length.")
    minsma: float = Field(0.0, ge=0.0, allow_inf_nan=False, description="Minimum SMA to fit.")
    maxsma: Optional[float] = Field(
        None, gt=0.0, allow_inf_nan=False, description="Maximum SMA to fit. If None, uses image size/2."
    )
    astep: float = Field(0.1, gt=0.0, description="Step size for SMA growth.")
    linear_growth: bool = Field(False, description="If True, sma = sma + astep. Else sma = sma * (1 + astep).")

    # Fitting control
    maxit: int = Field(50, gt=0, description="Maximum iterations per isophote.")
    minit: int = Field(
        6,
        gt=0,
        description="Iterations before the convergence test is first applied. The test is "
        "'i >= minit' with i counted from zero, so minit + 1 iterations run before a ring "
        "can converge (7 with the default); photutils runs minit.",
    )
    conver: float = Field(0.05, gt=0.0, description="Convergence threshold (max harmonic amplitude / rms).")
    convergence_scaling: str = Field(
        default="sector_area",
        pattern="^(none|sector_area|sqrt_sma)$",
        description="Scale convergence threshold with SMA. "
        "'sector_area': multiply by approximate sector area (matches photutils behavior, default). "
        "'sqrt_sma': multiply by sqrt(sma). "
        "'none': constant threshold (legacy behavior).",
    )
    sigma_bg: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Explicit background noise level (sigma) per pixel. "
        "Without a variance map a ring's noise is its own scatter, and sigma_bg is a lower "
        "bound on it: in the convergence test (max(rms, sigma_bg); sigma_bg / sqrt(N) before "
        "1.6.0, which rarely acted) and in every error built from it, intens_err included. "
        "With a variance map it floors the convergence test only.",
    )
    use_corrected_errors: bool = Field(
        default=True,
        description="If True, include the gradient uncertainty term in geometric error propagation. "
        "This provides more realistic (larger) error bars in LSB regions.",
    )
    use_lazy_gradient: bool = Field(
        default=True,
        description="If True, use 'Lazy Gradient Evaluation' (Modified Newton Method). "
        "The radial gradient is computed only on the first iteration and reused "
        "for subsequent iterations unless convergence stalls. This significantly "
        "reduces image sampling overhead.",
    )

    # Geometry update control
    geometry_damping: float = Field(
        default=0.7,
        gt=0.0,
        le=1.0,
        description="Damping factor for geometry updates (0 < d <= 1). "
        "Each geometry correction is multiplied by this factor. "
        "Default 0.7 stabilizes oscillations at outer isophotes. "
        "Use 1.0 for no damping (legacy behavior).",
    )
    clip_max_shift: Optional[float] = Field(
        default=5.0,
        gt=0.0,
        description="Maximum allowed center shift (in pixels) per iteration. Set to None to disable this safeguard.",
    )
    clip_max_pa: Optional[float] = Field(
        default=0.5,
        gt=0.0,
        description="Maximum allowed PA change (in radians) per iteration. Set to None to disable this safeguard.",
    )
    clip_max_eps: Optional[float] = Field(
        default=0.1,
        gt=0.0,
        description="Maximum allowed ellipticity change per iteration. Set to None to disable this safeguard.",
    )
    geometry_convergence: bool = Field(
        default=False,
        description="Enable secondary convergence based on geometry stability. "
        "Declares convergence when geometry changes fall below tolerance "
        "for consecutive iterations, even if harmonic criterion is not met.",
    )
    geometry_tolerance: float = Field(
        default=0.01,
        gt=0.0,
        description="Threshold for geometry convergence. Convergence declared when "
        "max(|delta_eps|, |delta_pa/pi|, |delta_x0/sma|, |delta_y0/sma|) "
        "< geometry_tolerance for geometry_stable_iters consecutive iterations.",
    )
    geometry_stable_iters: int = Field(
        default=3,
        ge=2,
        description="Number of consecutive iterations with small geometry changes "
        "required to trigger geometry-based convergence.",
    )

    # Quality control
    sclip: float = Field(3.0, gt=0.0, description="Sigma clipping threshold.")
    nclip: int = Field(1, ge=0, description="Number of sigma clipping iterations.")
    sclip_low: Optional[float] = Field(None, description="Lower sigma clipping threshold.")
    sclip_high: Optional[float] = Field(None, description="Upper sigma clipping threshold.")
    fflag: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of sigma-clipped data points. Masked points are removed during sampling and do not count.",
    )
    maxgerr: float = Field(0.5, gt=0.0, description="Maximum relative error in local radial gradient.")

    # Constraints
    fix_center: bool = Field(False, description="Fix center coordinates during fitting.")
    fix_pa: bool = Field(False, description="Fix position angle during fitting.")
    fix_eps: bool = Field(False, description="Fix ellipticity during fitting.")

    # Outputs & Features
    compute_errors: bool = Field(True, description="Calculate parameter errors.")
    compute_deviations: bool = Field(True, description="Calculate higher-order harmonic deviations (a3, b3, etc.).")
    full_photometry: bool = Field(False, description="Calculate flux integration metrics (tflux_e, etc.).")
    compute_cog: bool = Field(False, description="Calculate curve-of-growth photometry.")
    debug: bool = Field(False, description="Include debug info in results and enable verbose calculation.")

    # Integration Mode
    integrator: str = Field(
        default="mean", pattern="^(mean|median|adaptive)$", description="Integration method for flux calculation."
    )
    lsb_sma_threshold: Optional[float] = Field(
        None, gt=0.0, description="SMA threshold for switching to median integrator in adaptive mode."
    )

    # Eccentric Anomaly Sampling
    use_eccentric_anomaly: bool = Field(
        False,
        description="Step the eccentric anomaly psi uniformly instead of the position angle "
        "(recommended for eps > 0.3). This distributes samples more evenly around an "
        "elongated ellipse -- the arc length per unit psi varies by a factor of a/b, "
        "against a larger and less tractable variation per unit phi -- though it is not "
        "exactly uniform in arc length. Harmonics are then fitted in the psi basis and "
        "the geometry update consumes those coefficients directly. eps = 1 - b/a.",
    )

    # Image sampling kernel
    sampling_interpolation: str = Field(
        "cubic",
        pattern="^(bilinear|cubic)$",
        description="Interpolation used to read the image along each ellipse. 'cubic' "
        "(default since 1.1.0) uses a prefiltered cubic B-spline (scipy order 3), computed "
        "once per image, which returns the pixel values exactly at pixel centres and tracks "
        "a steep profile between them. 'bilinear' (the default before 1.1.0) averages the "
        "four surrounding pixels, which overestimates a steep convex profile between pixel "
        "centres: on PSF-convolved mocks it doubled the truth error of single-Sersic "
        "ellipticals and raised that of barred disks by a third. Cubic costs about twice "
        "the per-ring read time (1 to 3 % of a whole fit at the round-2 campaign medians "
        "with harmonics on, up to about 50 % on a bare fit of a small image where the ring "
        "reads dominate) plus a one-time prefilter of the whole image, about 20 ms per "
        "megapixel, so pass a cutout rather than a full mosaic. Its read is about 20 % "
        "noisier than a bilinear one in the outskirts; see the sampling_cubic_* switches.",
    )

    sampling_cubic_min_sma: float = Field(
        0.0,
        ge=0.0,
        description="With sampling_interpolation='cubic', rings with sma below this value "
        "(pixels) are still read bilinearly. A cubic interpolant rings around a core that is "
        "sharper than the pixel grid (an unresolved nucleus), and that ringing can drive the "
        "innermost ellipticity fits astray; bilinear sampling never overshoots. 0 uses cubic "
        "everywhere.",
    )

    sampling_cubic_max_sma: float = Field(
        0.0,
        ge=0.0,
        description="With sampling_interpolation='cubic', rings with sma above this value "
        "(pixels) are read bilinearly instead. A bilinear read averages the four surrounding "
        "pixels and so carries about 20 % less noise than a cubic read; in the outskirts, "
        "where the profile is flat on the pixel scale, that averaging costs no bias. 0 keeps "
        "cubic out to the last ring.",
    )

    sampling_cubic_min_snr: float = Field(
        0.0,
        ge=0.0,
        description="With sampling_interpolation='cubic', switch the remaining outward rings "
        "to bilinear reads once the ring signal-to-noise ratio intens / intens_err has fallen "
        "below this value on two consecutive outward rings (a ring with intens <= 0 counts "
        "as below). Needs no size prior: the ring's own statistics decide where noise "
        "outweighs the bilinear read bias. 0 disables the switch.",
    )

    sampling_cubic_max_relative_rms: float = Field(
        0.0,
        ge=0.0,
        description="Alternative trigger for the same outward switch: the relative scatter of "
        "the samples along the ring, rms / intens, above this value on two consecutive "
        "outward rings. 0 disables it.",
    )

    # Higher-Order Harmonics Fitting
    simultaneous_harmonics: bool = Field(
        False,
        description="Enable true ISOFIT simultaneous harmonic fitting (Ciambur 2015). "
        "When True, higher-order harmonics (specified by harmonic_orders) are fitted "
        "jointly with the geometry harmonics (orders 1-2) inside the iteration loop, "
        "accounting for cross-correlations and yielding cleaner RMS estimates. "
        "Falls back to 5-param fit when insufficient sample points. "
        "When False, harmonics are fitted post-hoc after geometry convergence.",
    )

    harmonic_orders: List[int] = Field(
        default_factory=lambda: [3, 4],
        description="List of harmonic orders to fit for isophote deviations. "
        "Default [3, 4] fits 3rd and 4th order. Can extend to [3, 4, 5, 6] etc. "
        "Each order must be >= 3 and appear only once.",
    )

    isofit_mode: str = Field(
        default="in_loop",
        pattern="^(in_loop|original)$",
        description="ISOFIT algorithm variant (only meaningful when simultaneous_harmonics=True). "
        "'in_loop': fit all harmonic orders simultaneously inside the iteration loop "
        "(current isoster behavior, more aggressive than Ciambur 2015). "
        "'original': match Ciambur 2015 — use 5-param fit inside the loop for geometry, "
        "then fit all higher-order harmonics simultaneously post-hoc after convergence.",
    )

    # Geometry update strategy
    geometry_update_mode: str = Field(
        default="largest",
        pattern="^(largest|simultaneous)$",
        description="Geometry update strategy per iteration. "
        "'largest': update only the geometry parameter with the largest harmonic amplitude "
        "(coordinate descent, traditional isofit/photutils behavior). "
        "'simultaneous': update all four geometry parameters (x0, y0, PA, eps) each "
        "iteration using their respective harmonic corrections. Typically converges in "
        "fewer iterations but may need lower damping (e.g., 0.5).",
    )

    # Central Region Geometry Regularization
    use_central_regularization: bool = Field(
        False,
        description="Stabilize the innermost rings. Among the iterations of a ring, the fit "
        "prefers one whose geometry is close to the previous ring's: a penalty for the "
        "change is added to the harmonic amplitude that ranks the iterations. The penalty "
        "fades with radius as exp(-(sma / central_reg_sma_threshold)^2).",
    )

    central_reg_sma_threshold: float = Field(
        5.0,
        gt=0.0,
        description="SMA threshold for central regularization (pixels). "
        "Regularization strength decays exponentially with distance from center.",
    )

    central_reg_strength: float = Field(
        1.0,
        ge=0.0,
        description="Strength of the central regularization at sma=0, in units of the "
        "ring's harmonic-amplitude noise per unit squared geometry change (pixels for the "
        "center, dimensionless for eps, radians for pa). Measuring the penalty in noise "
        "units makes it independent of the image's flux units. 0 = off, 1 = moderate, "
        "10 = strong.",
    )

    central_reg_weights: dict = Field(
        default_factory=lambda: {"eps": 1.0, "pa": 1.0, "center": 1.0},
        description="Relative weights for regularization penalties on ellipticity, PA, and center. "
        "Dict with keys: 'eps', 'pa', 'center'.",
    )

    # Outer Region Regularization
    use_outer_center_regularization: bool = Field(
        False,
        description="Enable the outer regularization: on outward rings, each geometry step "
        "(center, eps, pa) is shrunk according to how well the ring's data constrain that "
        "parameter. Where the data fix a parameter much better than outer_reg_tolerance "
        "the ring moves freely; where they do not, it stays near the previous ring. The "
        "rule compares the ring's own noise with a tolerance, so the fit does not change "
        "when the image is multiplied by a constant. Geometry is never frozen (unlike "
        "lsb_auto_lock). Meant for noise; contamination by bright neighbours needs "
        "masking, fix_center or lsb_auto_lock. Disabled by default.",
    )
    outer_reg_strength: float = Field(
        3.0,
        ge=0.0,
        description="Strength of the outer regularization. With s = (1-sigma uncertainty "
        "of a parameter on this ring) / (its tolerance), the step is multiplied by "
        "1 / (1 + strength * s^2). Default 3.0 reduces the outer wander of the "
        "geometry without a measurable cost in the residual; 10 is a stronger setting.",
    )
    outer_reg_tolerance: dict = Field(
        default_factory=lambda: {"center": 0.05, "eps": 0.05, "pa": 0.1},
        description="Geometry change the data must be able to detect before a ring moves "
        "freely: 'center' as a fraction of sma, 'eps' dimensionless, 'pa' in radians. A "
        "ring whose 1-sigma uncertainty on a parameter equals the tolerance has that "
        "step halved at strength 1. All three keys are required and must "
        "be positive; float('inf') leaves that parameter undamped.",
    )
    outer_reg_sma_onset: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Optional radius (pixels) at which the outer regularization switches "
        "on. None (default): the full strength applies at every outward ring, and the "
        "noise scaling alone keeps bright rings free. When set, the strength is "
        "multiplied by the logistic ramp 1 / (1 + exp(-(sma - onset) / width)).",
    )
    outer_reg_sma_width: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Width (pixels) of the logistic ramp; only used when "
        "outer_reg_sma_onset is set. None (default) means 0.4 * outer_reg_sma_onset.",
    )

    # Permissive Geometry Mode (photutils-style)
    permissive_geometry: bool = Field(
        False,
        description="Enable permissive geometry updates (photutils-style). "
        "When True, geometry is always updated even from failed fits to prevent "
        "cascading failures, and None gradient errors are treated as acceptable. "
        "This matches photutils's 'best effort' approach vs isoster's stricter "
        "'convergence-required' default behavior.",
    )

    # First Isophote Robustness
    max_retry_first_isophote: int = Field(
        default=3,
        ge=0,
        le=20,
        description="Maximum number of retry attempts for the first isophote when it fails "
        "(stop_code not in {0, 1, 2}). Each attempt perturbs sma0 and/or initial "
        "geometry (eps, pa). Default 3 uses a fixed schedule "
        "(0.8*sma0, 1.3*sma0, 0.6*sma0+near-circular) that adds near-zero overhead "
        "when the first isophote already succeeds. When these retries and the probes of "
        "first_isophote_fail_count have all failed, a last resort (1.6.0) refits the "
        "first ring from the image's second moments at sma0 and 2*sma0, which recovers "
        "very flat galaxies. 0 disables the retries and that rescue alike.",
    )
    first_isophote_fail_count: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of consecutive initial isophotes that must all fail before "
        "declaring FIRST_FEW_ISOPHOTE_FAILURE. Default 3 means the first isophote "
        "at sma0 plus the next 2 growth steps must all have unacceptable stop codes.",
    )

    # Automatic LSB Geometry Lock
    lsb_auto_lock: bool = Field(
        False,
        description="Enable automatic LSB geometry lock. When True, outward growth starts "
        "with free geometry and automatically locks center/eps/pa to the last clean "
        "isophote (and switches to the configured integrator) once the gradient quality "
        "indicates the LSB regime. Inward growth and the central pixel are unaffected.",
    )
    lsb_auto_lock_maxgerr: float = Field(
        0.3,
        gt=0.0,
        description="Trigger threshold on the relative gradient error |grad_err / grad|. "
        "The lock commits when this threshold is exceeded on lsb_auto_lock_debounce "
        "outward isophotes in a row. Intentionally stricter than the free-fit maxgerr "
        "(default 0.5) so the lock fires before a stop_code=-1 would have.",
    )
    lsb_auto_lock_debounce: int = Field(
        2,
        ge=1,
        le=10,
        description="Number of consecutive triggered outward isophotes required before "
        "the LSB lock commits. Debounces single-isophote noise spikes. The lock anchor "
        "is the isophote immediately before the streak.",
    )
    lsb_auto_lock_integrator: str = Field(
        "median",
        pattern="^(mean|median)$",
        description="Integrator used for locked-region isophotes. Default 'median' for "
        "robustness against contaminants that the fixed-geometry path would otherwise "
        "average in.",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_removed_options(cls, data):
        """Raise on options removed in 1.3.0 with an error that says what replaced them.

        Any other unknown field is rejected by ``extra="forbid"``.
        """
        return _reject_removed_options(data)

    @model_validator(mode="after")
    def check_config_consistency(self):
        """Validate config consistency and emit warnings for likely misconfigurations."""
        # --- Hard errors ---
        if self.maxsma is not None and self.maxsma < self.minsma:
            raise ValueError(f"maxsma ({self.maxsma}) must be greater than minsma ({self.minsma})")
        if self.minit > self.maxit:
            raise ValueError(f"minit ({self.minit}) must be <= maxit ({self.maxit})")
        if self.integrator == "adaptive" and self.lsb_sma_threshold is None:
            raise ValueError("lsb_sma_threshold must be provided when integrator='adaptive'")
        if any(order < 3 for order in self.harmonic_orders):
            raise ValueError(
                f"harmonic_orders must all be >= 3 (orders 1 and 2 are used internally "
                f"for geometry fitting), got {self.harmonic_orders}"
            )
        _check_unique_harmonic_orders(self.harmonic_orders)
        # V7: central_reg_weights must use valid keys
        valid_reg_keys = {"eps", "pa", "center"}
        unknown_keys = set(self.central_reg_weights.keys()) - valid_reg_keys
        if unknown_keys:
            raise ValueError(f"central_reg_weights contains unknown keys: {unknown_keys}. Valid keys: {valid_reg_keys}")
        _check_outer_reg_tolerance(self.outer_reg_tolerance)

        # --- Soft warnings for likely misconfigurations ---

        # V1: isofit_mode is a no-op without simultaneous_harmonics
        if self.isofit_mode != "in_loop" and not self.simultaneous_harmonics:
            warnings.warn("isofit_mode has no effect when simultaneous_harmonics=False", UserWarning, stacklevel=2)

        # V2: maxsma < sma0 means only one isophote + inward sweep
        if self.maxsma is not None and self.maxsma < self.sma0:
            warnings.warn(
                f"maxsma ({self.maxsma}) < sma0 ({self.sma0}): only one isophote + inward sweep will be produced",
                UserWarning,
                stacklevel=2,
            )

        # V3: minsma >= sma0 means inward loop never runs
        if self.minsma >= self.sma0:
            warnings.warn(
                f"minsma ({self.minsma}) >= sma0 ({self.sma0}): inward loop will not run", UserWarning, stacklevel=2
            )

        # V4: simultaneous geometry update with high damping may oscillate
        if self.geometry_update_mode == "simultaneous" and self.geometry_damping > 0.7:
            warnings.warn(
                "geometry_damping > 0.7 with geometry_update_mode='simultaneous' may cause oscillations; consider 0.5",
                UserWarning,
                stacklevel=2,
            )

        # V10: geometry convergence can never trigger if maxit too small
        if self.geometry_convergence and self.maxit < self.minit + self.geometry_stable_iters:
            warnings.warn(
                f"maxit ({self.maxit}) < minit + geometry_stable_iters "
                f"({self.minit + self.geometry_stable_iters}): "
                f"geometry convergence can never trigger",
                UserWarning,
                stacklevel=2,
            )

        # V11: lsb_sma_threshold with non-adaptive integrator is ignored
        if self.integrator != "adaptive" and self.lsb_sma_threshold is not None:
            warnings.warn(
                f"lsb_sma_threshold is set but integrator='{self.integrator}' "
                f"(not 'adaptive'); threshold will be ignored",
                UserWarning,
                stacklevel=2,
            )

        # Automatic LSB geometry lock: the lock is meaningful only when
        # starting from free geometry. If the caller already fixed anything,
        # the transition would be a no-op — fail loudly instead.
        if self.lsb_auto_lock:
            conflicting = [name for name in ("fix_center", "fix_pa", "fix_eps") if getattr(self, name)]
            if conflicting:
                raise ValueError(
                    f"lsb_auto_lock=True conflicts with {', '.join(conflicting)}=True: "
                    f"the auto-lock requires free geometry at the start of outward growth."
                )
            if self.debug is False:
                warnings.warn(
                    "lsb_auto_lock=True requires gradient diagnostics; debug will be enabled internally for this fit.",
                    UserWarning,
                    stacklevel=2,
                )

        # Outer regularization sanity warnings.
        if self.use_outer_center_regularization:
            if self.outer_reg_sma_onset is not None and self.outer_reg_sma_onset < self.sma0:
                warnings.warn(
                    f"outer_reg_sma_onset ({self.outer_reg_sma_onset}) < sma0 ({self.sma0}): "
                    f"the outer regularization is already at more than half strength on the "
                    f"first outward ring, so the onset has little effect.",
                    UserWarning,
                    stacklevel=2,
                )
            if self.simultaneous_harmonics:
                warnings.warn(
                    "use_outer_center_regularization=True combined with "
                    "simultaneous_harmonics=True is not supported: the step damping "
                    "is not wired into the joint ISOFIT solver, so the outer "
                    "regularization is skipped for this fit.",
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
                    "geometry_convergence=True: damped steps end a ring through "
                    "geometry stability, and without it many outer rings would "
                    "run to maxit with no change to the recorded geometry. To keep "
                    "geometry_convergence=False, disable "
                    "use_outer_center_regularization instead.",
                    UserWarning,
                    stacklevel=2,
                )
                _set_field_quietly(self, "geometry_convergence", True)

        return self
