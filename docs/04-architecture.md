# ISOSTER Technical Specification

## Purpose

ISOSTER is a Python library for elliptical isophote fitting on 2D images, with a function-first API and vectorized sampling/fitting internals.

## Public Interfaces

- `isoster.fit_image(image, mask=None, config=None, template=None, template_isophotes=None, variance_map=None)` (`template_isophotes` is the deprecated alias of `template`; pass `variance_map` by keyword)
- `isoster.fit_isophote(...)`
- `isoster.isophote_results_to_fits(...)`
- `isoster.isophote_results_from_fits(...)`
- `isoster.isophote_results_to_astropy_tables(...)`
- `isoster.build_isoster_model(...)`
- CLI entry point: `isoster` (`isoster/cli.py`)

### Multi-Band Public Interface

Lives under a parallel module tree at `isoster/multiband/`. The single-
band interfaces above are **not** modified.

- `isoster.multiband.fit_image_multiband(images, masks=None, config=None,
  variance_maps=None, template_isophotes=None)` — joint free fit on
  aligned same-pixel-grid images (or forced photometry when a template is
  given). One shared geometry per SMA, per-band intensities and per-band
  harmonic deviations. A *complement* to forced photometry rather than a
  replacement -- the two estimate different quantities: forced photometry
  measures every band through the reference band's geometry, the joint fit
  derives one geometry to which every band contributes.
- `isoster.multiband.IsosterConfigMB` — multi-band-specific config
  (sibling of `IsosterConfig`, no inheritance, deliberately reduced field
  set). The driver validates that all inputs share one pixel grid
  (shape-only check; no WCS validation is performed).
- `isoster.multiband.load_bands_from_hdus(hdus)` — helper to extract
  `(images, masks, variance_maps, bands)` tuples from FITS HDUs.

`fit_image_multiband` with `len(bands) == 1` delegates to `fit_image` and
returns the legacy single-band schema unmodified.

Flux-unit independence (1.7.0, `isoster/multiband/band_noise_mb.py`): with
`IsosterConfigMB.band_noise_normalization=True` (default) the driver resolves the
stacks once (`prepare_inputs`), measures each band's noise scale `s_b`
(`estimate_band_noise`: the user's `band_noise`, the root median of the variance map,
or `second_difference_noise`, second differences of pixels two apart on a strided grid, blank
runs of five equal pixels left out with a warning above `BLANK_RUN_WARN_FRACTION`; `fallback` with a warning
naming the source used), divides the
image and variance stacks in place (`normalize_band_stacks`, on the driver's own copies)
and `sigma_bg` (`noise_unit_sigma_bg`), and passes the per-band views as the images and
maps of every read path. The fitter is unchanged and sees noise-unit data. After the fit
`restore_flux_units` multiplies the columns listed in `FLUX_UNIT_COLUMNS` (and the raw
harmonic columns when `harmonics_shared`) back by `s_b`; the pooled `rms`, `grad`,
`grad_error` stay in noise units. The result carries `band_noise_scales` and
`band_noise_sources` (written to the FITS META HDU and ASDF like any non-row key).
The loaders (`utils_mb._stored_config_fields`) read a saved config without the
`band_noise_normalization` key (written before 1.7.0) as `False`, the fit that ran; a
user's own config without it (CLI YAML, keyword arguments) takes the default `True`.
`fit_image_multiband` prepares the stacks for both modes and hands them, with the
sampling stack, to `_fit_image_free_mb` or `_fit_image_template_forced_mb` in a
`prepared` dict. `fitting_mb.fit_isophote_mb` called directly is not normalized.

Per-band `sigma_bg` (1.7.0): `IsosterConfigMB.sigma_bg` may be a scalar (the same raw
value in every band) or one value per band; `resolved_sigma_bg()` gives `{band: value}`.
The fitter floors each band's noise at its own value (`_sigma_bg_variance_floor`
returns a `(B,)` array; the compiled error kernel takes a `(B,)` `floors` array, NaN for
none) and the pooled convergence scatter at `sqrt(Σ w_b σ_b² / Σ w_b)` (reference
band's value under `ref`; `_convergence_sigma_bg`). A scalar `sigma_bg` takes the 1.6.0
code path unchanged.

A ring whose shape is fully fixed (`fix_center`, `fix_eps`, `fix_pa` all set, which is
also every ring the LSB lock freezes) reports per band what a single-band fit of that
band reports on the same ellipse (`fitting_mb._fixed_shape_band_averages`, 1.6.0): the
band's own clipping and the average of its clipped samples, one extra ring read per ring.
`geometry_parameterized_solve=False` warns when the bands' intensities at the first
accepted ring differ by more than `driver_mb.AMPLITUDE_SOLVE_FLUX_RATIO_WARNING` (30); since
1.7.0 those intensities are in noise units under `band_noise_normalization`.
See `docs/10-multiband.md`.

Status: **supported** for the default configuration (shared validity, joint
intercepts, geometry-parameterised solve, `independent` higher harmonics), in
both OLS and WLS. Promoted from experimental (beta) on 2026-08-15 after the
maturity pass (recorded in the authors' internal notes, `docs/agent/`, which is not in the repository):
consistent WLS gradient weighting, a geometry-parameterised solve, unit
invariance of the ring solve with variance maps (a whole fit moved when one
band's units changed until the entry normalization of 1.7.0; `docs/technical/1.4.5-multiband.md`), planted-truth WLS coverage, repaired loose validity, a
known-truth colour-gradient demonstration, and a B=1 parity harness over a
16-cell config matrix that pins agreement with single-band at machine
precision. Individual features still carry their own warnings — see
`docs/10-multiband.md`. The Schema-1 output layout may still gain columns
additively. The CLI (`isoster-mb`), FITS/ASDF I/O,
curve-of-growth attachment, LSB auto-lock, and outer-center
regularization are all implemented with multi-band semantics. The
single-band ISOFIT API (`simultaneous_harmonics`) is not carried over;
higher-order harmonics are handled via the `multiband_higher_harmonics`
enum instead. See `docs/10-multiband.md` for the user-facing reference.
The locked 24-decision design record is kept in internal planning notes
outside the public docs tree.

## Core Modules

- `isoster/driver.py`: image-level orchestration and mode routing.
- `isoster/fitting.py`: per-isophote fitting loop, gradient checks, geometry updates. Harmonics are stored only on rings with stop 0 or 2 whose relative gradient error is within `maxgerr`; other rings store zeros (`_zero_harmonics`, 1.1.2 and 1.2.0). Stored harmonics are measured on the samples and gradient of the best iteration, the one whose geometry and intensity the ring reports (`_compute_posthoc_harmonics`, 1.2.4; before, on the last iteration's samples except in ISOFIT `original` mode).
- `isoster/sampling.py`: vectorized ellipse sampling via `scipy.ndimage.map_coordinates`, the
  reference read and the path for eccentric-anomaly sampling, in-loop ISOFIT and the ring of
  forced photometry; the default free fit reads its rings inside the compiled
  `numba_kernels.ring_iteration`, and the gradient rings inside
  `numba_kernels.read_clipped_ring_samples` (see "Compiled ring iteration").
  Cubic B-spline by default since 1.1.0 (`IsosterConfig.sampling_interpolation="cubic"`;
  `"bilinear"` restores the pre-1.1.0 read): the driver prefilters the image once
  (`prepare_sampling_image`) and passes the spline coefficients plus
  `interpolation_order=3` through `fit_isophote` and `compute_gradient`, while variance
  maps are still read bilinearly and aperture photometry sums whole raw pixels. The prefilter is
  a one-time cost proportional to the image area (measured per megapixel on 1.7.0 in the
  technical chapter, §1.3.3 and §1.6.5, from `benchmarks/draft_timings/reference_timings.json`;
  since then `spline_coefficients` runs it as a compiled filter, see "Compiled spline filter");
  a future optimisation is to prefilter only the region the rings can reach. The forced-photometry
  path (`_fit_image_template_forced`) uses the same kernel, fallbacks and the template's
  switch radius (read from a results dict or, since 1.2.4, from a saved FITS/ASDF file).
  A sample whose interpolated intensity is not finite (NaN or, since 1.2.4, infinite) is dropped. Non-finite pixels are flagged in the mask (`mask_non_finite_pixels`)
  and replaced by their nearest finite neighbour before the prefilter
  (`fill_non_finite_pixels`), because a zeroed hole leaks into the neighbouring spline
  coefficients. The multi-band driver mirrors all of this with its own numba kernel
  (`prepare_sampling_stack`, `cubic_sample_stack`, `ring_sampling_stack` in
  `isoster/multiband/`), driven by `IsosterConfigMB.sampling_interpolation`.
  `fit_isophote` falls back to the raw image and
  bilinear reads for rings below `sampling_cubic_min_sma` or above `sampling_cubic_max_sma`
  (both off at 0). The driver's outward loop can also switch to bilinear reads once two
  consecutive rings look noise-dominated (`sampling_cubic_max_relative_rms` on
  `rms / intens`, or `sampling_cubic_min_snr` on `intens / intens_err`;
  `_ring_is_noise_dominated`), a one-way latch like the LSB auto-lock; the radius is
  reported as `result["sampling_switch_sma"]`. `build_isoster_model` also accepts
  `interp_kind="log_linear"` (linear interpolation of log intensity). Since 1.2.3 a ring with intensity <= 0 switches only the two intervals that touch it to linear interpolation; before, one such ring switched the whole model to linear, which happened on 222 of 400 SGA-2020 `ref_default` profiles (bm1r2 batch 01) and on 28 of 1,800 S4G and 41 of 837 Huang2013 round-2 `samp_cubic_ea` profiles.
- `isoster/config.py`: `IsosterConfig` schema and validators.
- `isoster/model.py`: 2D model reconstruction by radial interpolation. `build_isoster_model()` supports `harmonic_orders=None` (auto-detect from isophote keys) and `use_eccentric_anomaly=None` (auto-detect from isophote dicts, or explicit `True`/`False` override) for correct harmonic evaluation in EA-mode fits. Regular rows and, since 1.2.4, forced-photometry rows carry the `use_eccentric_anomaly` key; the `sma = 0` central row does not. The position angle is unwrapped (period π) for interpolation and the odd-order harmonics of the rings that unwrap rotates by an odd number of half-turns are negated to stay in the same frame (1.1.1; see `docs/03-algorithm.md`, "Current Caveats"). Harmonics of a ring whose summed amplitude Σₙ √(aₙ² + bₙ²) is ≥ 1 are ignored with a `UserWarning` (1.1.2). `harmonic_min_snr=2.0` withholds each order whose amplitude S/N is below it, applied before that guard; orders without stored errors are drawn uncut with a warning (1.2.0). Each pixel's elliptical radius solves r = R(r), its radius in the geometry interpolated at r: three fixed-point steps from the outer ring's geometry, then bisection on [0, sma_max] for the pixels they leave inconsistent by more than `radius_tolerance` (1.2.1; twisting geometry, issue 2). `radius_tolerance=1e-4` px sets the convergence, consistency and bisection thresholds, which were fixed at 0.1, 0.1 and 0.01 px before 1.2.2 (GitHub issue 1); the harmonic angle is evaluated at the solved radius. `isoster/cog.py`: `detect_crossing()` sets `flag_cross[i]` when ring i-1 is not entirely inside ring i, by expressing the inner boundary (720 points) in the outer ring's frame (1.2.2, GitHub issue 2); before, it tested only the centre shift and the area, and ignored the position angle. Its `fix_center` and `fix_geometry` arguments are kept but unused.
- `isoster/cog.py`: curve-of-growth computation and crossing flags.
- `isoster/utils.py`: serialization to/from FITS and Astropy tables.
- `isoster/plotting.py`: QA visualization (`plot_qa_summary`, `plot_qa_summary_extended`, `plot_comparison_qa_figure`). Multi-method comparison figures support three auto-detected layout modes (solo, 1v1, 3-way), cross-method PA anchoring, errorbars, stop-code markers, mask overlays, contour-gated isophote overlays, model iso-brightness contours, and optional asinh SB-profile scaling with an intensity-zero reference line. Isophote contours dispatch by tool and harmonic convention: isoster phi-mode uses image-azimuth contours, isoster EA/psi-mode and photutils use eccentric-anomaly contours, and AutoProf deliberately falls back to pure ellipses until its coefficient scale is ported. `build_method_profile()` standardizes isophote lists or array dicts into a common profile format. `METHOD_STYLES` provides default visual styles for isoster/photutils/autoprof.
- `isoster/cli.py`: command-line interface entry point.
- `isoster/numba_kernels.py`: Numba kernels, each with a NumPy fallback that runs when numba cannot be imported or `NUMBA_DISABLE_JIT=1` (numba is a required dependency since 1.4.1; the compiled ring iteration halved the default fit's time then, median ratio 0.51 on SGA-2020 galaxies, `docs/publication/reference/2026-12-02-speed-review.md`), and `ring_iteration`, the compiled routine that does one whole iteration of the ring fit (1.4.1; see "Compiled ring iteration"), and `ring_intensity_error`, one call per ring for `intens_err_with_geometry` (1.6.0). Since 1.8.0 also `read_clipped_ring_samples` (the gradient rings), `harmonic_pair_fit` (one harmonic order), `cubic_spline_coefficients` (the spline filter) and `fill_non_finite` (the nearest finite pixel of every hole).
- `isoster/ring_loop.py` (1.8.0): `ring_loop`, the compiled iteration loop of a default single-band ring, and the rules it shares with the Python loop of `fit_isophote`: `largest_free_harmonic`, `step_geometry`, `step_ellipticity` (all three also serve the multi-band loops). See "Compiled ring loop".
- `isoster/_numba_cache.py` (1.8.0): `stamp_all_sources`, which makes numba's cache on disk notice a change in any file with compiled code. See "Compiled code and numba's cache".
- `isoster/intensity_error.py`: `intens_err_with_geometry` (1.6.0): the interpolation kernel as pixel weights, the geometry derivatives, the NumPy reference `intensity_error_numpy` and the dispatcher `intensity_error_with_geometry`, which calls the compiled kernel when numba is available. See "Gradient error and ring statistics" below and `docs/03-algorithm.md`, "Intensity error with the geometry refit".
- `isoster/_shared.py`: estimator, first-isophote and serialization helpers that single-band and multi-band share.
- `isoster/output_paths.py`: output directory and file path construction helpers.
- `isoster/optimize.py`: compatibility facade re-exporting driver/fitting APIs.
- `isoster/multiband/`: parallel module tree for
  joint multi-band free fit. Sibling of the core modules, never edits
  them. Contains `sampling_mb.py`, `fitting_mb.py`, `driver_mb.py`,
  `ring_loop_mb.py` (1.8.0: the compiled loop of a default ring, see
  "Compiled multi-band loop"), `cog_mb.py`, `cli_mb.py`, `config_mb.py`, `utils_mb.py`, `plotting_mb.py`, `band_noise_mb.py`
  (1.7.0: per-band noise scales, entry normalization and the scale-back
  of flux-unit columns), and a multi-band
  numba kernel module (since 1.5.1 with a compiled ring read and a compiled
  iteration; see "Compiled multi-band iteration"). Imports shared low-level helpers from the core modules
  (`compute_ellipse_coords`, `_prepare_mask_float`, etc.) but provides
  its own joint-design-matrix solver, joint gradient combiner, and
  iteration loop. Stage-2 backports landed as new fields on
  `IsosterConfigMB` (no inheritance per design D23):
  `fit_per_band_intens_jointly` (D11, default `True`; renamed from the
  pre-cleanup `fix_per_band_background_to_zero` in Section 6) and the
  loose-validity family
  `loose_validity` / `loose_validity_min_per_band_count` /
  `loose_validity_min_per_band_frac` /
  `loose_validity_band_normalization` (D9 backport, locked
  2026-05-01).
  - `MultiIsophoteData` (sampler return type) carries two coexisting
    layouts: a rectangular `(B, N_intersect)` view (`intens` /
    `variances`) shared with the legacy shared-validity callers, and
    optional jagged per-band lists (`intens_per_band` /
    `phi_per_band` / `variances_per_band`) populated only under
    `loose_validity=True`. `n_valid_per_band` is always populated.
    The shared-validity path was left byte-identical to Stage 1 when
    loose validity was added (later releases changed it); the
    loose-validity path uses the numba-JIT
    `build_joint_design_matrix_jagged` builder (with a NumPy fallback),
    and since 1.5.3 the compiled loose routines of "Compiled multi-band
    iteration" below.
  - **Section 6 (locked 2026-05-02):** ``multiband_higher_harmonics``
    enum (``'independent'`` | ``'shared'`` | ``'simultaneous_in_loop'`` |
    ``'simultaneous_original'``, default ``'independent'``) and
    ``harmonic_orders: List[int] = [3, 4]`` land on
    ``IsosterConfigMB``. ``'shared'`` replaces the per-band post-hoc
    ``_attach_per_band_harmonics`` step with one joint solve over a
    ``(B·N, 2·L)`` design matrix where ``L = len(harmonic_orders)``.
    ``'simultaneous_*'`` extends the per-iteration joint design matrix
    from ``(B·N, B + 4)`` to ``(B·N, B + 4 + 2·L)`` with shared
    higher-order columns; ``simultaneous_in_loop`` solves this every
    iteration, ``simultaneous_original`` runs the wider solve only
    once post-hoc (Ciambur 2015 original variant). Two new numba
    kernels (``build_joint_design_matrix_higher`` /
    ``build_joint_design_matrix_jagged_higher``) carry the wider
    matrix through both shared- and loose-validity paths. Per-band
    Schema 1 columns ``a<n>_<b>`` / ``b<n>_<b>`` (and
    ``a<n>_err_<b>`` / ``b<n>_err_<b>``) are written in every mode, but
    **not in the same units**, and ``result['harmonics_shared']`` is the
    flag that says which convention applies. Under ``'independent'`` the
    stored values are already Bender-normalized (``compute_deviations``
    normalizes at fit time) and must not be normalized again. Under
    ``'shared'`` they are raw and **band-distinct**: the solve fits one
    dimensionless shape (each band's columns scaled by ``-sma*grad_b``)
    and converts back through each band's own scale, so the invariant is
    that they all normalize to one value. Under ``'simultaneous_*'`` they
    are raw and identical across bands, which means a shared raw residual
    rather than a shared shape — one of the two reasons those modes keep
    their experimental warning. D16 per-band Bender normalization is
    applied at plotting time only when ``harmonics_shared`` is true.
    Multi-band forced photometry returns ``harmonics_shared=False`` in every
    mode (1.2.4), because it always stores per-band, already-normalized
    harmonics. The multi-band QA figure draws its residual models without
    harmonics when ``harmonics_shared`` is true (the renderer cannot draw raw
    harmonics) and passes the harmonic errors to the renderer otherwise.
    Since 1.5.0 the multi-band harmonics follow the single-band rules: they
    are measured once, after the loop, on the samples of the best iteration;
    each band is normalized by ``compute_harmonic_gradient_mb`` (centred, on
    the reported ellipse, debug column ``grad_harmonic_<b>``); and they are
    zero unless the ring stopped with code 0 or 2 and the pooled gradient
    passes ``maxgerr`` (in ``independent`` mode the band's own gradient must
    pass it too). Forced photometry uses the same gradient function.
    Section 6 of the internal multi-band design record (not part of the
    public docs tree).
  - **Geometry-parameterised solve (default 2026-08-15):**
    ``geometry_parameterized_solve=True`` scales each band's four
    *shared* design columns by that band's radial gradient, so the shared
    free parameters are geometry steps rather than one harmonic
    amplitude. A common step ``delta`` produces amplitude
    ``delta*grad_b`` in band ``b``, so sharing an amplitude is
    misspecified whenever the bands' gradients differ. The effective
    per-band weight becomes ``w_b*grad_b**2/var_b`` (minimum-variance)
    instead of ``w_b/var_b``. Threaded through all four solvers via
    ``per_band_gradients=``. Since 1.6.0 the first iteration of each
    isophote uses gradients measured on its starting ellipse before the
    loop (before, it fell back to the amplitude form, which leaked a bright
    band's harmonics into a faint band's intercept on clipped rings).
    **Invariant:** the fitted block is rescaled by the pooled
    ``grad_joint`` so downstream consumers keep their units, but band
    ``b``'s fitted amplitude is ``delta*grad_b``, so every site that
    *reconstructs the model* must apply ``band_scale[b] =
    grad_b/grad_joint`` — per-band residuals, convergence RMS, the error
    covariance (which rebuilds the solved design), and harmonic subtraction. Omitting it leaves the geometry
    step exact while making every residual-derived quantity wrong.
  - **Joint gradient pooling weights:** the per-band gradients are
    pooled with the weight each band carried *in the harmonic solve*,
    ``W_b = w_b * sum_i(1/var_{b,i})`` under WLS (``w_b`` under OLS), via
    ``joint_gradient_pooling_weights``, using the **post-clipping**
    variance arrays. Pooling with the bare ``w_b`` recovers the wrong
    geometry step and the error is not one-signed. Reference mode uses a
    one-hot pooling weight so the reference band's own gradient is used.
    A band that loose validity dropped from the solve gets weight 0 (1.6.0,
    review C12), so it enters neither the pooled gradient nor its error.
    Full derivation and the exactness caveat: ``docs/10-multiband.md``,
    "Joint gradient weighting".
  - **Error model (1.6.0):** every joint mode reports the covariance
    ``(A^T W A)^-1 A^T W S W A (A^T W A)^-1`` of its own solve, where ``S`` is
    each sample's noise: the pixel variance with a variance map, otherwise the
    band's own scatter about its own harmonic fit (``_band_noise_variance``),
    floored at ``sigma_bg**2``. It does not change when all ``band_weights``
    are multiplied by one factor; with variance maps and equal weights it is
    ``(A^T W A)^-1`` times that weight, bit for bit. The noise is counted with
    ``N - p`` degrees of freedom for the geometry and harmonic errors and with
    ``N`` for the fitted intercepts (single-band's ``rms/sqrt(N)``).
    ``_joint_coefficient_covariance`` builds it, ``_reported_covariance``
    picks reference mode's scaled covariance instead, and
    ``_compute_parameter_errors_from_joint(coeffs, covariance, ...)`` only
    propagates a finished covariance; the pooled ``_compute_joint_residual_variance``
    was removed. ``_attach_simultaneous_higher_harmonics_from_coeffs`` and
    ``_attach_higher_harmonics_dispatch`` take that covariance
    (``covariance=``) in place of the raw solver output and its OLS flag.
    Details and calibration: ``docs/10-multiband.md``, "Error model (1.6.0)".

## Key Constants

- `ACCEPTABLE_STOP_CODES = {0, 1, 2}` (`driver.py`): stop codes considered acceptable for geometry propagation. Growth itself never stops on a stop code; both loops run to the radius limits. `_is_acceptable_stop_code()` decides whether a new ring's geometry seeds the next ring (`permissive_geometry=True` bypasses this), and whether the first isophote is accepted as the anchor or retried.

## Runtime Modes

`fit_image` selects exactly one mode in this priority order:

1. `template` provided -> template-based forced photometry (`_fit_image_template_forced`).
2. Otherwise -> regular iterative fitting (anchor isophote, optional inward growth, central pixel, outward growth; the central pixel is read after the inward growth at the centre of the innermost accepted ring, stop code 0, 1 or 2, since 1.6.0).

(`template_isophotes` is supported as a deprecated alias for `template`).

### Forced Photometry Contract

`fitting.extract_forced_photometry` samples the fixed ring with the same kernel
as regular mode, sigma-clips it, and reduces it to an intensity; it skips the
geometry solve. The intensity reduction is its own and differs from regular mode:

- The intensity is the average regular mode reports (`_ring_average`, 1.6.0):
  the inverse-variance weighted mean with error `1/sqrt(Σ 1/σ²_i)` with a
  variance map, the plain mean without one, the median under the median
  integrator. Before 1.6.0 regular mode reported the harmonic intercept for the
  mean, and forced mode the weighted mean even under the median integrator.
  The error without a variance map uses the scatter about the mean (`rms` is
  `np.std` of the samples), where regular mode uses the scatter about the
  harmonic model.
- `integrator='adaptive'` is treated as the mean, `sclip_low` / `sclip_high`
  are ignored (only `sclip` and `nclip` apply), and `fflag` is not tested, so
  stop code 1 does not occur. A ring with fewer than 6 samples gets stop code 3 and
  `valid=False` (1.6.0; before, only a ring with no valid sample).
- The 1.2.0 `maxgerr` rule is not applied: a harmonic is the measured value or
  `NaN` (below), never a withheld zero.
- `intens_err_with_geometry` (1.6.0) has no geometry term, since the geometry is
  given: it is the shared-pixel part only (`free=(False, False, False)`). Without
  a variance map its noise level comes from the residuals about a five-term
  harmonic fit of the samples, as in a free fit, not from the scatter about the
  mean that `intens_err` uses.

Two consequences of sharing the harmonic measurement are easy to get
wrong in opposite directions:

- **Harmonics are measured, not skipped.** When `compute_deviations` (or
  `simultaneous_harmonics`) is on, the function measures the harmonic gradient
  via `compute_harmonic_gradient` (1.4.0; `compute_gradient` before) and runs
  `compute_deviations` per order, so `a_n` / `b_n` carry the same Bender
  normalization as regular mode and are directly comparable with it. Since
  1.4.0 both paths measure that gradient on the ring's own ellipse, so the lazy
  gradient no longer makes them differ (it did, by 0.7 % on one test ring).
- **The gradient config is built from the effective arguments.** `integrator`
  and `use_eccentric_anomaly` come from the call, not from `config`, because
  the current ring was sampled and reduced by those arguments. Taking them from
  `config` (or from defaults when `config=None`) would let the comparison ring
  follow different settings, making the Bender numerator and denominator
  describe two different ring statistics. Only `astep` / `linear_growth`, which
  have no arguments, come from `config`.
- **Unmeasurable rings report `NaN`, decided by status and never by value.**

### Measurement status, and why value tests are not enough

Two helpers return plausible numbers on their failure paths, and both numbers
are indistinguishable from legitimate results by inspection:

| Helper | Failure output | Why a value test fails |
|---|---|---|
| `compute_gradient` | `-1.0`, or `previous_gradient * 0.8` | `-1.0` is a perfectly legal gradient |
| `compute_deviations` | `0.0, 0.0, 0.0, 0.0` | `0.0` is the correct amplitude for a perfect ellipse |

`compute_gradient` also returns `gradient_error = None` on *some* measured
paths, so error-is-None does not discriminate either.

Both therefore accept an opt-in `return_status=True` that appends an explicit
status. Default `False` keeps every existing caller unchanged.

- `GRADIENT_MEASURED` / `GRADIENT_NO_CURRENT_RING` /
  `GRADIENT_NO_COMPARISON_RING` / `GRADIENT_SLOPE_GUARD`
- `DEVIATIONS_MEASURED` / `DEVIATIONS_UNDERDETERMINED` / `DEVIATIONS_SINGULAR` /
  `DEVIATIONS_NO_FACTOR`

Forced photometry writes a harmonic only when `compute_harmonic_gradient` returns a
gradient (1.4.0; before, when the status of the fit's gradient was `GRADIENT_MEASURED`)
**and** that order's deviation status is `DEVIATIONS_MEASURED`; anything else yields `NaN`
for that order. The status is
per order, so one degenerate order does not invalidate the others.

`grad` / `grad_error` / `grad_r_error` / `grad_harmonic` are exposed under `debug=True`,
matching the regular path.

Regression coverage: `tests/unit/test_forced_photometry_harmonics.py`.

**`simultaneous_harmonics` in forced mode.** The simultaneous solve fits the
geometry harmonics and the higher orders as one system during the iteration.
Forced mode imposes the geometry, so those semantics have nothing to attach to.
`fit_image` emits a `UserWarning` and measures the higher orders independently
per order rather than silently substituting a different strategy.

**Legacy sentinel, not a measurement:** `driver.fit_central_pixel` (the
`sma = 0` row) writes `0.0` harmonics. There is no ring at zero radius, so the
value is undefined rather than unmeasured. It is retained for backward
compatibility and is explicitly excluded from any harmonic calibration; treat
it as a sentinel, never as a measured coefficient.

## Regular Fitting Contract

For each SMA in regular mode (since 1.8.0 a default ring runs the loop of these steps compiled;
see "Compiled ring loop" below):

1. Sample ellipse points (`sampling.extract_isophote_data`) with `n_samples = max(64, int(2*pi*sma))`.
2. Apply sigma clipping to sampled `(angle, intensity)` pairs.
3. Fit harmonics:
   - **Default path** (`simultaneous_harmonics=False`): Fit 5-param model (`I0`, `A1`, `B1`, `A2`, `B2`) via `fit_first_and_second_harmonics()`. Higher-order harmonics fitted post-hoc after convergence.
   - **ISOFIT path** (`simultaneous_harmonics=True`): Fit all harmonics simultaneously via `fit_all_harmonics()` using an extended design matrix `[1, sin(θ), cos(θ), sin(2θ), cos(2θ), sin(n₁θ), cos(n₁θ), ...]` (default `isofit_mode='in_loop'`; with `isofit_mode='original'` the loop uses the 5-param fit and the higher orders are solved jointly once, after the loop). Falls back to 5-param when `n_points < 1 + 2*(2 + len(orders))`. Geometry updates use `A1, B1, A2, B2 = coeffs[1:5]` identically in both paths.
   - **WLS mode** (`variance_map` provided to `fit_image`): All harmonic fits use Weighted Least Squares with `w_i = 1/σ²_i`. The covariance matrix `(A^T W A)^-1` is exact — no residual-variance scaling is needed. This cleanly separates photon noise from galaxy structure scatter and automatically down-weights high-variance pixels (cosmic rays, hot pixels). When `variance_map=None`, the OLS path is byte-identical to the non-WLS code.
   - **Invalid-variance policy**: a variance-map entry that is not finite or not strictly positive is invalid; the corresponding sample is dropped during sampling rather than substituted with a placeholder value, so a ring's reported statistic and its reported uncertainty always describe the identical set of samples. Full policy, the retired sentinel/clamp it replaces, and its measured impact are below, in "Invalid-variance policy".
   - **OLS covariance scaling**: under OLS the solvers return `(A^T A)^-1`, which is only a shape — it becomes a covariance after multiplication by the residual variance of the fit. That variance is computed **once**, in `fit_isophote`, from the exact fitted model evaluated at `angles` (the coordinate the coefficients were fitted in: ψ under EA sampling, φ otherwise) with `ddof = len(coeffs)`. The single value — **including the `sigma_bg**2` floor, applied at that same point** — scales both the geometry 5×5 block and the higher-order harmonic errors, so one fit yields one error scale. It reaches `compute_parameter_errors` through its `residual_variance=` keyword; that call deliberately does **not** pass `var_residual_floor`, since the floor is already applied. Evaluating the model at `phi` under EA sampling, or using the truncated 5-term model to rescale an ISOFIT `in_loop` fit, both produce internally inconsistent uncertainties — see `docs/agent/journal/2026-08-12_ea-ols-review.md` (agent-internal, not published).
   - **Exactly determined fits**: `isofit_min_points` equals the ISOFIT parameter count exactly (`1 + 2*(2 + L)` is `5 + 2*L`), so ISOFIT switches on at precisely `N == P`, where the model passes through every sample and no residual degrees of freedom remain. The residual variance is then reported as `0.0` (subject to the `sigma_bg` floor), which propagates to zero errors meaning "not measurable". In `compute_parameter_errors`, `residual_variance=0.0` means exactly that, and is distinct from `residual_variance=None`, which means "not supplied — rebuild the five-parameter model" and is retained only for external callers of this public function.
4. Estimate radial gradient (`fitting.compute_gradient`). Since 1.6.0 the comparison ring(s) are sigma-clipped with the fit's `sclip`, `nclip`, `sclip_low`, `sclip_high`, like the fitted ring (`_read_clipped_ring`; the clip runs compiled in `numba_kernels.clip_ring_values`, the rule of the compiled ring iteration, with a NumPy fallback that keeps the same samples). When `variance_map` is provided, gradient error uses exact per-sample variance (`Var(mean) = Σσ²_i / N²`) instead of scatter-based estimates. See "Gradient error and ring statistics" below for the full formulas, the deliberate mean/median asymmetry with the reported intensity, and a measured consequence for the reported gradient value itself.
5. Update geometry based on dominant harmonic coefficient.
6. Check convergence criterion: `abs(max_amp) < conver * convergence_scale * effective_rms` with iteration index check `i >= minit`. `convergence_scale` follows `convergence_scaling` (default `'sector_area'`: `max(1, sma * delta_sma * 2π / n_samples)`, with `delta_sma` the radial step); `effective_rms = max(rms, sigma_bg)` when `sigma_bg` is set, else `rms` (1.6.0, C20: the floor was `sigma_bg / sqrt(N)`, an error of the mean that a per-sample scatter rarely falls below). Without a variance map the same floor applies to the scatter in `intens_err` (`_ring_average(..., noise_floor=sigma_bg)`), in free and forced rings, single-band and multi-band. With `geometry_convergence=True` (switched on automatically with the outer regularization) a ring also converges when its geometry changes stay below `geometry_tolerance` for `geometry_stable_iters` consecutive iterations.

### Compiled ring iteration

Since 1.4.1 steps 1 to 3 of the default path (the ring read, masking, sigma clipping, the
five-term fit and the scatter of its residuals) run in one compiled call,
`numba_kernels.ring_iteration`, instead of a chain of NumPy and SciPy calls. On a ring of 64
samples (every ring below 10 px) that chain cost about ten times its own arithmetic. The rest
of the iteration (gradient, geometry step, convergence test, bookkeeping) stayed Python until
1.8.0, which compiled the whole loop of a default ring ("Compiled ring loop" below).

- **When it is used.** numba can be imported (a core dependency since 1.4.1; before, it
  came only with the `dev` extra) and is not disabled with `NUMBA_DISABLE_JIT=1`; the ring is sampled in polar
  angle (`use_eccentric_anomaly=False`); the in-loop ISOFIT solve is off; the array the ring is read from (the image for a bilinear
  read, its spline coefficients for a cubic one) and the variance map are native float64; the mask is
  `None` or a boolean array of the image's shape. Cubic and bilinear reads, fits with and
  without a variance map, and `isofit_mode='original'` are covered.
- **When it is not.** Eccentric-anomaly sampling, `simultaneous_harmonics=True` with
  `isofit_mode='in_loop'`, an integer or float mask in a direct call of `fit_isophote`
  (`fit_image` hands every mask over as boolean since 1.6.0), a bilinear read of an image that is not
  native float64 (float32, or a big-endian array taken straight from a FITS file; the cubic
  read is not affected, its coefficients are always float64), a variance map passed to `fit_isophote`
  without `variance_map_prepared=True`, and no numba. These keep the separate functions
  (`extract_isophote_data`, `sigma_clip`, `fit_first_and_second_harmonics`), which are also
  the reference the compiled routine is tested against. The ring of forced photometry always
  uses the separate functions.
- **Gradient rings and harmonic fits (1.8.0).** The rings `compute_gradient` and
  `compute_harmonic_gradient` compare with the fitted one go through `_read_clipped_ring`,
  which makes one compiled call, `read_clipped_ring_samples`, under the same conditions on the
  arrays (`_compiled_read_supports`); in free fits and forced photometry alike. The harmonic
  fit of one order in `compute_deviations` is the compiled `harmonic_pair_fit` for any float64
  samples, eccentric anomaly included, whatever their memory layout. Fits it flags (3 samples
  or fewer, nearly degenerate, a sample that is not finite) fall to the design-matrix solve,
  which also decides what such a ring reports.
- **What makes the kernels fast (1.8.0).** (1) The sines and cosines of the sample angles
  depend only on the number of samples, so they are computed once per ring size and kept
  (`_ring_angle_table`, the 256 sizes used last, read-only). (2) A ring that stays 3 px clear of
  the image edge is read without the tests for mirrored pixels. (3) The small normal matrices
  are inverted in place instead of through LAPACK. (4) The compiler may reorder sums, which
  lets the loops use the processor's vector instructions. That setting has a trap: it also
  cancels `np.isfinite`, which numba writes as `x - x == 0`. Code compiled with
  `_ROUNDING_FASTMATH` must test with `_is_finite`.
- **Short arcs.** The compiled fit solves the normal equations. That squares the condition
  number, which is harmless on a full ring and not on a ring the mask has reduced to a short
  arc. The routine therefore checks, for each of the five terms, the product
  `covariance[a, a] * normal_matrix[a, a]` (1 on a full ring, about 100 with half a ring left,
  8e3 with 30 % left) and hands the iteration back to the separate functions above
  `MAX_VARIANCE_INFLATION = 1e4`. A matrix that is singular, or singular to rounding (a
  non-positive product), is handed back as well.
- **Agreement.** On float64 input, samples agree with `scipy.ndimage.map_coordinates` to about 1e-15 relative
  and the fitted coefficients with `numpy.linalg.lstsq` to 1e-14 of the scatter; a whole fit
  agrees to a median of 1e-13 of the reported errors, not bit for bit. Forced photometry on a
  free fit's own rings reproduces its harmonics to rounding for the same reason. Without
  numba the separate functions run, so a fit agrees with the compiled one to the rounding
  above (in 1.4.1 that meant the 1.4.0 results bit for bit; later releases changed both
  paths alike).
- **Evidence and limits**: `docs/publication/reference/2026-12-02-speed-review.md` and
  `docs/publication/reference/2026-12-25-tuned-kernels.md`.

### Compiled ring loop

Since 1.8.0 the whole loop of a default ring runs in one compiled call, `ring_loop.ring_loop`:
the ring iteration above, the gradient, the convergence tests, the best iteration and the
geometry step. `fit_isophote` keeps what comes before and after the loop: the errors, the
reported average, the harmonics, the aperture photometry.

- **When it is used.** Under the conditions of the compiled ring iteration, with
  `integrator='mean'`, no ISOFIT and no regularization that acts on the ring
  (`_ring_loop_supports`). Both update modes, both reads, variance maps, fixed parameters,
  `sigma_bg`, `geometry_convergence`, the lazy gradient and `debug` are covered. So are the rings of
  an LSB-lock fit, except that the locked rings run in Python with the default
  `lsb_auto_lock_integrator='median'`.
- **When it hands a ring back.** Stop codes 1 and 3, a nearly degenerate fit, an empty
  comparison ring, a gradient that is not finite, and a ring that ends before any iteration was
  kept. It then returns `finished=False`, and the Python loop fits the ring from its
  start (about 1 % of the rings of the 40 SGA-2020 cutouts).
- **How the two loops stay equal.** The choice of the harmonic and the geometry step are single
  functions that both loops call; without numba they run as plain Python. The gradient and the
  bookkeeping are written twice. `tests/unit/test_ring_loop.py` compares the two loops ring by
  ring for 21 sets of options, with and without a variance map. A change to
  `compute_gradient` or to the loop of `fit_isophote` needs the same change in `ring_loop.py`.
- **Sums in NumPy's order.** `_pairwise_sum` adds in the order of `np.add.reduce`, so the means
  behind the gradient are the same to the last bit in both loops. NumPy before 2.3 adds more than
  8192 numbers in blocks, so there the loops can differ in the last digit on rings of more than
  about 1300 px.
- **Which copy of a routine runs.** numba puts a second copy of `_ring_iteration_numba` into
  the compiled loop and optimizes it again. Because that routine may reorder sums, the copies
  differ in the last digit, and the one loaded first serves both. The process that compiled the
  loop used one, and later processes, which load it from numba's cache, used the other: a second
  run differed from the first on rings that do not converge. `_load_ring_routines` loads the
  routine itself first, always. The same care is needed for any compiled function that calls one
  compiled with `_ROUNDING_FASTMATH`; a test fits the same image in two processes.
- **Counting calls.** A script that wraps `compute_gradient` or the ring reads to count them
  sees nothing of a compiled loop. Set `isoster.fitting.ring_loop = None` for the counting
  fit (as `benchmarks/draft_timings/run_draft_timings.py` does): the rings are the same.

### Compiled code and numba's cache

numba keeps compiled routines on disk and compiles a routine again when the file that defines
it changes. A routine it calls in another file is built into it, but that file is not checked:
after an edit of `numba_kernels.py` alone, the cached loop of `ring_loop.py` went on running the
old kernels without a word. Installing a release rewrites every file; a source checkout (an
edit, `git pull`, another branch) does not. `_numba_cache.stamp_all_sources`, called at the end of
each module with compiled code, therefore ties every routine to the time and size of all files in
`COMPILED_SOURCES`. **A new file with compiled code must be added to that list and call the
function** (`tests/unit/test_numba_cache.py` checks the list). After any edit of these files the
first fit compiles again: 7 s for a single-band and 13 s for a multi-band fit in one rough
measurement.

**Several processes and an empty cache.** When several processes start with an empty cache, each
compiles the routines and the last one to write a file wins. The files can then come from
different processes, and the compiled loop uses its own copy of the ring iteration instead of the
shared one. Fits stay correct, but the compiled loop and the Python loop can differ in the last
digit (about 1e-14), and tests that ask for equality to the last bit fail. Run one fit of each kind
(single-band, multi-band) before starting many processes, or give each process its own
`NUMBA_CACHE_DIR`. An empty cache directory repairs a mixed one.

### Compiled multi-band loop

Since 1.8.0 the whole loop of a default multi-band ring runs in one compiled call as well,
`multiband/ring_loop_mb.joint_ring_loop`, as in single-band ("Compiled ring loop" above).
`fit_isophote_mb` keeps the errors, the output row, the harmonics and the fixed-shape averages.

- **When it is used.** Under the conditions of `joint_ring_iteration` (next section), with the mean
  integrator and no regularization that acts on the ring (`_joint_ring_loop_supports`).
- **When it hands a ring back.** Stop codes 1 and 3, a singular fit, an empty ring and a pooled
  gradient that cannot be measured. The Python loop then fits the ring from its start.
- **How the loops stay equal.** Both call the same compiled iteration and the shared rules of
  `ring_loop.py` (`largest_free_harmonic`, `step_geometry`). The pooled gradient
  (`_joint_gradient` against `compute_joint_gradient`) and the bookkeeping are written twice;
  `tests/multiband/test_ring_loop_mb.py` compares the loops ring by ring. They agree to the last
  bit, except that the error of a gradient without a variance map can differ in its last digit
  (NumPy's `pow` against a product).
- **No reordered sums.** The multi-band routines are compiled without `_ROUNDING_FASTMATH`, so
  every copy of a routine gives the same digits and the loading order does not matter. They do
  not share compiled helpers with the single-band kernels that do reorder sums: such a kernel is
  optimized differently when a helper was compiled before it, so its last digits would depend on
  which kind of fit ran first (`numba_kernels_mb._invert_normal_matrix` is a separate copy).
- **Counting calls.** Set `isoster.multiband.fitting_mb.joint_ring_loop = None` for a fit whose
  calls are to be counted or replaced: the rings are the same.

### Compiled spline filter

A cubic read needs the image's B-spline coefficients, one filter pass over the whole image
(`sampling.prepare_sampling_image`; per band in `multiband/sampling_mb.prepare_sampling_stack`).
Since 1.8.0 both call `sampling.spline_coefficients`, which runs the compiled
`numba_kernels.cubic_spline_coefficients` or, without numba, `scipy.ndimage.spline_filter`. It is
SciPy's recursion with its mirror boundary and agrees with it to rounding. It is faster because
it filters many neighbouring lines side by side, in blocks that fit in the processor's cache,
where SciPy takes one line at a time. It runs on one thread on purpose: fits of many galaxies
already run in parallel processes, which threads inside a fit would compete with.

### Compiled multi-band iteration

The multi-band fit has compiled routines in `isoster/multiband/numba_kernels_mb.py`
(1.5.1, extended in 1.5.2 and 1.5.3). They share seven leading arguments, built once per
ring by `sampling_mb.compiled_read_arguments` (shared validity) or
`sampling_mb.compiled_loose_read_arguments` (loose validity: one mask and one flag per
band): the array to read, the pixels, the order, the masks, the variances.

- **`read_ring_stack`** reads a ring in every band (cubic or bilinear), reads the variances,
  looks the masks up at the nearest pixel (since 1.6.0 masked pixels are also `NaN` in the
  image stack, so a sample whose 2 x 2 footprint touches one is dropped as `NaN`, the
  single-band rule) and drops a sample from all bands when it is off
  the image, flagged by any band's mask, NaN in any band or without a finite positive
  variance in any band. The arithmetic is that of the separate kernels term for term, so the
  arrays it returns are bit for bit those of the separate calls.
  `sampling_mb._sample_along_ellipse` uses it under shared validity. Since 1.5.2 the masks
  are passed as the distinct arrays of the per-band list, so per-band masks take this path
  too, and a per-band-mask fit equals, bit for bit, the fit of the union mask. A mask that
  is not a writable C-contiguous float64 array (the routines index a tuple of masks, which
  needs one numba type) and a missing numba keep the separate calls.
- **`read_ring_stack_loose`** (1.5.2) is its loose-validity counterpart: it drops nothing
  and returns, band by band, which samples that band can use.
- **Sums in NumPy's order** (1.5.2). `_pairwise_sum` adds numbers the way
  `numpy.add.reduce` does: in turn below 8 numbers, with eight running sums combined in
  pairs up to 128, and as the sum of two halves beyond (first half rounded down to a
  multiple of 8). A mean or scatter computed with it equals `np.mean` or `np.std` to the
  last bit. The halving uses an explicit stack: a compiled function that calls itself
  crashed when loaded from numba's cache.
- **`_clip_ring`** (1.5.2) is the rule of `_per_band_sigma_clip` with those sums: each band
  is clipped on its own samples and a sample is kept if every band keeps it. Its limits,
  hence its samples, are those of the separate code on every ring. (In 1.5.1 the limits
  were summed in turn, which could keep other samples on a ring that is constant to
  rounding in one band.)
- **`joint_ring_iteration`** does one iteration: the coordinates, the read, the clipping,
  the joint fit of `B` intercepts and four shared terms, and the two residual scatters
  (plain, and weighted as the fit weights the data, which the convergence test uses). The
  shared terms of band `b` are multiplied by a factor `s_b`: 1 for the amplitude form, the
  band's radial gradient for the geometry-step form (`geometry_parameterized_solve`, the
  default), 0 for a band whose gradient is not finite. `fit_isophote_mb` uses it for
  `harmonic_combination='joint'` with `fit_per_band_intens_jointly=True`, shared validity,
  and any `multiband_higher_harmonics` mode except `simultaneous_in_loop`. Reference mode,
  the in-loop harmonic solve, decoupled intercepts, an ellipticity outside [0, 1), a
  singular or non-finite fit (the routine raises `LinAlgError`) and a missing numba keep
  the separate functions (`extract_isophote_data_multi_prepared`, `_per_band_sigma_clip`,
  `fit_first_and_second_harmonics_joint`, `evaluate_joint_model`), which are also the
  reference the routine is tested against. Loose validity has its own routines (below).
- **`ring_statistics`** (1.5.2) reads a ring, clips it if asked, and returns each band's
  mean, the variance of that mean with a variance map, and the scatter. These are bit for
  bit the numbers of `_ring_statistic_and_variance` with the mean; without a variance map
  the caller squares the scatter itself, because NumPy squares a scalar with the C library's
  `pow`, whose last bit a compiled product does not always reproduce.
  `compute_joint_gradient` uses it for the current ring and the gradient ring and
  `compute_harmonic_gradient_mb` for its two rings, all clipped as the fitted ring (the
  joint gradient read its rings unclipped until 1.6.0), under shared validity with
  the mean (`ring_statistics_loose` under loose validity). The median and a missing numba
  keep the separate calls.
- **`loose_ring_samples`** (1.5.3) reads a ring under loose validity and clips each band on
  its own samples (`_clip_ring` called with one band at a time, so no band's clipping
  removes another band's sample). It returns `(B, N)` arrays whose band `b` holds its kept
  samples first, and each band's count before and after clipping: bit for bit what
  `_sample_along_ellipse` followed by `_per_band_sigma_clip_loose` give.
  `fit_isophote_mb` uses it under loose validity in every mode outside the scope of the
  next routine.
- **`ring_statistics_loose`** (1.5.3): `ring_statistics` on those samples, each band's mean
  on its own samples, bit for bit. Both gradients use it under loose validity with the
  mean.
- **`joint_ring_iteration_loose`** (1.5.3) is `joint_ring_iteration` for loose validity:
  the samples of `loose_ring_samples`, the band-drop test (`loose_validity_min_per_band_count`
  and `_frac`), the joint fit over the kept bands with each band's own samples (band
  weights, `per_band_count` normalization, the factors `s_b`), the coefficients and
  covariance written back at the places of all bands (NaN and zero for a dropped band),
  and both scatters. The fit solves the normal equations of
  `fit_first_and_second_harmonics_joint_loose` with the sums in another order, so it agrees
  with it to rounding. Its scope is that of `joint_ring_iteration`; the stop codes are
  decided in Python from the counts and kept-band flags it returns, and the output row
  evaluates each band's model once per ring (`fitting_mb._loose_model_per_band`, which the
  separate path uses as well).
- **`harmonic_deviations`** (1.5.2) fits the higher-order harmonics of all bands and orders
  of a ring, as `compute_deviations` does one at a time, for the `independent` mode: in one
  call when the bands share one sample set, and since 1.5.3 in one call per band when each
  has its own (loose validity). It solves the three-term normal equations. With a variance
  map the separate function does the same; without one it uses an SVD-based solve, so a fit
  whose variance inflation `covariance[a, a] * normal_matrix[a, a]` is not below
  `MAX_VARIANCE_INFLATION` (short arcs) is handed back to it, as in the single-band
  routine. A singular fit raises and is handed back as a whole.
- **`joint_error_covariance`** (1.6.0) is the error step of every joint mode
  (`fitting_mb._joint_coefficient_covariance`): the covariance
  `(A^T W A)^-1 A^T W S W A (A^T W A)^-1` of a solve, with `S` the pixel variance or each
  band's own noise (the scatter about that band's own harmonic fit). The NumPy form
  (`_joint_coefficient_covariance_numpy`) rebuilds the stacked design matrix of the solve
  and multiplies it out. The compiled routine sums `A^T W S W A` band by band from each
  band's harmonic sums (one set for all bands when they share their angles) and solves each
  band's own fit from the same sums. The quantity is the same and the order of the sums
  differs, so the two agree to rounding. The variance-map shortcut (equal band weights, no
  count normalization: `w (A^T W A)^-1`) is the same multiplication in both, so it is bit
  for bit; when it covers the whole matrix (every band in the solve, the default with
  variance maps) `_joint_coefficient_covariance` returns it before preparing the call.
  Shared validity passes its arrays without a copy; loose validity pads each band's
  samples to one row. It runs once per ring, for the reported iteration, and at every
  iteration only when a regularization reads `sigma_amp`. A singular own fit (the routine
  raises `LinAlgError`) and a missing numba use the NumPy form, which solves that fit by
  least squares. On the comparison harness it moves only error columns, by at most
  1.01e-13 of their value on the mocks, and nothing on the SGA sets; the step costs 6.1
  instead of 20.6 microseconds per ring on the 40 SGA g + r fits
  (`outputs/benchmark_prepaper_fixes/u2b/`).
- **No conditioning guard in the iteration.** The separate joint fit already solves the
  normal equations (`numpy.linalg.solve` on `A^T W A`), so the compiled routine changes the
  order of the sums and not the method.
- **What stays in Python.** In the Python loop, the pooling of the per-band gradients, the
  geometry step, the convergence test and the output row (the compiled loop of 1.8.0 does the
  first three itself). The model of the fit is not returned by the
  iteration; it is evaluated once per ring for the output row.
- **Output row.** `fit_isophote_mb` keeps the inputs of the best iteration so far and calls
  `_best_iteration_row` once, wherever the ring ends (including the early returns with stop
  codes 1 and 3). Before 1.5.1 the row was rebuilt at every improvement.
- **Agreement.** Reads, clipping, gradient rings, per-band masks and the loose read change
  nothing. `joint_ring_iteration` makes a fit agree with 1.5.0 to rounding (median 5e-14 of
  the reported errors, largest 3.9e-4 on the 96 SGA three-band fits), which is less than
  1.5.0 itself moves when the images are changed by 1e-13. `harmonic_deviations` moves the
  stored harmonics by at most 3.4e-13 of their error on those fits and nothing else.
  Without numba the separate functions run, which then gave the 1.5.0 results bit for
  bit; later releases (1.6.0) changed both paths alike, so the two still agree to the
  rounding above.
- **Evidence and limits**: `docs/publication/reference/2026-12-03-multiband-speed.md` (1.5.1)
  and `2026-12-03-multiband-speed-part-2.md` (1.5.2).

### Invalid-variance policy

A per-pixel variance describes how noisy that pixel's measurement is; to carry any usable
information it must be a finite, strictly positive number. `driver.py` scans the caller's
`variance_map` once per `fit_image` call and marks every non-finite entry (`NaN` or infinite)
and every non-positive entry (zero or negative) as `NaN`, emitting one warning per category
(non-finite, non-positive). `sampling.extract_isophote_data` then drops the corresponding
sample outright, the same way it already drops masked pixels:
`valid &= np.isfinite(var_vals) & (var_vals > 0.0)`. The consequence for every downstream
ring statistic — intensity, gradient, and their uncertainties — is that the value and its
error bar are always built from the identical set of samples.

**Checking the value alone is not sufficient for a raw map.** Variances are sampled with
bilinear interpolation, which blends each sample from the four surrounding image pixels.
Non-finite entries propagate through that blend on their own, so a `NaN` or infinity always
reaches the value check. Zero and negative entries do not: an isolated zero pixel averaged
with three positive neighbours yields a positive interpolated variance that the value check
accepts, leaving an unusable sample in the ring with an understated variance. Measured on a
flat test map, one zero-variance source pixel produced an interpolated variance of 1.95
against a true 4.0, and one negative pixel produced 1.44.

`sampling._bilinear_support_is_valid` therefore also checks the four source pixels feeding
each sample, and `extract_isophote_data` applies it by default. Its cost is proportional to
the number of samples in a ring rather than to the image size, so it stays cheap on large
images.

`fit_image` has already replaced every unusable entry with `NaN` before any sampling
happens, so for it the check is redundant. It passes `variance_map_prepared=True` down
through `fit_isophote` and `compute_gradient` to skip it: instrumenting a 62-isophote fit of
a 1133×1133 image confirms the check runs **zero** times inside `fit_image`, so the normal
pipeline carries no extra cost at all. The flag defaults to `False`, so the lower-level
functions — which are public through `isoster/optimize.py` — remain correct when a caller
passes a raw, unvalidated variance map straight to them. Setting it to `True` is a promise
that unusable entries are already non-finite; it is an optimisation, not a behaviour switch.
On a direct call the check is one extra pass over the ring's variance samples. (A figure of
0.11 ms per ring once quoted here was measured on the 1.0.0 development code without an
archived printout and has been dropped.)

**Entries under the mask (1.6.0).** No read uses a masked pixel (masked image pixels are
`NaN` and every sample whose footprint touches one is dropped), so the variance entries
under the mask are set to `NaN` without a warning and without being counted as invalid.
The one place a variance is read away from a kept sample, the outer taps of a cubic
read in `intens_err_with_geometry`, uses the ring's mean variance for a tap on an unusable
pixel. Multi-band does the same per band (`_mark_invalid_variance(..., mask=...)`).

**Multi-band follows the same rule**, through
`multiband.sampling_mb._mark_invalid_variance`. There is one structural difference worth
knowing: every multi-band entry point that accepts a raw variance map routes through
`_resolve_variance_maps`, so the stacks handed to the sampler are *always* pre-marked. That
makes the source-pixel check unnecessary on that side — there is no equivalent of
`variance_map_prepared`, because there is no unprepared path. A second difference is the
interpolation kernel: multi-band uses a numba kernel that, at an exact final row or column,
collapses onto the last cell rather than shifting to the last two the way SciPy does. The
two agree for all finite data and differ only for a `NaN` sitting in the penultimate cell of
a sample landing exactly on the final index — a corner that no real ellipse path reaches.

Two earlier mechanisms handled the same input problem differently, and both have been
retired:

- A `VARIANCE_SENTINEL = 1e30` substitution for non-finite entries, meant to give the
  affected pixel a near-zero weight in a weighted fit.
- A clamp of non-positive entries to `1e-30`, meant to give the affected pixel a bounded
  (very large but finite) weight instead of a division by zero.

Both kept the flagged pixel *in* the sample set while distorting how much it counted,
rather than removing it. The clamp was the more damaging of the two: because a ring
gradient's uncertainty combines the per-sample variances of two rings, a single `1e-30`
entry could shrink the combined gradient error by roughly fifteen orders of magnitude —
making it disappear numerically. A spuriously tiny error is not a cosmetic problem, because
three downstream checks trust it directly: the `maxgerr` gradient-quality gate, the
signal-to-noise damping applied to the geometry update, and the low-surface-brightness (LSB)
auto-lock trigger. None of the three can trip correctly when the error they compare against
is many orders of magnitude too small.

A real-data demonstration on a DECaLS cutout of `2MASXJ12504800+4231220`, with a block of
pixels deliberately set to zero variance to simulate a defect, shows the effect concretely:
the retired clamp collapsed `grad_error` by roughly 12-13 orders of magnitude on the
affected rings, while the corrected code instead drops samples from the affected rings (a
one-off count of 89 samples across 5 rings was measured during development; this specific
count is not reproduced by the committed demo script and should be read as illustrative,
not as a pinned regression value). At one semi-major axis on that image (144.21 pixels),
the retired code accepted the isophote (stop code 0); the corrected code correctly flags it
as a gradient-quality failure (stop code -1) — a rejection that the old, artificially tiny
error had been silently suppressing. Runtime effect of the fix, measured on the same
demonstration: +0.01% for pure OLS, +0.79% for a clean WLS run, and -11.76% (faster) for the
WLS run carrying the injected defect.

### Gradient error and ring statistics

The radial gradient reported for an isophote is the difference between two "ring
statistics" — a representative intensity for the current radius and for a radius one step
further out — divided by the radial step. The gradient's uncertainty is built from the
variance of those same two ring statistics, computed by one shared helper,
`_ring_statistic_and_variance` in `isoster/_shared.py`, so the reported value and its error
always come from the same estimator on the same samples:

- **Unweighted mean** (the default `integrator='mean'`, and the branch used for
  `'adaptive'` when not otherwise resolved): variance is `sum(v_i) / N**2`, where `v_i` are
  the per-sample variances and `N` the sample count — the ordinary variance of a mean of
  independent, non-identically-distributed measurements.
- **Unweighted median** (`integrator='median'`): variance is
  `pi * N / (2 * (sum(1/sqrt(v_i)))**2)`, a normal-theory asymptotic result. For uniform
  variance (all `v_i = sigma**2`) this reduces to the familiar `pi * sigma**2 / (2*N)` — the
  ordinary mean-of-`N` variance `sigma**2/N`, inflated by the `pi/2 ≈ 1.571` factor that
  makes the median a less efficient (noisier) estimator than the mean under Gaussian noise.

The median formula is an **approximation**, not an exact result: its normal-theory
derivation assumes independent, identically distributed Gaussian samples, but a real
isophote ring carries genuine azimuthal structure (the galaxy's light is not uniform around
the ring) and neighbouring samples are correlated, because the interpolation
(`scipy.ndimage.map_coordinates`, cubic or bilinear) blends each sample from nearby pixels. Monte Carlo tests
against both formulas showed agreement within about 0.08% for uniform per-sample variance
and 1.36% for heteroscedastic (spatially varying) variance — close enough to trust as an
error estimate, but not exact in the way a from-first-principles derivation on independent
Gaussian samples would be.

When no variance map is supplied, the same helper falls back to a scatter-based error
computed directly from the sampled intensities (`np.std(intens)**2 / N` for the mean, with
the same `pi/2` penalty for the median). This scatter reflects everything that varies
around the ring — photon noise, but also any real azimuthal structure in the galaxy's light
at that radius — so it should be read as an **upper bound** on the noise, not a pure noise
estimate.

**A deliberate asymmetry.** Under WLS (a variance map supplied), the ring **intensity**
reported for `integrator='mean'` is *not* the unweighted mean described above: it is the
inverse-variance-weighted mean of the clipped samples (`fitting._ring_average`; until 1.6.0
the inverse-variance-weighted intercept of the harmonic fit, now the debug column
`intens_fit_intercept`), which gives more influence to lower-variance (more trustworthy)
samples. The ring **gradient**, by contrast, always uses the unweighted mean's location and
variance, through `_ring_statistic_and_variance`, and never weights. These are different quantities computed for different purposes: the
intensity is a per-isophote photometric measurement, where down-weighting noisy pixels is
desirable, while the gradient is a diagnostic comparison between two rings, where matching
the same, simple estimator on both sides keeps the comparison honest. The difference is
intentional and should be stated explicitly rather than left implicit.

The asymmetry applies to `integrator='mean'` only. Under `integrator='median'` the reported
intensity is an **unweighted median** even when a variance map is supplied, so `intens_err`
comes from that median's own variance via `_ring_statistic_and_variance`, not from the
weighted intercept (1.4.x; since 1.6.0 the mean's error is that of the weighted mean, not
of the intercept). Rescaling the weighted intercept's error by `sqrt(pi/2)` — the factor
that converts a mean's error to a median's — is correct only when the ring's variances are
uniform. Once they vary with angle, the intercept of a five-parameter fit becomes correlated
with the sin/cos terms, and its variance is no longer the median's by any constant factor.
Measured across several spatial variance patterns, the rescaled value ranged from 0.75x to
3.21x the correct median error, so the mismatch can understate as well as overstate the
uncertainty; it is exactly 1.00x only for uniform variance.

**A consequence for the reported gradient value itself.** The per-ring location formulas
are byte-identical before and after this fix, so one might expect only the error bars to
change. That is not quite true: `gradient_error` also gates two control-flow decisions in
`fitting.compute_gradient` that select *which* ring's gradient gets reported — the
`need_second_gradient` decision and the final slope guard that replaces a too-shallow
gradient by 0.8 times the previous one (status `GRADIENT_SLOPE_GUARD`), both of which compare a candidate gradient, or its
relative error, against a threshold. A corrected — typically larger — error can therefore
push a borderline case across one of these thresholds and change which baseline (one-step
or two-step) is reported, and hence the numeric gradient value itself, not only its
uncertainty. This was measured directly on the regression fixture in
`tests/unit/test_gradient_error.py::test_corrected_error_can_change_which_baseline_is_selected`:
the old code reported `(gradient, error) = (-2.56, None)`; the corrected code reports
`(-1.185, 0.2805)`. This is the fix working as intended — the gradient error is the first
thing this downstream logic consumes — but it means fitted gradients on borderline
isophotes with heteroscedastic variance maps can shift as a result of this change, not only
their reported uncertainty.

**Two gradients (1.4.0).** `compute_gradient` is the fit's gradient: a one-sided (outward)
difference between `sma` and the next radius step, as in photutils, used for the geometry
steps, the `maxgerr` test, the LSB lock and the geometry errors. It is too shallow on a
profile that flattens outward, so it no longer normalizes the harmonics.
`compute_harmonic_gradient` does: a centred difference between the rings at
`sma / (1 + r)` and `sma * (1 + r)` on the reported ellipse, read, clipped and averaged like
the fitted ring. `fit_isophote` calls it once, after the loop, for rings with stop code 0 or
2 that pass the `maxgerr` rule, and divides the harmonics of all three free-fit paths by it
there (post-hoc, simultaneous post-hoc, and the raw in-loop ISOFIT amplitudes kept from the
best iteration). `extract_forced_photometry` uses the same function. It returns `None` when
it cannot be measured; the harmonics are then 0.0 (free fit) or `NaN` (forced), never
normalized by another gradient. Canonical description and numbers: `docs/03-algorithm.md`,
"Gradient of the harmonic normalization". The multi-band fitter has the same split since
1.5.0: `compute_joint_gradient` for the fit, `compute_harmonic_gradient_mb` (one value per
band, `None` for a band without a usable one) for the harmonics.

**Intensity error with the geometry refit (1.6.0).** `intens_err` keeps the photutils
meaning. `intens_err_with_geometry` adds the correlation of samples that share pixels and
the response of the average to the refitted geometry. The formula, the calibration and the
limits are in `docs/03-algorithm.md`, "Intensity error with the geometry refit". The
interface is as follows.

- `fit_isophote` computes it once per ring, after the loop, through
  `_store_intensity_error_with_geometry`, next to `_store_ring_average` (also on the
  early stop-1 exit). Its inputs are the reported iteration's angles, clipped intensities,
  sampled variances and integrator, and the extra harmonic orders of its design (ISOFIT
  `in_loop` only). It also uses a per-ring context built after the cubic-to-bilinear
  fallback: the sampled image's shape, the read's interpolation order, the variance map,
  eccentric-anomaly sampling, which parameters are free (`not fix_center`, `not fix_eps`,
  `not fix_pa` of the configuration the ring is fitted with, so LSB-locked rings count as
  fixed), `sigma_bg` and `debug`.
- `extract_forced_photometry` calls `intensity_error_with_geometry` with nothing free.
  `driver.fit_central_pixel` reports `sqrt(variance)` of the pixel with a map, and `NaN`
  without one.
- Every row carries `intens_err_with_geometry`, `NaN` where it is undefined (fewer than
  six samples, a singular fit or `P D`, no best iteration). Debug rows also carry
  `intens_err_fixed_geometry`, so `Table(rows=...)` sees the same keys on every row.
- It is computed by default with no switch: on 1.6.0 it cost 8.6–11.5 % of the single-band fit
  time (12 SGA-2020 galaxies with and without their variance maps, and the 2001×2001 mock
  with and without a map; median of five alternating runs of frozen copies of d108d77 and
  4e2952c, `outputs/benchmark_prepaper_fixes/u4/timing_summary.out`), within the 15 %
  budget of the pre-paper round.
- It changes no other number: the fit never reads it.
- Since 1.8.0 the mean of a five-term fit has its own shorter routine,
  `_mean_intensity_error_numba`, which sums over the pixels the ring touches instead of over
  pairs of samples. The median, in-loop ISOFIT and a nearly degenerate fit keep the general
  `_ring_intensity_error_numba`; `ring_intensity_error` chooses. The two agree to 1e-9 or
  better on real fits, and both are tested against `intensity_error_numpy`.
- Multi-band rows do not carry it yet. The joint geometry responds to all bands and its
  response differs band by band (`docs/10-multiband.md`, "Known limitations").

## Stop Codes (Implemented Semantics)

Stop codes currently emitted by core `isoster` fitting paths are:

- `0`: converged / successful forced extraction.
- `1`: too many sigma-clipped samples (`actual_points < total_points * (1.0 - fflag)`; masked samples are removed during sampling and do not count). Not emitted in forced mode.
- `2`: reached `maxit` without convergence; best-so-far geometry fallback.
- `3`: an iteration kept too few points (`< 6`) for the first/second harmonic fit, or its solve was singular. The ring stops; the row reports the best earlier iteration (finite intensity, that iteration's `ndata` and `usable_fraction`) or NaN when there was none. In forced photometry the ring itself has fewer than six samples. Multi-band: the same, plus fewer than two surviving bands under loose validity and a dropped reference band in `ref` mode.
- `-1`: gradient-related failure (a gradient of exactly zero stops at once); also the `sma = 0` central row when its pixel is masked, non-finite (1.2.4), or outside the image.

Canonical user-facing stop-code documentation lives in `docs/01-user-guide.md`.

## Output Contract

`fit_image` returns:

- `results['isophotes']`: list of dict rows, one per sampled/fitted SMA.
- `results['config']`: the resolved `IsosterConfig` object.

First isophote (1.6.0): the driver tries the anchor at `sma0`, the `max_retry_first_isophote` perturbed starts (`_first_isophote_perturbations`), the `first_isophote_fail_count - 1` probes and, last and only when `max_retry_first_isophote > 0`, the moment rescue (`_shared._first_isophote_moment_rescue` with `_shared._second_moment_shape`; multi-band passes the reference band's image and resolved mask and a closure over `fit_isophote_mb`). The rescue appends its attempts to `first_isophote_retry_log` (`method="second_moments"`) and sets `first_isophote_moment_rescue=True` when it supplies the anchor; a fit that succeeds earlier never reaches it. Algorithm and evidence: `docs/03-algorithm.md`, "First isophote of very flat galaxies".

Every row of every path (free, forced, central pixel; single-band through `_build_fit_result`, multi-band at both result assemblies) carries `minor_axis_below_one_pixel = sma * (1 - eps) < 1`, stamped by `_shared._flag_minor_axis_below_one_pixel` (one shared column in multi-band, whose geometry is common to the bands). It is a flag only: nothing reads it back.

### FITS Output Layout

`isophote_results_to_fits` writes a 4-HDU FITS file:

| HDU | Type | Name | Contents |
|-----|------|------|----------|
| 0 | `PrimaryHDU` | — | Empty (no data, minimal header) |
| 1 | `BinTableHDU` | `ISOPHOTES` | One row per isophote; columns match the isophote dict keys |
| 2 | `BinTableHDU` | `CONFIG` | Two columns: `PARAM` (string) and `VALUE` (JSON-serialized string), one row per config field |
| 3 | `BinTableHDU` | `META` | Same `PARAM`/`VALUE` JSON layout, carrying the remaining top-level result keys (`lsb_auto_lock*`, `first_isophote_*`, the outer-regularization flag, …) |

This replaces the previous approach of writing config fields as FITS header keywords, which triggered `HIERARCH` warnings for long keyword names.

Backward compatibility: `isophote_results_from_fits` detects whether an `ISOPHOTES` extension is present. Legacy single-table files (config in header keywords) are still readable; the `CONFIG` HDU is simply absent and the reader returns `config=None` — no header-keyword reconstruction is performed.

Inputs are prepared once at the top of `fit_image` and `fit_image_multiband`, before any read path (1.6.0): `_shared._prepare_input_image` (array, 2-D, integers to float64, ±inf to NaN on a copy, masked-array mask taken out) and `_shared._prepare_input_mask` (shape check, non-zero is bad, masked-array mask merged). An image or mask that needs none of this is passed through as the same object, so the compiled paths, which need a native float64 image and a boolean mask, see what they saw before. Configs reject unknown fields and validate assignment (`ConfigDict(extra="forbid", validate_assignment=True)`); validators that set a field use `config._set_field_quietly` so they do not re-enter validation, and the LSB-lock clones are built with `model_copy(update=...)`. A ring whose harmonic solve is singular ends with stop code 3, in free and forced fits and in multi-band. The multi-band `harmonics_shared` flag is saved in the FITS `META` HDU and in ASDF and read back in preference to the config.

Each isophote row includes geometry/intensity fields and optional blocks depending on config. See `docs/01-user-guide.md` (Output Reference) for the complete per-field reference. Summary of optional blocks:

- Harmonic deviations (`compute_deviations` or `simultaneous_harmonics`): `a{n}`, `b{n}`, `a{n}_err`, `b{n}_err` for requested `harmonic_orders`.
- Full aperture photometry (`full_photometry` or `debug`): `tflux_e`, `tflux_c`, `npix_e`, `npix_c`.
- CoG (`compute_cog` in regular mode): `cog`, `cog_annulus`, `area_annulus`, `flag_cross`, `flag_negative_area`, `flag_cog_interpolated`. Since 1.2.4 `area_annulus` is the area a ring adds beyond the largest ellipse inside it (never negative, and a ring after a shrunken one is not counted twice), and a NaN central pixel no longer turns the whole curve NaN. Since 1.6.0 any ring without a finite intensity inside the last measured ring takes the intensity interpolated in sma (`cog.fill_unmeasured_intensities`, shared with `cog_mb`) and is flagged in `flag_cog_interpolated` (`flag_cog_interpolated_<b>` in multi-band).
- Debug diagnostics (`debug`): `ndata`, `nflag`, `grad`, `grad_error`, `grad_r_error`, `grad_harmonic` (1.4.0: the centred gradient that normalizes the harmonics; NaN where they are not measured), `intens_fit_intercept` (1.6.0: the harmonic fit's constant term, the reported intensity before 1.6.0) and `intens_err_fixed_geometry` (1.6.0: the shared-pixel part of `intens_err_with_geometry`).
- Automatic LSB geometry lock (`lsb_auto_lock`): per-isophote `lsb_locked` (bool) and a single `lsb_auto_lock_anchor=True` marker on the first locked isophote (`False` everywhere else, including inward isophotes and the central pixel, so the schema is uniform). Top-level result dict also gains `lsb_auto_lock`, `lsb_auto_lock_sma`, `lsb_auto_lock_anchor_sma` (the true geometry anchor, which the marker does not identify), and `lsb_auto_lock_count`.
- Outer regularization (`use_outer_center_regularization`): the top-level result dict gains `use_outer_center_regularization` (echo) and nothing else. No per-isophote fields are added. The reference keys `outer_reg_x0_ref`, `outer_reg_y0_ref`, `outer_reg_eps_ref`, `outer_reg_pa_ref` of 1.2.x were removed in 1.3.0.

## Known Behavior Notes

- `template` takes precedence over regular fitting.
- `compute_cog` is only run in regular mode in current `fit_image`; forced/template branches return before CoG attachment.
- Regular mode passes `previous_geometry` during outward/inward growth, so central regularization can apply when enabled.
- Inward growth starts only when the first fitted isophote has an acceptable stop code (`0`, `1`, or `2`).
- **Inward-first loop order**: the regular-mode driver unconditionally runs the inward loop *before* the outward loop. The order does not affect the output: the inward loop uses no outward result, and the result list is assembled in sma-sorted order, so consumers that iterate over `results['isophotes']` by index are unaffected. (The order was introduced for an earlier design of the outer regularization, removed in 1.3.0, that built a reference geometry from the inner rings.)
- Automatic LSB geometry lock (`lsb_auto_lock=True`): the outward growth loop maintains a one-way state machine (free → locked). The detector inspects `stop_code`, `grad` and `grad_error` on each new outward isophote, debounced by `lsb_auto_lock_debounce`. On commit, the driver clones the config with `fix_center=fix_pa=fix_eps=True`, `integrator=lsb_auto_lock_integrator`, geometry carried from the isophote *before* the trigger streak, and continues outward growth with the locked clone. Inward growth always uses the original free config. `debug=True` is auto-enabled internally when the caller leaves it off (with a `UserWarning`). The lock is only wired into the regular-mode driver — template-based forced photometry emits a `UserWarning` and the feature is silently inactive. It is agnostic to `use_eccentric_anomaly`, `simultaneous_harmonics`, and isofit-style modes because the detector reads only per-isophote gradient diagnostics.
- Outer regularization (`use_outer_center_regularization=True`, redesigned in 1.3.0): a step damping measured against the ring's own noise, applied inside `fit_isophote` on outward rings only. Once per ring the fitter reads `outer_reg_tolerance` (the centre's is a fraction of sma) and `outer_reg_strength` (times the optional logistic ramp `1 / (1 + exp(-(sma - onset) / width))` when `outer_reg_sma_onset` is set). On every iteration it computes `sigma_amp`, the 1-sigma error of a geometry harmonic amplitude: the root mean of the four geometry-harmonic variances, from the exact covariance under WLS and from `(A^T A)^-1` times the ring's scatter about the harmonic model under OLS. Each geometry step is then multiplied by `1 - alpha`, with `alpha = lam*s^2 / (1 + lam*s^2)` and `s = |step-per-amplitude factor| * sigma_amp / tolerance` (`_tikhonov_alpha(coeff, lambda_sma)` in `isoster/_shared.py`; the name is historical). An infinite tolerance gives `s = 0` and leaves that parameter undamped; there are no per-parameter weights (`outer_reg_weights` was removed in 1.3.0 because it duplicated the tolerances). `s` is a ratio of two numbers in the same units, so the fit does not change when the image is multiplied by a constant. The damping is applied before the `clip_max_*` caps and is skipped under `simultaneous_harmonics=True` (announced at config time). The driver has no code for the feature beyond writing the result flag; there is no reference geometry and no term in `effective_amp` any more (`outer_reg_mode`, `outer_reg_ref_sma_factor`, `outer_reg_weights` and the reference builder were removed; passing a removed option raises). The central regularization keeps its penalty in `effective_amp`, now multiplied by `sigma_amp`. After the automatic LSB lock, `fix_center=True`, `fix_pa=True`, and `fix_eps=True` leave no step to damp. The feature is only wired into the regular-mode driver — template-based forced photometry emits a `UserWarning` and the feature is silently inactive. The multi-band fitter uses the same rule, with `sigma_amp` from the covariance of the four shared geometry harmonics of the joint fit (since 1.6.0 the covariance built from each band's own noise, so it does not depend on the overall scale of `band_weights`). Full reference: `docs/08-outer-regularization.md`.

## Huang2013 Campaign Workflow

The external Huang2013 mock-comparison workflow under `examples/example_huang2013/` is a two-stage pipeline:

1. Profile extraction (`run_huang2013_profile_extraction.py`) with per-method status captured in `*_profiles_manifest.json` (success/failed without aborting the case).
2. QA afterburner (`run_huang2013_qa_afterburner.py`) that tolerates missing method products and emits `*_qa_manifest.json` with skip/failure metadata.

Extraction retries are method-local and shared across photutils/isoster with fixed policy:

- Maximum attempts: 5
- `sma0` increment: +2.0 pixels per retry attempt
- `astep` increment: +0.02 per retry attempt
- `maxsma`: multiplied by `0.95` per retry attempt (5% decay each attempt)
- Retry metadata (`fit_retry_log`, `attempt_count`, `max_attempts`) is persisted in per-method run JSON.

For full-sample execution, `run_huang2013_campaign.py` iterates galaxies/mock IDs, continues across case failures, and writes campaign-level summary JSON/Markdown with aggregate method failure counts plus explicit failed/timeout case labels (per method and QA stage).

Campaign controls include verbose stage telemetry (`--verbose`), per-stage logs (`--save-log`), per-stage timeout guard (`--max-runtime-seconds`, default 900), resume pointers (`--continue-from`, `--continue-from-case`), and skip-existing/rerun control (`--update`).

QA afterburner uses extraction-manifest method status as a guard and skips method QA/comparison for methods with non-success extraction status.

For QA/model reconstruction robustness, isoster 2-D model building in the Huang2013 workflow sanitizes profile rows before calling `isoster.build_isoster_model(...)`: rows with non-finite required fields are filtered, duplicate SMA rows are de-duplicated, and any residual non-finite model pixels are replaced with `0.0` with an explicit warning.

Default output layout is case-scoped:

- input FITS: `<huang-root>/<GALAXY>/<GALAXY>_mock<ID>.fits`
- generated artifacts: `<huang-root>/<GALAXY>/mock<ID>/...`

### Reorganization Boundaries (Planned, Compatibility-Preserving)

Target module boundaries for the campaign reorganization are:

1. CLI wrappers (stable user entry points):
   - `run_huang2013_campaign.py`
   - `run_huang2013_profile_extraction.py`
   - `run_huang2013_qa_afterburner.py`
2. Shared workflow contract module:
   - `huang2013_campaign_contract.py` for canonical case prefix, artifact/manifest path conventions, and manifest status parsing.
3. Future orchestration modules (next slices):
   - campaign case planner/executor and stage command builder split out of the CLI wrapper.

This boundary keeps extraction and QA behavior unchanged while reducing naming/path drift between stages.

### Manifest Compatibility Contract

Manifest compatibility is preserved with additive-only schema evolution:

- Filenames remain unchanged:
  - extraction: `*_profiles_manifest.json`
  - QA: `*_qa_manifest.json` (plus existing tag suffix variant)
- Existing stable fields remain unchanged:
  - extraction: `method_runs`, `run_summary`, `warnings`
  - QA: `method_outputs`, `method_skips`, `method_failures`, `comparison_qa`, `warnings`, `run_metadata`
- Cross-stage status contract remains:
  - QA/campaign decisions read `method_runs.<method>.status` from extraction manifest.
- New fields may be added, but existing field names/types above must remain backward compatible.

## Verification and Artifacts

- Tests: `tests/`
- Benchmarks/profiling: `benchmarks/`
- Reproducible examples: `examples/`
- Generated artifacts: `outputs/`

### Cross-tool harmonic scale (`benchmarks/harmonic_scale/`)

Settles whether isoster, photutils and AutoProf put `a_n` and `b_n` on the
same scale, which is what lets a cross-tool harmonic comparison be published.
Five modules, each with one job:

| Module | Responsibility |
|---|---|
| `conventions.py` | The one place that knows what each tool means by `a_n` and `b_n`, and the four ways AutoProf differs |
| `adapters.py` | One fixed-aperture measurement per tool, on identical imposed rings, with the returned geometry verified rather than trusted |
| `autoprof_worker.py` | Runs inside the AutoProf venv (it pins `numpy<2`), drives the forced pipeline, and instruments both sampling modes |
| `run_harmonic_scale.py` | The designed grid, the pilot/validation split, tolerance freezing, and the archive gate |
| `claims.py` | Reduces a run to the numbers Part A stands behind — shared by the freeze and the check so the two definitions cannot drift |

Two design points that are easy to undo by accident:

- **`ap_iso_interpolate_start` is a grid axis, not a setting.** It selects
  Lanczos sampling below a radius threshold and nearest-pixel rounding above
  it, and it is the largest effect in the study by an order of magnitude. The
  threshold is `ap_iso_interpolate_start * results["psf fwhm"]`, and on the
  forced pipeline that PSF is **not measured** — the `psf` step is
  `PSF_Assumed`, which hardcodes 4.0 px. The worker observes AutoProf's own
  branch anyway, by watching whether the interpolator ran, because the
  per-ring mode is the measurand and the PSF step is swappable.
- **Raw amplitudes are the primary track; Bender is secondary and currently
  unlicensed for AutoProf.** The raw reconstruction is exact from the native
  pair and `b0`, and needs no gradient. Bender normalization needs one that
  AutoProf does not report, so those columns are NaN with a stated reason
  rather than filled. See `docs/09-exhausted-benchmark.md` for the profile
  schema and its version-2 migration note.

Two campaigns, one per galaxy, each additive and independently frozen:
`sersic_n2_compact` (n=2, R_e=25, 241 px) and `sersic_n4_extended` (n=4,
R_e=40, 321 px). Each has its own archive, its own `frozen_tolerances*.json`
and its own noise-seed blocks; `FIXTURES` in `run_harmonic_scale.py` is the
registry, and `--fixture` selects one. The first campaign's `extra_cases` is
empty on purpose — that is what keeps its grid, and therefore the fingerprint
its committed archive was gated under, from moving.

The second campaign adds an `ap_set_psf` axis. Since AutoProf's `psf` step
assumes 4.0 px, that option is the only way to move the interpolation switch
independently of `ap_iso_interpolate_start`, which makes two separate knobs
onto one mechanism: at a matched threshold the two routes agree exactly.

Both archives are gated in docs CI by `check_harmonic_scale.py`; see
`docs/05-testing.md` for the rules on changing either.

### SGA-2020 real-data spot check (`benchmarks/sga2020/`)

`cubic_spot_check.py` fits a dozen `benchmark_sample1` cutouts from the local
SGA-2020 benchmark set three ways (bilinear read, cubic read, cubic read with
masked pixels set to NaN so the prefilter fills them) under the `sga_isoster`
campaign settings, and compares them ring by ring and through the campaign's
data residual (image minus rendered model, in noise units). It reads the data
folders only and writes to `outputs/benchmark_sga2020/`. The 2026-10-12 record in
`docs/publication/reference/` is what cleared the cubic default for real data and
decided against filling masked pixels before the prefilter. 1.6.0 reverses that second
decision on grounds of correctness, not residuals: values under the mask must not change a
fit (65535 under a star mask moved a ring by 658 error bars). Re-run on 1.6.0 against
b0d815f, the cubic data residual within 3 px of a mask is better on 4 of 9 galaxies and
worse on 5, by at most 0.155 sigma, and unchanged elsewhere except ESO364-032 (4.649 to
3.756 sigma away from the mask) (`outputs/benchmark_prepaper_fixes/u7/sga_spot_check/`).

Since 1.6.0 the fit itself sets masked pixels to NaN, so the `cubic_nan_masked` arm
no longer tests a different treatment of the mask: it repeats by hand what the fit
already does, and checks that the two agree. The only pixels it still blanks beyond the
fit's own are pixels without coverage that the campaign mask misses (7,535 in IC2535,
none in the other eleven). Re-run on 1.7.0 (2026-12-05), its rings equal plain cubic
to the last bit on all 694 matched rings, and its data residual equals plain cubic's
to three decimals in every region; the cubic read still beats bilinear inside a quarter
of `MAJORAXIS` (median residual 0.845 against 0.894 sigma, 11 of 12 galaxies). Record:
`docs/publication/reference/2026-12-05-session-b-quick-items-1-7-0.md`.

### Controlled three-way timing (`benchmarks/timing/`)

The Part B timing study keeps scientific accuracy and timing eligibility as
separate records. `run_stage2_calibration.py` supplies the shared per-session
measurement path for isoster, photutils and the persistent AutoProf worker.
`frozen_stage3_parameters.json` binds the measured per-arm batch sizes, three
sessions, 25 repetitions and the independent campaign seed block with a
fingerprint checked by `stage3_parameters.py`. Since 2026-12-06 the runner
defaults to the amended plan `frozen_stage3_parameters_v2.json`, which names the
plan it amends and that plan's fingerprint, carries its tool list and the
isoster configuration per tool, and times isoster twice: `isoster` at its
defaults (cubic read) and `isoster_bilinear` (the read of isoster 1.0.0); the
August plan still loads with `--parameters`. `launch_stage4_session_b.sh`
starts a run from a `git archive` export of the scripts. It times the 1.7.0 package
code unless `--package-commit` names another commit, and like the runner it only
starts on the machine that the plan was frozen for.

`run_stage4_campaign.py` is the full-campaign entry point. It performs the idle
preflight, starts fresh monitored session interpreters, records fit-only and
fit-plus-harness time, and writes a new archive without replacing the
established two-way benchmark. A record is timing-eligible only when execution,
coverage and thermal/process conditions pass. Frozen scientific accuracy
verdicts remain descriptive and are never rewritten to make a timing eligible.
AutoProf's fixed-aperture, harmonics-off mean intensity is explicitly
unavailable because AutoProf emits `b0` only when coefficient extraction is
enabled; its median `I` column is not substituted.

## Documentation Policy

The exhausted-campaign AutoProf adapter uses the shared
`isoster_pa_to_autoprof_init` conversion for input astronomical PA; output
profiles are converted back independently. Publication PA-correction runs
use `benchmarks/exhausted/campaigns/run_autoprof_pa_correction.py` to verify
reference-only dependencies before AutoProf, then audit every saved option
and source hash. Existing campaign directories are rejected.

The exploratory Huang2013 publication collector lives in
`benchmarks/exhausted/analysis/publication_huang.py`. It reads immutable
campaign profiles and writes a new external analysis directory, with explicit
recovery joins, regenerated-truth verification and before/after source hashes.
The full corrected selection was measured on 2026-09-12 after the AutoProf
input-PA correction passed its audit. The companion
`benchmarks/exhausted/plotting/publication_huang.py` reads those measurements
and writes a new directory containing six summary figures, descriptive
tables and rule-selected comparison QA. Primary comparisons use matched
finite samples, never replacement arms; atlas reconstructions must reproduce
the measured pixel counts and truth RMS. See
`docs/publication/reference/round1-no-psf/2026-09-12-huang2013-scientific-analysis.md` for
results, immutable product paths and interpretation limits.

- Stable docs live in `docs/` root.
- Publication cross-tool QA separates display coverage from metric support:
  residual maps show all finite model pixels, while the compact four-zone
  table retains common-aperture measurements. Comparison SB limits are driven
  only by finite profile values, without an I=0 guide.
- `benchmarks/exhausted/analysis/harmonic_demo.py` reads immutable Huang2013
  measurements and profiles, verifies original baseline scores, and writes a new
  bounded reconstruction comparison. It reuses the calibrated raw-polar adapter
  and approved individual QA, keeping native models and matched spline on/off
  controls explicitly separate. It does not change fitting or analysis defaults.
- Internal planning and review notes are kept under `docs/agent/`, which is untracked and excluded from the published site; retired dated reports are tracked under `docs/archive/` but also excluded from the site. References to either in these pages are pointers for developers working in a checkout, not links a site reader can follow.
- Use lowercase kebab-case markdown filenames.

### Retained Huang2013 reconstruction products

`benchmarks.exhausted.analysis.huang_final` consumes the accepted two-pixel
`fit_metrics.csv` roster without joining or fitting again. Each input keeps all
17 arms across four reconstruction modes, audits the original-support baseline,
then measures all available models on a separately recorded common intersection.
Unsupported harmonics, failed fits and empty zones remain explicit records.
`huang_final_summary` checks product/source hashes, table values and the retained
roster before creating descriptive, matched-primary and paired-change summaries.
Per-input completion manifests support restart; changed code/input policies require
fresh output directories. Model arrays stay in memory; hashed source profiles,
matched-support FITS and exported display tables reproduce every figure.
