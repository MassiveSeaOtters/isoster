# Method-code consistency audit (isoster 1.6.0)

> Rewritten on 2026-12-04 for isoster 1.6.0 (branch `prepaper-fixes`) from the code;
> replaces the 2026-08 version, which described pre-1.1.0 code.
>
> Evidence brought to the session B records on 2026-12-06 (unit B8): the numbers in the
> notes and in [Evidence status](#evidence-status-of-existing-demonstrations) are those of
> isoster 1.7.0 (package code at git `7f72433`, records
> `docs/publication/reference/2026-12-05-*.md`, and for the three-way timing
> `2026-12-08-three-way-timing-1-7-0.md`), except rows labelled with an older version. The code rows still
> describe 1.6.0. isoster 1.7.0 changes multi-band fits only (`docs/01-user-guide.md`,
> "What changes in 1.7.0"): MB2 and MB10 carry a 1.7.0 note; the other multi-band rows were
> not re-audited against 1.7.0, and 1.7.0 adds the multi-band fields `band_noise_normalization`
> and `band_noise`, so the count of 72 multi-band fields below is the 1.6.0 count.
>
> isoster 1.8.0 (2026-12-26) compiles the whole iteration loop of default rings, the gradient
> rings, the harmonic fit and the spline filter, makes `fix_pa` hold the position angle and
> takes the central regularization's PA change over half a turn. Rows S3, S6, S7, H5, L5,
> T2 and T4 carry a 1.8.0 note; the other code rows were not re-audited against 1.8.0.

Code checked: branch `prepaper-fixes` at `c4f50fd` (version 1.6.0, after work units U1-U5
of `docs/specs/2026-12-04-prepaper-fixes.md`). The rows the U7 review fixes changed (S4,
D2, D3, D5, F3, K1, K2, MB2, MB12; commits `b1524f7..2f40876`) were re-checked against
`2f40876` on 2026-12-04; see [Changes from the U7 review](#changes-from-the-u7-review). Companion note:
`docs/publication/method-section-outline.md`, which refers to the claim IDs below
(S1, H3, ...).

## Scope and standard

The paper's Method section will make statements of the form "isoster does X". This
audit lists those statements by topic and, for each one, gives:

- the **claim**, in one sentence;
- the **code** that implements it (file and function; no line numbers, they change);
- the **tests** that cover it, where a test file is easy to name (under `tests/`);
- a **status** from this fixed set:
  - `implemented, tested`: the code does it and a test checks it;
  - `implemented, caveat`: the code does it, but the paper must add the qualification
    given in the notes under the table;
  - `implemented, no direct test`: the code does it, no test checks this behaviour;
  - `experimental (warns)`: the code does it and emits a `UserWarning` saying it is
    experimental;
  - `not implemented`: the paper must not say isoster does it;
  - `do not claim`: a statement that is false or unsupported, often one that appeared in
    earlier drafts.

The code is the authority. The canonical documents (`docs/01-user-guide.md`,
`02-configuration-reference.md`, `03-algorithm.md`, `04-architecture.md`,
`07-lsb-features.md`, `08-outer-regularization.md`, `10-multiband.md`) were read alongside
it; the places where a document says something the code does not do are listed in
[Documents that disagree with the code](#documents-that-disagree-with-the-code).

Not in scope: a line-by-line check of the long-form technical chapter
(`docs/technical/1.0-overview.md` to `1.6-limitations-roadmap.md`), which replaced the
`docs/publication/draft/section-*.md` files the 2026-08 audit covered. The pre-drafting
review (`docs/archive/review-pre-drafting-2026-12-03.md`, items D2, D3, D6, D7, D9, D12,
D14) lists the chapter's known stale statements; check a passage against this audit
before copying it into the manuscript.

Defaults quoted below are those of `IsosterConfig` (65 fields) and `IsosterConfigMB`
(72 fields), read from `model_fields` on 2026-12-04.

Some sources named below are not tracked by git: `docs/agent/journal/` (the unit records
of U1-U5) and everything under `outputs/`. They exist on the development machine only.
Where a tracked document repeats a number, the tracked one is cited first.

## Summary

- The core estimator is the classical one (Jedrzejewski 1987, as in IRAF `ellipse` and
  photutils): sample a trial ellipse, fit the first and second harmonics, step the
  geometry, repeat. What isoster changes is how the ring is read (a cubic spline by
  default; since 1.8.0 the whole loop of a default ring is one compiled call), what it reports (since 1.6.0 the average
  of the samples that survive clipping, two intensity errors, the usable share of the
  ring, a thin-ring flag), how the harmonics are normalized (a centred gradient on the
  reported ellipse), and the optional safeguards for faint outskirts and flat galaxies.
- Statements in the 2026-08 notes that are now wrong: bilinear as the default read (cubic
  since 1.1.0); `scipy.ndimage.map_coordinates` as "the" sampling engine (it is the
  reference path; the default path is the compiled `ring_iteration`); numba as optional
  (a core dependency since 1.4.1, though the code still runs without it); an SVD solve in
  every fit (the compiled path solves the normal equations); the outer regularization's
  inner reference geometry, pull mode and selector penalty (removed in 1.3.0); "smaller
  anchor radii" retries (a fixed schedule of smaller and larger radii, then probes, then
  the 1.6.0 moment rescue); 62 configuration fields (65 single-band, 72 multi-band); the
  constant term of the harmonic fit as the reported intensity (replaced in 1.6.0); a
  multi-band speed of 1.30-1.52 times one band (a joint fit is now faster than separate
  fits).
- The headline numbers of the evidence files were re-measured on isoster 1.7.0 in
  session B (2026-12-05/06; records `docs/publication/reference/2026-12-05-*.md`), and the
  three-way timing on 2026-12-08 (unit B7). No timing describes 1.8.0. The numbers of work units
  U2-U5 and U7 (listed with their scripts, logs and commits in
  `docs/publication/reference/2026-12-04-prepaper-fixes-evidence.md`) are 1.6.0 values and
  were not re-measured; see [Evidence status](#evidence-status-of-existing-demonstrations).

## 1. Ellipse sampling and ring reads

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| S1 | A trial ring of semi-major axis `a` is read at `N = max(64, int(2πa))` positions, uniform in the polar angle φ by default. | `isoster/sampling.py`: `ring_sample_count`, `extract_isophote_data`; `isoster/numba_kernels.py`: `compute_ellipse_coords`, `_ring_iteration_numba` | `unit/test_sampling.py`, `unit/test_compiled_ring_iteration.py` | implemented, caveat |
| S2 | With `use_eccentric_anomaly=True` the positions are uniform in the eccentric anomaly ψ (`tan φ = (1 − ε) tan ψ`) and every harmonic fit of that ring uses ψ as its angle. | `sampling.py`: `eccentric_anomaly_to_position_angle`, `extract_isophote_data`; `numba_kernels.py`: `_compute_ellipse_coords_numba` | `unit/test_sampling.py`, `unit/test_fitting.py`, `integration/test_isofit_integration.py`, `unit/test_ols_covariance_scaling.py` | implemented, caveat |
| S3 | The image is read with a cubic B-spline by default (since 1.1.0): the image is converted once per fit into spline coefficients (`spline_coefficients`: since 1.8.0 a compiled filter that agrees with SciPy `spline_filter` to rounding; SciPy without numba), after non-finite pixels are filled from their nearest finite neighbour and flagged in the mask; `sampling_interpolation="bilinear"` restores the four-pixel read. | `sampling.py`: `prepare_sampling_image`, `fill_non_finite_pixels`, `mask_non_finite_pixels`; `driver.py`: `fit_image` | `unit/test_sampling_interpolation.py`, `multiband/test_sampling_interpolation_mb.py` | implemented, tested |
| S4 | Masked pixels (1.6.0, U7 fix 6; adopted by the user on 2026-12-05 with the city-block fill): the fit sets every masked pixel to `NaN` at entry, so its value enters no read. The cubic prefilter replaces it, like any non-finite pixel, with the nearest unmasked value (city-block distance) before the spline is built, and a sample is dropped when any pixel of its 2 × 2 bilinear footprint is masked (the same rule in NumPy, the compiled single-band iteration and multi-band). A sample is also dropped when it is outside the image, has a non-finite interpolated value, or (with a variance map) has a variance that is not finite and positive; variance entries under the mask are `NaN`. Up to 1.5.x the mask was looked up at the nearest pixel only and the spline was built over the masked values. | `_shared.py`: `_blank_masked_pixels`; `sampling.py`: `fill_non_finite_pixels`, `_footprint_touches_mask`, `extract_isophote_data`; `numba_kernels.py`: `_ring_iteration_numba`; `multiband/sampling_mb.py` | `unit/test_values_under_mask.py`, `unit/test_variance_map.py`, `unit/test_invalid_variance.py`, `unit/test_input_hardening.py` | implemented, tested |
| S5 | A variance map is always read bilinearly, whatever the image read. | `sampling.py`: `extract_isophote_data`; `numba_kernels.py`: `_ring_iteration_numba` | `unit/test_variance_map.py`, `unit/test_compiled_ring_iteration.py` | implemented, tested |
| S6 | On the default path (mean integrator, no ISOFIT, no regularization) one compiled call per ring runs the whole loop (`ring_loop.ring_loop`, 1.8.0; `_ring_loop_supports`); otherwise, or when it hands a ring back, one compiled call per iteration (`numba_kernels.ring_iteration`; "compiled" = translated to machine code by numba at first use) reads the ring, drops bad samples, sigma-clips, fits the five-term model and returns the residual scatter. It runs when numba can be imported and is not disabled, the ring is sampled in polar angle, the in-loop ISOFIT solve is off, the array read (image or spline coefficients) and the variance map are native float64, and the mask is boolean or absent. Otherwise the reference functions run: `extract_isophote_data` (SciPy `map_coordinates`), `sigma_clip`, `fit_first_and_second_harmonics`. | `fitting.py`: `fit_isophote` (the `compiled_iteration` gate), `_compiled_iteration_supports`; `numba_kernels.py`: `_ring_iteration_numba`, `_interpolate_pixel` | `unit/test_compiled_ring_iteration.py`, `integration/test_numba_validation.py` | implemented, caveat |
| S7 | Eccentric-anomaly sampling (all its rings), the in-loop ISOFIT iterations and the ring of forced photometry use the reference read (`map_coordinates`). Since 1.8.0 the other gradient and harmonic-gradient rings are read and clipped in compiled code (`read_clipped_ring_samples`, or inside `ring_loop`), and each order of the post-hoc harmonics is fitted by the compiled `harmonic_pair_fit`. | `fitting.py`: `compute_gradient`, `_read_clipped_ring`, `compute_harmonic_gradient`, `extract_forced_photometry` | `unit/test_compiled_ring_iteration.py`, `unit/test_two_ring_clipping.py` | implemented, tested |
| S8 | "isoster samples with `scipy.ndimage.map_coordinates`" as a description of the default fit. | — | — | do not claim |

Notes.

- S1: the density rule is implemented exactly; do not call it Nyquist-optimal or
  convergence-tested. Uniform in φ crowds the samples of a flat ring onto its minor axis
  (9 % of the samples on the outer half of the major axis at ε = 0.9, against 66 % in
  eccentric anomaly; edge-on record, `docs/publication/reference/2026-12-04-edge-on-isophotes.md`,
  exp07, measured on 1.5.3 code, sampling unchanged in 1.6.0).
- S2: off by default. ψ runs in the same direction as φ, the opposite sign convention to
  Ciambur (2015, Eq. 4), so that the Jedrzejewski update formulas apply unchanged. Uniform
  in ψ is uniform on the auxiliary circle, not in arc length along the ellipse (see H8 and
  the footnote in section 7).
- S6: the compiled call reproduces `map_coordinates` to about 1e-15 relative and the whole
  fit agrees with the reference path to a median of 1e-13 of the reported errors, not bit
  for bit (`docs/04-architecture.md`, "Compiled ring iteration";
  `docs/publication/reference/2026-12-02-speed-review.md`, isoster 1.4.1). numba is a core
  dependency since 1.4.1 (`pyproject.toml`), but with `NUMBA_DISABLE_JIT=1` or without
  numba the reference path runs (in 1.4.1 it gave the 1.4.0 results bit for bit; later
  releases changed both paths). A fit therefore
  depends, at the rounding level, on whether numba is in use; on rings that have not
  settled the iteration amplifies such differences (`docs/03-algorithm.md`, "Current
  Caveats").

## 2. Harmonic fit and geometry update

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| H1 | Each iteration fits `I(θ) = I0 + A1 sin θ + B1 cos θ + A2 sin 2θ + B2 cos 2θ` to the clipped samples (θ = φ or ψ). Without a variance map this is ordinary least squares (OLS); with one, weighted least squares (WLS) with weights `1/σ²`. | `fitting.py`: `fit_first_and_second_harmonics`; `numba_kernels.py`: `_ring_iteration_numba` | `unit/test_fitting.py`, `unit/test_compiled_ring_iteration.py` | implemented, tested |
| H2 | The compiled path solves the normal equations `(AᵀWA)c = AᵀWy` (W = 1 under OLS). When the fit is close to degenerate (a short arc left by a mask: any term's variance inflated more than `MAX_VARIANCE_INFLATION = 1e4`) or singular, the iteration is redone by the reference functions: `numpy.linalg.lstsq` (SVD-based) under OLS, `numpy.linalg.solve` of the normal equations under WLS. | `numba_kernels.py`: `_ring_iteration_numba`, `MAX_VARIANCE_INFLATION`; `fitting.py`: `fit_isophote`, `fit_first_and_second_harmonics` | `unit/test_compiled_ring_iteration.py` (`test_short_arc_is_handed_back`, `test_fit_singular_to_rounding_is_handed_back`) | implemented, tested |
| H3 | A singular harmonic solve ends the ring with stop code 3; its placeholder zero harmonics never count as converged (1.6.0). | `fitting.py`: `fit_isophote` | `unit/test_input_hardening.py` | implemented, tested |
| H4 | Default update (`geometry_update_mode="largest"`, a coordinate descent): only the parameter tied to the largest of `|A1|, |B1|, |A2|, |B2|` moves (minor-axis centre shift, major-axis centre shift, PA, ellipticity), by the Jedrzejewski (1987) relation between that harmonic, the radial gradient and the parameter. Harmonics of fixed parameters are zeroed before the choice. `"simultaneous"` moves all four every iteration. | `fitting.py`: `fit_isophote` | `unit/test_fitting.py`, `unit/test_config_validation.py`, `integration/test_sersic_accuracy.py`, `integration/test_isofit_integration.py` | implemented, tested |
| H5 | Every step is multiplied by `geometry_damping` (0.7) and, when the gradient has an error, by `min(1, max(0.1, S/N_grad / 3))`; it is then capped at `clip_max_shift` (5 px), `clip_max_pa` (0.5 rad), `clip_max_eps` (0.1). Under `"simultaneous"` the centre shift is capped as a vector at `max(clip_max_shift, 0.05a)`. ε is kept at or below 0.95, a negative ε is reflected (PA + π/2), ε = 0 becomes 0.05, and PA is kept in [0, π). With `fix_pa` nothing is reflected and ε stops at 0 (1.8.0; before, the PA was turned in spite of `fix_pa`). | `ring_loop.py`: `step_geometry`, `step_ellipticity`; `fitting.py`: `fit_isophote` | `unit/test_convergence.py` (damping) | implemented, caveat |
| H6 | A ring converges (stop code 0) when, after at least `minit + 1` iterations (7 by default), `|largest geometry harmonic| < conver × scale × max(rms, sigma_bg)`, with `conver = 0.05`, `rms` the scatter of the samples about the fitted model, and `scale` from `convergence_scaling` (default `"sector_area"`: `max(1, a·Δa·2π/N)`, an approximation of photutils' sector area; also `"sqrt_sma"`, `"none"`). | `fitting.py`: `fit_isophote`; `config.py`: `IsosterConfig.convergence_scaling` | `unit/test_convergence.py`, `unit/test_sigma_bg_floor.py` | implemented, caveat |
| H7 | Optional geometry-stability convergence (`geometry_convergence`, off by default): stop code 0 when the largest of `|Δx0|/a, |Δy0|/a, |Δε|, |ΔPA|/π` stays below `geometry_tolerance` (0.01) for `geometry_stable_iters` (3) iterations after `minit`. Switching on the outer regularization switches it on, also by assignment after construction (1.6.0). | `fitting.py`: `fit_isophote`; `config.py`: `check_config_consistency`, `_set_field_quietly` | `unit/test_convergence.py`, `unit/test_config_validation.py`, `unit/test_input_hardening.py` | implemented, tested |
| H8 | The ring reports its "best" iteration: the one with the smallest largest-geometry-harmonic amplitude (plus the optional central penalty, L5), whatever the stop code. A ring that reaches `maxit` (50) without converging gets stop code 2 with that iteration. | `fitting.py`: `fit_isophote` (`min_amplitude`, `best_geometry`) | `unit/test_convergence.py`, `unit/test_fitting.py` | implemented, tested |
| H9 | In eccentric-anomaly mode the ψ-basis coefficients enter the update directly, with no conversion to φ. This is exact: the Jedrzejewski corrections are derived for an eccentric-anomaly parametrisation of the trial ellipse; the default φ mode feeds them coefficients of another basis (for IRAF/photutils compatibility; the difference vanishes as ε → 0). | `fitting.py`: `fit_isophote`; derivation in `docs/03-algorithm.md`, "Sampling and Angle Spaces" | `unit/test_ols_covariance_scaling.py`, `unit/test_fitting.py` | implemented, tested |

Notes.

- H5: no test checks the caps (`clip_max_*`) directly. The ε ≤ 0.95 cap means a free fit
  never reports an axis ratio below 0.05; `docs/03-algorithm.md`, "Geometry Update
  Mapping", states it since the U6 pass (item 5 of
  [Documents that disagree](#documents-that-disagree-with-the-code)).
- H6: an operational criterion, not a statistical test. The samples of one ring share
  pixels through the interpolation, so `rms` is not the scatter of independent data. The
  iteration counter starts at zero, so isoster runs one iteration more than photutils
  before a ring may converge (photutils tests `i >= minit - 1`).

## 3. Radial gradient

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| G1 | The fit's gradient is one-sided, as in photutils and IRAF: the ring statistic at `a(1 + astep)` (or `a + astep`) minus that at `a`, on the current ellipse, divided by the step; a second baseline at twice the step is taken when the first is poor (gradient not below a third of the previous one and relative error ≥ 0.3); a gradient that still is not below a third of the previous one is replaced by 0.8 times the previous one, with no error. | `fitting.py`: `compute_gradient` | `unit/test_fitting.py`, `unit/test_gradient_error.py`, `unit/test_gradient_reconstruction.py` | implemented, tested |
| G2 | Since 1.6.0 both rings of the gradient are sigma-clipped with the fit's own clip settings. | `fitting.py`: `compute_gradient`, `_read_clipped_ring`; `numba_kernels.py`: `clip_ring_values` | `unit/test_two_ring_clipping.py` | implemented, tested |
| G3 | The ring statistic of the gradient is the unweighted mean (or the median), also with a variance map; its error is `sqrt(Var_c + Var_g)/Δa`, with the variance of the mean from the sample scatter (`s²/N`) without a map and `Σσ²/N²` with one (median: the Gaussian-asymptotic forms). | `_shared.py`: `_ring_statistic_and_variance`; `fitting.py`: `compute_gradient` | `unit/test_gradient_error.py`, `unit/test_ring_statistics.py` | implemented, caveat |
| G4 | Gradient test (outward rings only): a relative error above `maxgerr` (0.5), an undefined error, or a gradient ≥ 0 is an exceedance; the second exceedance ends the ring with stop code −1. A gradient of exactly zero gives −1 at once, inward too. `permissive_geometry=True` skips the test when the error is undefined. | `fitting.py`: `fit_isophote` | `unit/test_convergence.py`, `unit/test_fitting.py`, `integration/test_edge_cases.py` | implemented, tested |
| G5 | Lazy gradient (`use_lazy_gradient=True`, default): measured on the first iteration and reused; measured again after three iterations without improvement, when the cached value has no error, and after a first failed gradient test. | `fitting.py`: `fit_isophote` | `unit/test_review_fixes.py`, `unit/test_harmonic_gradient.py`, `unit/test_ols_covariance_scaling.py` | implemented, caveat |
| G6 | The gradient that normalizes the higher harmonics (`grad_harmonic`, 1.4.0) is a separate, centred difference between rings at `a/(1 + r)` and `a(1 + r)` (`r = astep`, or `astep/a` for linear steps) on the reported ellipse, read, clipped and averaged like the fitted ring, measured once per ring; it counts as measured only when finite and negative. | `fitting.py`: `compute_harmonic_gradient` | `unit/test_harmonic_gradient.py`, `unit/test_harmonic_normalization.py` | implemented, tested |

Notes.

- G3: without a variance map, the error comes from the scatter of the ring's own samples.
  On a trial ring much rounder than a flat galaxy that scatter is the galaxy crossing the
  ring, so the gradient test measures how wrong the trial shape is, not the noise (edge-on
  record, sections 3.1 and 4.5). This is why flat galaxies failed the first ring; 1.6.0
  rescues them (D3) but does not change the test (a noise-based error was declined because
  it changes every fit without a variance map). With a variance map the error is the pixel
  noise; a uniform variance map therefore does not reproduce the fit without one (V3).
- G5: under the lazy gradient the geometry steps, the `maxgerr` test and the geometry
  errors (E1) can use a gradient measured on an earlier iteration's ellipse. The harmonics
  no longer depend on it (G6). The saving in the 1.7.0 timing archive is in T3.

## 4. Reported intensity and uncertainties

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| I1 | The reported `intens` (1.6.0) is the average of the reported iteration's samples that survive clipping: the mean (inverse-variance weighted with a map) or, with `integrator="median"`, the median (`"adaptive"` switches to the median beyond `lsb_sma_threshold`). The constant term of the harmonic fit, reported before 1.6.0, is the debug column `intens_fit_intercept`. On a complete ring the two agree; on a masked, clipped or edge-cut ring the constant term extrapolates over the missing arc. | `fitting.py`: `_ring_average`, `_store_ring_average`, `fit_isophote` | `unit/test_partial_ring_intensity.py` | implemented, tested |
| I2 | `intens_err` keeps the photutils form: `rms/√N` (times `√(π/2)` for the median), with `rms` floored at `sigma_bg`; with a variance map the error of the weighted mean `1/√(Σ 1/σ²)` (the median's own variance under the median integrator). | `fitting.py`: `_ring_average` | `unit/test_partial_ring_intensity.py`, `unit/test_sigma_bg_floor.py`, `unit/test_variance_map.py` | implemented, caveat |
| I3 | `intens_err_with_geometry` (1.6.0) is the error of `intens` at fixed `a` that includes (i) neighbouring samples sharing pixels through the interpolation kernel (bilinear 2×2, or the cardinal cubic spline truncated to the 4×4 taps of the read, mirrored at the image edge) and (ii) the linear response of the average to the geometry refit. It is computed once per ring on the reported iteration; only the fixed-geometry part when nothing is refitted (forced photometry; centre, ε and PA all fixed; LSB-locked rings); `NaN` with fewer than six samples or a singular fit. | `isoster/intensity_error.py`: `intensity_error_with_geometry`, `intensity_error_numpy`; `numba_kernels.py`: `_ring_intensity_error_numba`, `_ring_covariance_sums`; `fitting.py`: `_store_intensity_error_with_geometry` | `unit/test_intensity_error.py` | implemented, caveat |
| I4 | `usable_fraction` (1.6.0) is the number of samples behind `intens` (after masking, the image edge and clipping) over the `max(64, int(2πa))` positions of the full ring; 1.0 or 0.0 for the central pixel. Debug columns `ndata`, `nflag` separate clipping from masking. | `fitting.py`: `fit_isophote`, `extract_forced_photometry`; `driver.py`: `fit_central_pixel` | `unit/test_partial_ring_intensity.py`, `unit/test_stop_code_three.py` | implemented, tested |
| E1 | Geometry errors come from the covariance of the five coefficients (OLS: `(AᵀA)⁻¹` times the residual variance with `N − 5` degrees of freedom, floored at `sigma_bg²`; WLS: `(AᵀWA)⁻¹` unscaled), propagated through the update relations, including the gradient's own error (`use_corrected_errors=True`, default); once per ring, on the reported iteration. | `fitting.py`: `compute_parameter_errors`, `_store_geometry_errors` | `unit/test_ols_covariance_scaling.py`, `unit/test_gradient_error.py`, `unit/test_input_hardening.py` (independent of flux units, 1.6.0) | implemented, caveat |
| E2 | `sigma_bg` (default `None`, i.e. off) floors the per-sample scatter: in the convergence test (H6), in `intens_err` and the geometry errors without a variance map, and in the noise of `intens_err_with_geometry` without a map. With a variance map it acts only in the convergence test. The higher-order harmonic errors are floored only under in-loop ISOFIT (they share the geometry errors' residual variance); the default per-order harmonic errors, post-hoc ISOFIT and forced-photometry harmonics are not floored (`compute_deviations` takes no floor). (1.6.0 rule; before, the convergence floor was `sigma_bg/√N` and rarely acted.) | `fitting.py`: `fit_isophote`, `_ring_average`; `intensity_error.py` | `unit/test_sigma_bg_floor.py` | implemented, tested |

Notes.

- I2: the form is photutils', the `rms` is not: isoster's is the scatter about the fitted
  five-term model, photutils 2.3.0's `Isophote.rms` the scatter about the ring mean. Both
  treat samples as independent and the ellipse as known. Over 200 noise draws of a Sersic
  mock, `intens_err` reads 0.36-0.57 of the actual scatter of `intens` on complete,
  star-masked and edge-cut rings, 0.16-0.26 with a quarter of the image masked and
  0.05-0.08 with half masked (`docs/03-algorithm.md`, "Intensity error with the geometry
  refit"; U4 record `docs/agent/journal/2026-12-04-u4-intensity-error.md`; isoster 1.6.0;
  single-band fits unchanged in 1.7.0). The paper should not use it as a profile error bar.
- I3: on the same mock, reported over actual is 1.02-1.07 on complete, star-masked and
  edge-cut rings, 1.11-1.19 quarter-masked, 1.06-1.12 half-masked, for bilinear and cubic
  reads, mean and median, with and without a variance map; 0.91-1.04 at fixed geometry
  (same sources; isoster 1.6.0; single-band fits unchanged in 1.7.0). It is on by default because it costs 8.6-11.5 %
  of the fit time (same sources). Limits the paper must state: correlated pixel noise
  (resampled coadds) is not modelled and makes the column too small; without a variance
  map, unresolved structure (steep cores, bars, arms) counts as noise and makes it too
  large; under the outer or central regularization the geometry term over-reports (not
  calibrated); rings closer than about 2 px share pixels and their errors are correlated;
  multi-band rows do not have it (MB9).
- E1: the gradient is the fit's one-sided gradient, possibly the lazy one (G5). Errors
  assume independent samples, which interpolated samples are not. PA error is set to zero
  for ε at rounding level. They are too small on the smallest rings (0.56-0.79 of the
  actual scatter at 5.7-7.6 px without a variance map, 0.71-0.97 with one), and the
  harmonic errors more widely (0.50-0.66 at 5.7-7.6 px, mostly 0.73-0.87 at 8.7-53 px,
  without a map); documented with 1.8.0 (user guide, "The harmonic errors are too small").

## 5. Image-level driver

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| D1 | The fit starts at the configured centre or, when none is given, the middle of the pixel grid `((w − 1)/2, (h − 1)/2)` (1.6.0; `w/2` before), with `sma0 = 10`, `ε = 0.2`, `PA = 0`; `maxsma` defaults to `max(h, w)/2`. | `driver.py`: `fit_image`; `multiband/driver_mb.py`: `fit_image_multiband` | `unit/test_central_row.py` | implemented, tested |
| D2 | First ring: if the ring at `sma0` ends with a stop code outside {0, 1, 2}, isoster tries up to `max_retry_first_isophote` (default 3) starts from a fixed schedule of 10 at the same centre (`sma0` times 0.8, 1.3, 0.6, 1.5, 0.5, 0.4, 0.7, 1.1, 1.6, 2.0, with ε reset to 0.05 or the PA rotated in some entries; a fixed ε or PA, `fix_eps` or `fix_pa`, is kept in every entry since U7), then `first_isophote_fail_count − 1` (default 2) probes at the next growth steps from the original start, then the moment rescue (D3). The first acceptable ring becomes the "anchor". If all fail, the fit warns `FIRST_FEW_ISOPHOTE_FAILURE` and returns at most the central pixel. | `driver.py`: `_first_isophote_perturbations`, `fit_image` | `integration/test_first_isophote_retry.py`, `unit/test_edge_on_rescue.py` | implemented, tested |
| D3 | Moment rescue (1.6.0, only when `max_retry_first_isophote > 0` and everything in D2 failed): the first ring is refitted at `sma0`, then `2·sma0` (not beyond `maxsma`), from the ε and PA of the second moments of the bright region around the starting centre (level: 90th percentile on a circle of radius `a`; region 8-connected to the centre in a box of half-size `2a`; masked pixels connect the region and enter by point reflection; ε clipped to [0.05, 0.95]; a fixed ε or PA is kept, since U7). A success sets `first_isophote_moment_rescue` and warns; attempts are logged with `method="second_moments"`. A fit that succeeds earlier is unchanged bit for bit. Multi-band uses the reference band. | `_shared.py`: `_second_moment_shape`, `_first_isophote_moment_rescue`; `driver.py`: `fit_image`; `multiband/driver_mb.py`: `fit_image_multiband` | `unit/test_edge_on_rescue.py` | implemented, tested |
| D4 | Inward growth runs first (when `minsma < sma0` and an anchor exists), down to `max(minsma, 0.5)` px; each ring starts from the last acceptable inward ring (from the last ring under `permissive_geometry`); the gradient test is skipped inward. The order does not change the output. | `driver.py`: `fit_image` | `unit/test_driver.py`, `integration/test_first_isophote_retry.py` | implemented, tested |
| D5 | The `sma = 0` row (when `minsma ≤ 0`) is the pixel nearest the centre of the innermost accepted ring (1.6.0): the innermost ring with stop code 0, 1 or 2, the one the inward growth would seed the next ring from (any ring under `permissive_geometry`); the starting centre with `fix_center` or without an anchor; stop code −1 when that pixel is masked, non-finite or outside the image. | `driver.py`: `fit_central_pixel`, `fit_image` | `unit/test_central_row.py` | implemented, tested |
| D6 | Outward growth runs from the anchor to `maxsma`; each ring starts from the last acceptable ring (the last ring under `permissive_geometry`). Every ring is kept whatever its stop code, and growth does not stop at a failed ring. | `driver.py`: `fit_image` | `unit/test_driver.py`, `integration/test_edge_cases.py` | implemented, tested |
| D7 | The rows are returned in ascending `a`; every row carries `minor_axis_below_one_pixel`; the curve of growth (P1) is attached when requested. | `driver.py`: `fit_image`, `_build_fit_result`; `_shared.py`: `_flag_minor_axis_below_one_pixel` | `unit/test_edge_on_rescue.py`, `unit/test_cog.py` | implemented, tested |
| D8 | "Retries use smaller anchor radii with progressively constrained geometry"; "inward growth supplies the reference geometry of the outer regularization". | — | — | do not claim |

Notes.

- D3 evidence on 1.6.0 (edge-on record, first section; logs in
  `outputs/benchmark_prepaper_fixes/u5/`; isoster 1.6.0, single-band fits unchanged in 1.7.0): 288 synthetic flat galaxies
  (ε 0.6-0.95) without a variance map, first-ring failures 208 → 0 and good fits
  77 → 284; two-band version 165 → 0 and 120 → 285; 240 normal galaxies identical ring for
  ring; 8 real edge-on disks 4 → 0 failures; 20 flat SGA-2020 galaxies 3 → 0. The moment
  estimate is a start, not a measurement (the fit corrects it).
- D6: a ring that fails is still a row of the profile (with the intensity of its best
  iteration, I1); the next ring starts from the last acceptable one. Pipelines filter on
  the stop code (section 6).

## 6. Stop codes

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| C1 | Five stop codes: 0 converged (or a successful forced ring); 1 too many clipped samples; 2 `maxit` reached, best iteration reported; 3 an iteration ran out of usable samples (fewer than 6) or its solve was singular; −1 gradient failure, or an unusable central pixel. Codes 0, 1, 2 seed the next ring. | `fitting.py`: `fit_isophote`, `MIN_RING_SAMPLES`; `driver.py`: `ACCEPTABLE_STOP_CODES`, `fit_central_pixel` | `unit/test_stop_code_three.py`, `unit/test_convergence.py`, `integration/test_edge_cases.py`, `unit/test_central_row.py` | implemented, tested |
| C2 | Stop code 1 compares samples after clipping with samples after masking (`fflag` = 0.5): masked and off-image samples do not count toward it. A heavily masked ring ends with 3, not 1. | `fitting.py`: `fit_isophote`; `numba_kernels.py`: `_ring_iteration_numba` (`n_valid`) | `unit/test_harmonic_gradient.py` (`test_ring_stopped_for_too_many_clipped_samples_...`) | implemented, tested |
| C3 | A code-3 row reports the best earlier iteration (finite `intens`, its own `ndata` ≥ 6 and `usable_fraction`) when there was one, `NaN` otherwise. The code says how the ring ended, not that the reported row is short of samples. | `fitting.py`: `fit_isophote` | `unit/test_stop_code_three.py` | implemented, caveat |
| C4 | LSB-locked rings (L1) still run the outward gradient test, so many of them end with −1; their intensity is still the measured average on the frozen ellipse. | `fitting.py`: `fit_isophote`; `driver.py`: `_build_locked_cfg` | `integration/test_lsb_auto_lock.py` | implemented, caveat |

Notes.

- C3: these rows are poor. On single-band Sersic mocks whose rings run into masks or the
  image edge, 197 code-3 rows with an intensity lie a median 7.4 % from the true
  intensity (converged rows 0.71 %, code-2 rows at similar radii 12.3 %) and a median 238
  error bars away (converged rows 7.0) (`docs/01-user-guide.md`, "What a code-3 row
  reports"; U3 record; isoster 1.6.0; single-band fits unchanged in 1.7.0). The label was kept as a failure code.
- C4: a pipeline that keeps only codes 0-2 drops most locked rings. The paper should say
  which rows its LSB profiles use.

## 7. Higher-order harmonics and eccentric anomaly

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| HH1 | Default (`compute_deviations=True`, orders [3, 4]): after the ring has settled, each order is fitted separately as `c + a_n sin nθ + b_n cos nθ` on the reported iteration's samples (OLS with `N − 3` degrees of freedom, or WLS), and stored divided by `a·|grad_harmonic|` (G6). Stored values are already normalized; nothing normalizes them again. | `fitting.py`: `_compute_posthoc_harmonics`, `compute_deviations` | `unit/test_harmonic_gradient.py`, `unit/test_harmonic_normalization.py`, `unit/test_harmonic_conventions.py`, `unit/test_fitting.py` | implemented, tested |
| HH2 | ISOFIT in-loop (`simultaneous_harmonics=True`, `isofit_mode="in_loop"`, Ciambur 2015): every iteration fits the extended model (five terms plus `sin nθ, cos nθ` for each order); with fewer than `1 + 2(2 + k)` samples, or a singular solve, that iteration falls back to the five-term fit (with a warning for too few samples). Raw amplitudes are divided once by `a·|grad_harmonic|` after the loop; their OLS errors share the residual variance of the full model. | `fitting.py`: `fit_isophote`, `fit_all_harmonics`, `build_isofit_design_matrix`, `evaluate_harmonic_model` | `integration/test_isofit_integration.py`, `unit/test_ols_covariance_scaling.py` | implemented, caveat |
| HH3 | ISOFIT original (`isofit_mode="original"`): five-term fit in the loop; after it, one joint fit of an intercept and all higher orders (not orders 1-2) on the reported samples, only when `compute_deviations=True`. | `fitting.py`: `_compute_posthoc_harmonics`, `fit_higher_harmonics_simultaneous` | `integration/test_isofit_integration.py`, `unit/test_fitting.py` | implemented, caveat |
| HH4 | Zeroing rule (free fit): harmonics are stored only for rings with stop code 0 or 2 whose reported iteration passed the gradient test (relative error ≤ `maxgerr`) and whose `grad_harmonic` is measurable; any other ring stores 0.0 with zero errors. Forced photometry stores `NaN` where it cannot measure and does not apply the `maxgerr` rule. | `fitting.py`: `fit_isophote`, `_zero_harmonics`, `extract_forced_photometry` | `unit/test_harmonic_gradient.py`, `unit/test_forced_photometry_harmonics.py` | implemented, tested |
| HH5 | isoster's `a_n, b_n` equal photutils' or IRAF's on the same image. | — | — | do not claim |
| HH6 | Uniform sampling in ψ gives samples equally spaced in arc length. | — | — | do not claim |
| HH7 | For edge-on systems eccentric-anomaly sampling gives ellipticities closer to the catalogue values; the user guide recommends it there. | option `use_eccentric_anomaly` | `unit/test_sampling.py` | implemented, caveat |

Notes.

- HH1: normalization uses the absolute gradient, `A_n/(a|g|)`. Since `grad_harmonic` must
  be negative for a ring to have harmonics at all, this equals the signed Bender form
  `−A_n/(a g)` on every stored single-band row. The signed form matters only for the
  plot-time normalization of the multi-band raw-storage modes (MB10). The error of `a_n`
  does not include the uncertainty of `grad_harmonic`. The residual bias of the centred
  gradient is below 1 % for logarithmic slopes `−dlnI/dlna` below 3, at most 2.4 % up to 5
  and 15 % low at 12 with `astep = 0.1` (`docs/03-algorithm.md`; record
  `docs/publication/reference/2026-12-02-harmonic-gradient.md`, isoster 1.4.0).
- HH2: the in-loop solve is never compiled (S6), and the outer regularization is skipped
  under it (L4). On the HSC edge case 10140002, with the LSB lock on, the pre-lock centre
  drift is 40.55 px under in-loop ISOFIT against 8.82 px without it
  (`docs/07-lsb-features.md`, section 5.2; isoster 1.7.0, record
  `2026-12-05-session-b-quick-items-1-7-0.md`; on code before 1.3.0 it was 15.23 against
  5.52 px). In-loop ISOFIT costs 1.68 times the locked fit's run time on those six
  galaxies, and 2.10 times the default fit on the timing fixture of the technical chapter
  (§1.4.1).
- HH3: with `compute_deviations=False` an `original` fit stores zeros (stated in the user
  guide). The post-hoc joint fit leaves out orders 1-2, so it is not "the same design as
  the in-loop fit".
- HH5: isoster divides by the centred gradient, photutils and IRAF by the one-sided one;
  isoster's amplitudes are smaller by the factor `|grad_harmonic| / |grad|`, a median of
  1.031 inside 0.1 reference radii and 1.139 to 1.214 between 0.1 and 2 on 200 SGA-2020
  galaxies (isoster 1.7.0, record `2026-12-05-session-b-quick-items-1-7-0.md`, N9). On
  1.4.0, before 1.6.0 clipped both rings of `grad`, it was 1.031 and 1.148 to 1.256
  (record `2026-12-02-harmonic-gradient.md`). There is no fixed conversion factor. Signs
  and significances agree.
- HH6, footnote text for the manuscript (unchanged from the 2026-08 audit, still correct):

  > Ciambur (2015) described eccentric-anomaly sampling as defining equal arc lengths on
  > an ellipse. Strictly, equal increments in eccentric anomaly are equal angular
  > increments on the auxiliary circle, while the physical ellipse arc element is
  > `ds/dψ = sqrt(a² sin²ψ + b² cos²ψ)`. We use "uniform" here in the former,
  > parameter-space sense.

- HH7: on 8 real edge-on disks the median `|ε − catalogue|` at 0.3-0.7 of the catalogue
  radius is 0.096 with the default sampling and 0.025 with eccentric anomaly (edge-on
  record, first section; `docs/01-user-guide.md`, "Very flat (edge-on) galaxies";
  isoster 1.6.0; single-band fits unchanged in 1.7.0). Not the default, because it also changes normal fits.

## 8. Variance maps

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| V1 | A variance map switches every harmonic fit to WLS with weights `1/σ²`; the coefficient covariance is `(AᵀWA)⁻¹` with no residual scaling. | `fitting.py`: `fit_first_and_second_harmonics`, `compute_deviations`, `fit_all_harmonics`; `numba_kernels.py`: `_ring_iteration_numba` | `unit/test_variance_map.py`, `unit/test_compiled_ring_iteration.py`, `unit/test_ols_covariance_scaling.py` | implemented, caveat |
| V2 | Variance entries that are not finite or not positive are marked invalid (on a copy, with a warning) and the samples that touch them are dropped from both the ring statistic and its error. The map must have the image's shape. | `driver.py`: `fit_image`; `sampling.py`: `extract_isophote_data`, `_bilinear_support_is_valid`; `multiband/sampling_mb.py`: `_mark_invalid_variance` | `unit/test_invalid_variance.py`, `unit/test_variance_map.py`, `multiband/test_sampling_mb.py` | implemented, tested |
| V3 | A uniform variance map gives the same fit as no map. | — | — | do not claim |

Notes.

- V1: `(AᵀWA)⁻¹` is a covariance only when the variances are calibrated and the samples
  independent; interpolated samples share pixels, which is what I3 corrects for the
  intensity. The geometry and harmonic errors have no such correction.
- V3: with a map the gradient error comes from the variances, without one from the
  sample scatter; that error drives the step damping (H5) and the gradient test (G4), so
  the geometry differs (review item D4: ε differs by 0.0543 at `a` = 74 on the reviewer's
  test, on 1.5.3).

## 9. Low-surface-brightness features

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| L1 | Automatic LSB lock (`lsb_auto_lock`, off by default): on outward rings, a ring is a trigger when its stop code is −1, its gradient is ≥ 0, or its relative gradient error exceeds `lsb_auto_lock_maxgerr` (0.3). After `lsb_auto_lock_debounce` (2) consecutive triggers the centre, ε and PA are frozen at the ring before the streak, the integrator becomes `lsb_auto_lock_integrator` (median), and the remaining outward rings start from that ring. It needs the debug columns (switched on internally), conflicts with any `fix_*` (error), and is ignored in forced photometry (warning). | `driver.py`: `_is_lsb_isophote`, `_build_locked_cfg`, `_mark_lsb_lock_state`, `fit_image` | `integration/test_lsb_auto_lock.py`, `multiband/test_fixed_shape_mb.py`, `multiband/test_driver_mb.py` | implemented, caveat |
| L2 | Outer regularization (`use_outer_center_regularization`, off by default; rule of 1.3.0): on each outward ring every step of centre, ε and PA is multiplied by `1/(1 + λ s²)`, where `s` is the 1σ uncertainty of that parameter on the ring (step per unit harmonic amplitude times `σ_amp`, the root mean square of the four geometry-harmonic standard errors) divided by its tolerance (`outer_reg_tolerance`: centre 0.05·a, ε 0.05, PA 0.1 rad), and `λ = outer_reg_strength` (3.0), optionally ramped up with a logistic function of `a` (`outer_reg_sma_onset`, width 0.4 × onset by default). Applied before the step caps; never inward; independent of the image's flux units. | `fitting.py`: `fit_isophote`; `_shared.py`: `_tikhonov_alpha`; `config.py` | `integration/test_outer_center_regularization.py`, `unit/test_regularization_scale_free.py`, `unit/test_config_validation.py` | implemented, caveat |
| L3 | The outer regularization pulls outer rings toward a flux-weighted inner reference geometry, has a pull mode, per-axis weights, or a penalty in the choice of the reported iteration. | removed in 1.3.0; `config.py`: `_REMOVED_OPTIONS` rejects `outer_reg_mode`, `outer_reg_ref_sma_factor`, `outer_reg_weights` with an explanatory error | `unit/test_regularization_scale_free.py` | do not claim |
| L4 | Under `simultaneous_harmonics=True` the outer regularization is skipped (configuration warning). | `fitting.py`: `fit_isophote`; `config.py`: `check_config_consistency` | `integration/test_outer_center_regularization.py` | implemented, tested |
| L5 | Central regularization (`use_central_regularization`, off by default): when choosing the reported iteration, a penalty `λ_c(a)·Σ w_p Δp²` for change from the previous ring is added in units of `σ_amp` (the PA change taken over half a turn since 1.8.0), with `λ_c(a) = central_reg_strength · exp(−(a/central_reg_sma_threshold)²)`. | `fitting.py`: `compute_central_regularization_penalty`, `fit_isophote` | `unit/test_regularization_scale_free.py` | implemented, tested |
| L6 | Optional one-way switch from cubic to bilinear reads on the way out after two consecutive noise-dominated rings (`sampling_cubic_min_snr`, `sampling_cubic_max_relative_rms`, both 0 = off by default); the switch radius is saved and honoured by forced photometry. Fixed fallback radii `sampling_cubic_min_sma`, `sampling_cubic_max_sma` (0 = off). | `driver.py`: `_ring_is_noise_dominated`, `fit_image`, `_fit_image_template_forced`; `fitting.py`: `fit_isophote` | `unit/test_sampling_interpolation.py` | implemented, tested |

Notes.

- L1: intended for cD and massive ellipticals; on barred and spiral galaxies the lock
  can fire inside the disc (`docs/10-multiband.md`, limitation 2). Locked rings often
  carry stop code −1 (C4). Evidence on six HSC edge cases (`docs/07-lsb-features.md`,
  section 5.2; isoster 1.7.0, record `2026-12-05-session-b-quick-items-1-7-0.md`): inside
  the lock radius the locked fit's rings equal the free fit's bit for bit, so the lock
  changes nothing before it fires; with the lock the fit takes 0.89 of the free fit's run
  time. The table from code before 1.3.0 that it replaces had no archived printout.
- L2: switching it on also switches on `geometry_convergence` (H7), because damped steps
  rarely bring the harmonic below the convergence threshold. Evidence:
  `docs/08-outer-regularization.md`, section 6, re-measured on isoster 1.7.0 (record
  `2026-12-05-outer-regularization-1-7-0.md`, session B unit B4; rows of the rules removed
  in 1.3.0 kept as history at `31f5f82`). At the default strength the faint-zone ε and PA
  errors fall to 0.64 and 0.56 of the free fit's on the Huang2013 mocks (noise x5), while
  the noise-zone intensity error grows (1.07); on 200 SGA-2020 galaxies the outer wander
  falls by a third or more in ε and PA but by only a fifth in the centre (4.66 against
  5.76 px). On nine HSC edge cases the median centre drift is 15.55 px against 17.82 px
  for the free fit, and larger than the free fit's on six of the nine. Describe the effect
  as stabilization of the outer ε and PA, not as a cure for centre drift and not as
  unbiased halo photometry: no planted-halo measurement exists. Multi-band use of the 1.3.0 rule is not benchmarked
  (`docs/10-multiband.md`, limitation 1).

## 10. Forced photometry

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| F1 | Given a template (results dict, list of rows, FITS or ASDF file), each ring is read at the template's geometry with the same read kernel as a free fit, including the template's cubic-to-bilinear switch radius; nothing is refitted. | `driver.py`: `_resolve_template`, `_fit_image_template_forced`; `fitting.py`: `extract_forced_photometry` | `integration/test_template_forced.py` | implemented, tested |
| F2 | Each forced ring reports the same clipped-sample average as a free fit (`_ring_average`; 1.6.0: the median under the median integrator also with a map). Fewer than 6 samples after clipping: stop code 3, `valid=False`, the statistic still reported, harmonics `NaN`; one sample: `intens_err = NaN`. | `fitting.py`: `extract_forced_photometry`, `_ring_average` | `unit/test_input_hardening.py`, `unit/test_partial_ring_intensity.py` | implemented, tested |
| F3 | Forced mode treats `integrator="adaptive"` as the mean (warning), clips with `sclip_low`/`sclip_high` like a free fit (since U7; ignored before), does not test `fflag`, and ignores the LSB lock, the outer regularization and `simultaneous_harmonics` (warnings). Harmonics are measured per order with `grad_harmonic`, `NaN` where unmeasurable. `intens_err_with_geometry` is the fixed-geometry part. | `driver.py`: `fit_image`, `_fit_image_template_forced`; `fitting.py`: `extract_forced_photometry` | `unit/test_forced_photometry_harmonics.py`, `unit/test_input_hardening.py` | implemented, tested |

## 11. Curve of growth and model rendering

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| P1 | Curve of growth (`compute_cog`, off by default): cumulative sum of ring intensity (mean of the two bounding rings; the first ring's own) times the area each ring adds beyond the largest ellipse inside it. A ring without a finite intensity inside the last measured ring takes the intensity interpolated in `a` (flat inside the first measured ring) and is flagged `flag_cog_interpolated` (1.6.0); rows beyond the last measured ring are `NaN`. `flag_cross` marks rings that do not enclose the previous one. | `cog.py`: `compute_cog`, `fill_unmeasured_intensities`, `detect_crossing`, `add_cog_to_isophotes` | `unit/test_cog.py`, `unit/test_input_hardening.py`, `multiband/test_input_hardening_mb.py` | implemented, caveat |
| P2 | The 2-D model is a separate reconstruction, not part of the fit: each pixel's elliptical radius is solved in the geometry interpolated between rings (fixed-point steps, bisection where they do not settle; `radius_tolerance` 1e-4 px), intensity is interpolated linearly (default) or log-linearly in `a`, harmonics are drawn only where their amplitude signal-to-noise is at least `harmonic_min_snr` (2), and a ring whose summed amplitudes reach 1 is drawn without harmonics. Rows are not filtered by stop code. | `model.py`: `build_isoster_model` | `unit/test_model.py`, `unit/test_planted_harmonic_renderer.py` | implemented, tested |

Notes.

- P1: every row enters, whatever its stop code, including the best-iteration intensity of
  −1 and 3 rows. The paper's curve-of-growth figures should say so or filter first.
- P2: the round-2 headline numbers use the log-linear, harmonics-on render, not the
  function's default (`interp_kind="linear"`).

## 12. Multi-band

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| MB1 | The joint free fit solves, per iteration, one least-squares system with B per-band intercepts and four shared geometry columns: `(B·N) × (B + 4)` under shared validity. | `multiband/fitting_mb.py`: `fit_first_and_second_harmonics_joint`, `fit_isophote_mb`; `multiband/numba_kernels_mb.py`: `build_joint_design_matrix`, `_joint_ring_iteration_numba` | `multiband/test_fitting_mb.py`, `multiband/test_driver_mb.py` | implemented, tested |
| MB2 | Default `geometry_parameterized_solve=True`: each band's shared columns are scaled by that band's gradient from the previous iteration, so the shared parameters are geometry steps and a band's effective weight is `w_b·g_b²/σ_b²`; since U7 the first iteration does too, with each band's gradient measured on the ring's starting ellipse before the loop (it used the amplitude form, in raw flux units shared by all bands, which on a clipped ring leaked a bright band's harmonics into a faint band's intensity whenever that iteration was the reported one). With the amplitude form chosen, a warning is raised when band intensities at the anchor differ by more than 30 (1.6.0; since 1.7.0, with `band_noise_normalization` on, the intensities are in each band's noise units, so the warning compares signal-to-noise). | `fitting_mb.py`: `fit_first_and_second_harmonics_geometry`, `_geometry_row_scaling`; `driver_mb.py`: `_warn_amplitude_solve_flux_ratio` | `multiband/test_geometry_parameterised_solve.py`, `multiband/test_unit_invariance_mb.py`, `multiband/test_wls_truth_recovery_mb.py`, `multiband/test_fixed_shape_mb.py` | implemented, tested |
| MB3 | The default configuration (shared validity, joint intercepts, geometry-parameterised solve, `independent` higher harmonics, OLS or WLS) is supported; `loose_validity=True` (each band keeps its own good samples) is supported, non-default, and does not warn. | `multiband/config_mb.py`: `IsosterConfigMB` | `multiband/test_config_mb.py`, `multiband/test_driver_mb.py`, `multiband/test_forced_loose_validity_mb.py` | implemented, caveat |
| MB4 | `multiband_higher_harmonics` in `{simultaneous_in_loop, simultaneous_original}`. | `config_mb.py` (warning) | `multiband/test_higher_harmonics.py` | experimental (warns) |
| MB5 | Each band's reported intensity in the default (coupled) mode is its joint intercept; with `fit_per_band_intens_jointly=False` each band reports its own ring statistic. | `fitting_mb.py`: `fit_isophote_mb`, `_best_iteration_row` | `multiband/test_intercept_error_mb.py`, `multiband/test_fitting_mb.py` | implemented, caveat |
| MB6 | With centre, ε and PA all fixed (also the LSB-locked rings), each band reports what a single-band fit of that band reports on the same ellipse: its own clipping, `_ring_average`, scatter, `n_valid_<b>`, `usable_fraction_<b>` (1.6.0). | `fitting_mb.py`: `_fixed_shape_band_averages` | `multiband/test_fixed_shape_mb.py` | implemented, tested |
| MB7 | Error model (1.6.0): every joint mode reports the sandwich covariance of its own solve, `(AᵀWA)⁻¹ AᵀW S WA (AᵀWA)⁻¹`, with `S` the pixel variance or, without a map, each band's own noise (scatter about the band's own harmonic fit, floored at `sigma_bg²`). The errors do not change when all band weights are scaled; for B = 1 `intens_err` equals single-band. One compiled call per ring. | `fitting_mb.py`: `_joint_coefficient_covariance`, `_joint_coefficient_covariance_numpy`, `_band_noise_variance`, `_compute_parameter_errors_from_joint`; `numba_kernels_mb.py`: `_joint_error_covariance_numba` | `multiband/test_error_model_mb.py`, `multiband/test_b1_parity_harness.py`, `multiband/test_residual_variance_mb.py`, `multiband/test_intercept_error_mb.py` | implemented, tested |
| MB8 | The geometry step uses a gradient pooled over the bands in the solve (bands dropped by loose validity excluded, 1.6.0); harmonics use each band's own centred gradient `grad_harmonic_<b>` (1.5.0). | `fitting_mb.py`: `compute_joint_gradient`, `joint_gradient_pooling_weights`, `compute_harmonic_gradient_mb` | `multiband/test_joint_gradient_weighting.py`, `multiband/test_harmonic_gradient_mb.py`, `multiband/test_gradient_error_mb.py` | implemented, tested |
| MB9 | Multi-band rows carry `intens_err_with_geometry_<b>`. | — (`docs/10-multiband.md`, limitation 15) | — | not implemented |
| MB10 | Harmonic storage by mode: `independent` stored normalized per band (as single-band); `shared` stored raw and band-distinct (one dimensionless shape written back into each band's units); `simultaneous_*` stored raw (a shared residual; 1.6.0: identical across bands; since 1.7.0 fitted in each band's noise units and stored as that amplitude times each band's noise scale, so band-distinct, identical only with `band_noise_normalization=False`). `result["harmonics_shared"]` says which; since 1.6.0 it is saved in FITS `META` and ASDF and read back; forced photometry sets it False. | `fitting_mb.py`: `_attach_per_band_harmonics`, `_attach_shared_higher_harmonics`, `_attach_simultaneous_higher_harmonics_from_coeffs`; `driver_mb.py`; `utils_mb.py`: `_stored_harmonics_shared` | `multiband/test_higher_harmonics.py`, `multiband/test_plotting_mb.py`, `multiband/test_input_hardening_mb.py`, `multiband/test_utils_mb.py` | implemented, caveat |
| MB11 | A one-band call delegates to `fit_image` (with a warning). | `driver_mb.py`: `_delegate_single_band` | `multiband/test_b1_parity_harness.py`, `multiband/test_driver_mb.py` | implemented, tested |
| MB12 | Forced multi-band photometry reads every band at the template geometry and reduces each with `_ring_average`; iteration-only features are ignored with a warning. Since U7 a band needs 6 usable samples on a ring, as in single-band: when every band falls short the row has stop code 3 and `valid=False` (statistics still reported, harmonics `NaN`); when only some do (loose validity) those bands are `NaN` on that ring and the others are measured. | `fitting_mb.py`: `extract_forced_photometry_mb`; `driver_mb.py`: `_fit_image_template_forced_mb` | `multiband/test_forced_loose_validity_mb.py`, `multiband/test_driver_mb.py` | implemented, tested |
| MB13 | Multi-band fits handle PSF differences between bands, or a mix of bands with and without variance maps. | — (inputs must be PSF-matched; variance maps all or none) | — | not implemented |

Notes.

- MB3: the CLI arguments and the Schema-1 output layout may still change
  (`docs/10-multiband.md`, "Status"). Real five-band data validation is deferred: the
  asteris cutouts are not on the development machine.
- MB5: on a partial ring the joint intercept is the constant term of the joint fit, so
  default multi-band and single-band (I1) report different quantities there (decision 1
  of the prepaper spec kept the intercept). State it.
- MB7: calibration, joint ratio over the single-band ratio of each band (thirty noise
  draws per case, one ring): noise contrast 0.05 against 2.0 (OLS), `intens_g`
  28.726 → 1.000, `intens_r` 0.727 → 1.000, `eps` 0.805 → 1.020; loose validity
  0.000 → 1.000; star masks with `per_band_count` `eps` 8.382 → 1.030
  (`docs/10-multiband.md`, "Error model (1.6.0)"; U2 record; isoster 1.6.0; not re-measured
  on 1.7.0, which changed the weighting of the bands).
  Like single-band `intens_err`, `intens_err_<b>` ignores shared pixels and the geometry
  refit: 0.52-0.88 of the actual scatter in the reviewer's fits with correct variance
  maps, as the reviewer reported it (no archived log; `docs/10-multiband.md`, limitation 15). The missing geometry term is worst for a
  quiet band fitted without variance maps next to a noisy one: the shared geometry follows
  the noisy band, and in the U7 test band g scattered 17 times more than when fitted alone
  while its reported error was 32 times too small (same limitation, table; isoster 1.6.0).
  With each band's variance map band g scattered as when fitted alone.
- MB10: the "every band normalizes back to one value" check of `shared` mode is exact
  only with `debug=True` (`grad_harmonic_<b>` stored); otherwise the plot falls back to a
  finite difference of `intens_<b>` (review item D6). Do not describe `shared` and
  `simultaneous_*` as the same thing.

## 13. Configuration and input checks

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| K1 | Configurations are Pydantic models (65 single-band, 74 multi-band fields since 1.7.0) that reject unknown fields and validate every assignment (1.6.0), and are validated once more when a fit starts (`config.revalidate_config`, U7), so a copy made with `model_copy(update=...)`, which skips validation, is checked too; options removed in 1.3.0 are rejected with an explanation; harmonic orders must be ≥ 3 and unique; `x0`, `y0`, `eps`, `pa`, `minsma`, `maxsma` must be finite; `integrator="adaptive"` needs `lsb_sma_threshold`. | `config.py`: `IsosterConfig`, `check_config_consistency`, `_reject_removed_options`, `_check_unique_harmonic_orders`; `multiband/config_mb.py`: `IsosterConfigMB` | `unit/test_config_validation.py`, `unit/test_input_hardening.py`, `multiband/test_config_mb.py` | implemented, tested |
| K2 | Inputs are prepared once at entry: array-likes become arrays; anything but a 2-D image is refused; integer images become float64 (float32/float64 kept); a boolean image is refused (`TypeError`, since U7: it is almost certainly a mask); ±inf pixels become NaN on a copy; a masked array's mask joins the mask; a mask of the wrong shape is refused; any non-zero mask value (NaN included) is bad. Inputs are never modified in place. | `_shared.py`: `_prepare_input_image`, `_prepare_input_mask`; `driver.py`: `fit_image`; `driver_mb.py`: `_prepare_band_images`, `_prepare_band_masks` | `unit/test_input_hardening.py`, `multiband/test_input_hardening_mb.py` | implemented, tested |
| K3 | The configuration object is immutable. | — (`validate_assignment=True`, not frozen) | — | do not claim |

## 14. Outputs and I/O

| ID | Claim | Code | Tests | Status |
|---|---|---|---|---|
| O1 | FITS output has four HDUs: empty Primary, `ISOPHOTES` (one row per ring), `CONFIG` (`PARAM`/`VALUE` JSON rows), `META` (the other top-level result keys: retry log, rescue flag, lock state, switch radius). ASDF (optional `asdf` extra) holds the same content; the Astropy table is an in-memory conversion. | `utils.py`: `isophote_results_to_fits`, `isophote_results_from_fits`, `isophote_results_to_asdf`, `isophote_results_from_asdf`, `isophote_results_to_astropy_tables`; `_shared.py`: `_build_config_hdu`, `_build_meta_hdu` | `unit/test_io.py`, `integration/test_template_forced.py`, `integration/test_lsb_auto_lock.py`, `multiband/test_utils_mb.py` | implemented, tested |
| O2 | New per-row fields in 1.6.0: `intens_err_with_geometry`, `usable_fraction` (`usable_fraction_<b>`), `minor_axis_below_one_pixel` (one shared column in multi-band), `flag_cog_interpolated`; debug `intens_fit_intercept`, `intens_err_fixed_geometry`; top-level `first_isophote_moment_rescue`. | `fitting.py`, `driver.py`, `cog.py`, `_shared.py`, `fitting_mb.py` | `unit/test_partial_ring_intensity.py`, `unit/test_intensity_error.py`, `unit/test_edge_on_rescue.py`, `unit/test_input_hardening.py` | implemented, tested |
| O3 | `minor_axis_below_one_pixel` is set where `a(1 − ε) < 1` px (always on the central pixel); it is a flag only, nothing reads it back. | `_shared.py`: `_flag_minor_axis_below_one_pixel` | `unit/test_edge_on_rescue.py` | implemented, tested |
| O4 | A saved result file alone reproduces a fit. | — (needs the image, mask, variance map, software version and environment) | — | do not claim |

Notes.

- O3: on exponential disks fitted from the truth with polar-angle sampling, ε is low by
  0.210-0.258 where the true minor axis is below 0.5 px and by 0.014-0.042 at 0.5-1 px
  (`docs/03-algorithm.md`, "Thin rings"; edge-on record, first section; isoster 1.6.0;
  single-band fits unchanged in 1.7.0). Synthetic disks, not real edge-ons.

## 15. Speed

| ID | Claim | Code | Evidence | Status |
|---|---|---|---|---|
| T1 | isoster runs tens of times faster than photutils.isophote on a synthetic Sersic grid. | whole fit | `benchmarks/performance/reference_speedup.json` | implemented, caveat |
| T2 | Most of the per-ring cost is the ring read and the small fit, which run as one compiled call per iteration; this halved the bare default fit from 1.4.0 to 1.4.1. (1.8.0 compiles the whole loop of a default ring; do not quote the cost split as current.) | `numba_kernels.py`: `ring_iteration`; `ring_loop.py`: `ring_loop` | `docs/publication/reference/2026-12-02-speed-review.md` | implemented, caveat |
| T3 | The lazy gradient cuts the number of gradient evaluations several-fold for an unchanged iteration count. | `fitting.py`: `fit_isophote` | `benchmarks/draft_timings/reference_timings.json` | implemented, caveat |
| T4 | A joint multi-band fit is faster than fitting the bands one after the other (0.59 and 0.45 on 1.7.0; roughly 0.6 to 0.9 on 1.8.0, which sped single-band fits up more). | `numba_kernels_mb.py`: `joint_ring_iteration`; `ring_loop_mb.py`: `joint_ring_loop` | `docs/publication/reference/2026-12-03-multiband-speed*.md` | implemented, caveat |
| T5 | A fixed numba speed-up factor, a compile-time cost, or "half the speed without numba". | — | no controlled measurement | do not claim |
| T6 | Run time independent of the image size. | — (cost is linear in samples per ring × iterations × rings, plus a one-time spline prefilter proportional to the image area for cubic reads) | — | do not claim |

Notes.

- T1, the archived photutils sweep (measured with isoster 1.7.0 on 2026-12-05, package
  code at git `7f72433`, Mac Studio M1 Ultra, model Mac13,2; protocol below): **median 58x**
  (IQR 45--77x, slowest 31x) over the **237 of 243** configurations photutils
  could fit, all of which passed the script's accuracy criteria; isoster fitted all 243.
  Each configuration is fitted 5 times by each tool, after one untimed warm-up fit of each,
  with the tool that runs first alternating by configuration and by round; the ratio is that
  of the median times, and the quartiles spread across grid configurations (between rounds
  the ratio of one configuration varied by a median 9 %, max minus min over median).
  isoster ran at its package defaults apart from the start and the radius grid, so errors
  and harmonics were computed; photutils had the same start, grid and clipping. The 6
  excluded configurations are systematic, not random: n = 1, ε = 0, PA = π/4 at both noisy levels, across all three
  sizes. A circular source has no defined position angle, and photutils raises there; the
  archive lists them. Record `docs/publication/reference/2026-12-05-speed-vs-photutils-1-7-0.md`;
  it supersedes the isoster 1.1.0 single-timing sweep (median 40x, archive at git
  `bd3443d`). The other photutils speed figure, 100 to 137 times slower per fit in the
  round-2 combined record, is an isoster 1.0.0 number (campaigns of 2026-10-10/11, eight
  galaxies in parallel) and is labelled so there; it was not re-measured, because the
  1.7.0 re-fit of the round-2 mocks (B5) ran on a shared machine. Quote it only as an
  isoster 1.0.0 figure, or not at all.
- T1, the three-way timing, re-measured on isoster 1.7.0 (session B unit B7, campaign of
  2026-12-08 on the shared Apple M1 Ultra, 1-minute load 3.89-8.31 for 5-95 % of the run;
  record `docs/publication/reference/2026-12-08-three-way-timing-1-7-0.md`): median ratios
  57.56 (photutils/isoster) and 78.76 (AutoProf/isoster) for the full fit, 3.66 and 38.69 for
  the fixed rings, with isoster's default (cubic) read; 76.82, 122.18, 19.06 and 221.91 with
  its bilinear read. The fixed-ring numbers fell because the default read pays a per-call cost
  that grows with the image (unprofiled); by the user's decision of 2026-12-09 the paper quotes
  only the full fit (`docs/publication/latex/sections/timing-benchmark.tex`), and the fixed-ring
  numbers stay in the record.
  The isoster 1.0.0 values (37.3, 63.0, 29.9, 341.2; August 2026) stay in
  `docs/publication/three-way-timing-benchmark-reference.md` as history.
- T2: 1.4.1/1.4.0 run time, median of the per-galaxy ratios on 40 SGA-2020 cutouts, 0.51
  (smallest 0.42, largest 0.82) without a variance map and 0.54 (0.42, 0.63) with one
  (speed-review record, isoster 1.4.1, 2026-12-02, Apple M1 Ultra). Current as a 1.4.1
  against 1.4.0 comparison; absolute times change with every later version. 1.6.0 added
  `intens_err_with_geometry` (+8.6 to +11.5 %, I3) and the two-ring clip (G2); U7's
  masked-pixel handling (S4) adds 15 % to masked single-band fits with the cubic read,
  5 % with bilinear reads and 24 % to two-band SGA fits
  (`outputs/benchmark_prepaper_fixes/u7/timing_taxicab_summary.out`; isoster 1.6.0). Not
  re-measured in session B (a comparison of two versions); absolute times of the 1.7.0
  default fit are in the technical-chapter archive (T3).
- T3: 61 gradient evaluations against 423 for the classical path on the reference fit,
  for 424 against 423 iterations; wall-time saving median 24 % (IQR 23.3-24.9 %) over
  eighteen sessions; archive `reference_timings.json` re-made with isoster 1.7.0 on
  2026-12-05 (package code at git `7f72433`; record
  `2026-12-05-technical-chapter-timings-1-7-0.md`, session B unit B1), quoted in
  `docs/technical/1.3-why-fast.md` and checked by `check_draft_numbers.py`. The isoster
  1.1.0 archive (`a8063d7`) gave a 21 % saving. The sample undercount of
  `run_draft_timings.py` (review item N6) was fixed before the re-archive (`e4cc420`);
  `docs/03-algorithm.md` points to the chapter.
- T4: on isoster 1.7.0 a joint fit takes 0.59 of the time of separate single-band fits
  for g + r and 0.45 for g + r + z (40 SGA-2020 demo galaxies, variance maps on, fastest
  of three runs; 0.58 and 0.45 with `band_noise_normalization=False`; record
  `2026-12-05-session-b-quick-items-1-7-0.md`, N7). Timed side by side with the released
  1.5.2, both fits take 1.21 to 1.25 times their 1.5.2 time, from the changes between
  1.5.2 and 1.6.0 (not traced to one change). History: 0.76 for g + r before 1.5.1's
  review-fix commits, 0.78 for the released 1.5.1, 0.59 (g + r) and 0.49 (g + r + z) in
  1.5.2; under loose validity the 40 g + r SGA fits went from 4.810 to 1.936 s in 1.5.3
  (records `2026-12-03-multiband-speed.md`, `-part-2.md`, `-part-3.md`). On 1.6.0 the
  per-ring error step, compiled in U2b, took the 40 g + r fits from 1.67 s to 1.69 s
  (`docs/10-multiband.md`, "Error model (1.6.0)"), and U7's first-iteration gradient (MB2)
  cost 1.6 % without variance maps and 10.2 % with them on a 57-ring two-band fit
  (`docs/10-multiband.md`, "Geometry-parameterised solve"). The B = 5 figure of about
  twice one band is historical (asteris, May 2026, not reproducible here).
- T5: until the U6 pass `pyproject.toml` said the fit runs "at half the speed" without
  numba and `docs/01-user-guide.md` said "at the 1.4.0 speed"; both then said only "more
  slowly". Since session B (unit B1) there is one controlled measurement, on the compact
  timing fixture of the technical chapter (isoster 1.7.0, §1.6.5): the NumPy fallback is
  3.58 times slower per fit in steady state, compiling the kernels into an empty cache
  costs 6.73 s, and the break-even is about 118 fits per process. The user guide quotes the
  3.58 with its fixture. It is one fixture's value, not a fixed factor (the earlier noisy
  measurement on 1.5.3 gave about 2.5). None of the three values has been re-measured on
  1.8.0, which compiles more code and is faster with it.

## Changes from the U7 review

The independent review of the frozen 1.6.0 export (U7, 2026-12-04) led to these code
changes after this audit was first written; the rows above now describe them.

| Change | Rows | Commit |
|---|---|---|
| First-ring retries and the moment rescue keep a fixed ε or PA | D2, D3 | `b1524f7` |
| The configuration is validated again when a fit starts (`model_copy(update=...)` no longer bypasses the checks) | K1 | `cab292c` |
| Single-band forced photometry clips with `sclip_low` / `sclip_high` | F3 | `4d81556` |
| Multi-band forced photometry: 6 usable samples per band and ring, as in single-band | MB12 | `8c05e8a` |
| Small items: empty YAML with a CLI override, a saved configuration that no longer validates warns, a boolean image is refused, forced `nflag`, multi-band central-row aperture columns, one-band median lock | K2 and others | `a7437ca` |
| Values under the mask enter no read (NaN at entry, nearest-unmasked prefilter fill, 2 × 2 footprint rule); adopted 2026-12-05, city-block fill | S4 | `6b99f99`, `7d751f6`, `56aef89`, `2f40876`, `ac83ad4` |
| Multi-band iteration 0 solves in geometry steps | MB2 | `c2c8856` |

The review's other findings changed documents only (numba agreement, S6 and
`docs/03-algorithm.md`, "Current Caveats"; the limits of `intens_err_with_geometry`, I3;
the quiet band of MB7; what the moment rescue fits, D3).

## Evidence status of existing demonstrations

"Session B" = re-measured on isoster 1.7.0 (package code at git `7f72433`) in session B,
2026-12-05/06 (spec `docs/specs/2026-12-05-session-b-evidence.md`); the column names the
unit, whose record is in `docs/publication/reference/2026-12-05-*.md`. A number marked
"Pending" or "Not re-measured" may be quoted only with its version.

| Topic | Source | isoster version, date | What it supports | Session B |
|---|---|---|---|---|
| Speed vs photutils | `benchmarks/performance/reference_speedup.json` (guarded by `check_speedup_claims.py`) | 1.7.0 (`7f72433`), 2026-12-05 | Order of magnitude of the ratio on synthetic Sersic images | Done (B3, controlled protocol) |
| Three-way timing | `docs/publication/reference/2026-12-08-three-way-timing-1-7-0.md` | 1.7.0, 2026-12-08 | Ratios against photutils and AutoProf under one protocol | Done (B7, shared machine). The 1.0.0 campaign (`three-way-timing-benchmark-reference.md`) is history |
| Technical-chapter timings, lazy gradient | `benchmarks/draft_timings/reference_timings.json` (guarded by `check_draft_numbers.py`) | 1.7.0 (`7f72433`), 2026-12-05 | Evaluation counts; timing protocol | Done (B1; sample count fixed first). Supersedes the 1.1.0 archive (`a8063d7`) |
| Compiled ring iteration | `docs/publication/reference/2026-12-02-speed-review.md` | 1.4.1, 2026-12-02 | 1.4.1 against 1.4.0; agreement to rounding | Not re-measured (a comparison of two versions); 1.7.0 absolute times are in the B1 archive |
| Round-2 mock accuracy | `docs/publication/reference/2026-12-05-round2-mock-accuracy-1-7-0.md` | fits by 1.7.0 (frozen export `0b0b2e6`), scored as on 2026-11-29, 2026-12-05 | Headline arm `samp_cubic_ea` (cubic read and eccentric anomaly; not the default configuration), `log_on` render: S4G disks 0.437 %, Huang2013 ellipticals 0.535 % truth RMS; wins over the best AutoProf / photutils models on 96 / 98 % (disks) and 75 / 93 % (ellipticals) of inputs. Default configuration (cubic read): 0.542 % and 0.565 % | Done (B5). Supersedes the 2026-11-29 rescore of the 1.0.0 fits (0.450 % and 0.568 %; wins 95 / 97 % and 74 / 92 %) |
| Round-2 combined summary | `reference/2026-12-05-round2-mock-accuracy-1-7-0.md`, "Combined summary"; earlier `reference/2026-10-11-round2-combined-summary.md` | 1.7.0 fits (earlier: 1.0.0 fits) | Method narrative of the campaign | Done (B5). Cite numbers from the 2026-12-05 record; the 2026-10-11 numbers, its eccentric-anomaly conclusion and its speed paragraph are isoster 1.0.0 history |
| SGA-2020 round 2 | `reference/2026-12-05-sga2020-round2-1-7-0.md` (supersedes the first section of `reference/2026-10-13-sga2020-bm1-round2.md`) | isoster arms refitted with 1.7.0, 2026-12-05/06 | Real-data residuals, failures, feature effects | Done (B6). Variance weights now prevent a catastrophic OLS fit on 12 galaxies, not 46. The body of the 2026-10-13 record (geometry, stop codes, depth, published profiles, timing, grz) was not rerun on 1.7.0 |
| Harmonic normalization | `reference/2026-12-02-harmonic-gradient.md`; ratio in `reference/2026-12-05-session-b-quick-items-1-7-0.md` (N9) | 1.4.0, 2026-12-02; ratio 1.7.0, 2026-12-05 | Centred-gradient bias on mocks (1.4.0); photutils/isoster amplitude ratio 1.139-1.214 between 0.1 and 2 R_ref | Ratio done (B2); the mock bias is a 1.4.0 value |
| Multi-band speed | `reference/2026-12-03-multiband-speed*.md`; re-timed in `reference/2026-12-05-session-b-quick-items-1-7-0.md` (N7) | 1.5.1-1.5.3, 2026-12-03; 1.7.0, 2026-12-05 | Joint faster than separate (0.59 for g + r, 0.45 for g + r + z on 1.7.0) | Done (B2) |
| Multi-band harmonics | `reference/2026-12-03-multiband-harmonics.md`; mocks re-run in `reference/2026-12-05-session-b-quick-items-1-7-0.md` (N9) | 1.5.0; mocks 1.7.0, 2026-12-05 | Per-band centred gradient on mocks and 96 SGA galaxies | Mocks done (B2); the 96 SGA galaxies were not re-run (1.5.0) |
| Multi-band error calibration | `docs/10-multiband.md`, "Error model (1.6.0)"; U2 record | 1.6.0, 2026-12-04 | Errors calibrated like single-band; weight-scale invariant | Not re-measured; 1.7.0 changed the weighting of the bands (`band_noise_normalization`) |
| `intens_err_with_geometry` calibration and cost | `docs/03-algorithm.md`; U4 record; `outputs/benchmark_prepaper_fixes/u4/` | 1.6.0, 2026-12-04 | Reported/actual 1.02-1.19; +8.6 to +11.5 % time | Not re-measured (single-band fits unchanged in 1.7.0) |
| Edge-on rescue, thin rings | `reference/2026-12-04-edge-on-isophotes.md`, first section; U5 record | 1.6.0, 2026-12-04 | Failures removed without changing working fits; thin-ring bias; eccentric anomaly on edge-ons | Not re-measured (single-band fits unchanged in 1.7.0) |
| Partial-ring intensity | U3 record (untracked), part (c) | 1.6.0, 2026-12-04 | Rings with usable fraction below 0.6: median relative error 0.07925 → 0.06793 against the noiseless full-ring mean (71 rings) | Not re-measured (single-band fits unchanged in 1.7.0) |
| Two-ring clipping on thin galaxies | U3 record (untracked), part (a) | 1.6.0, 2026-12-04 | With a variance map, first-ring failures at ε 0.9 and 0.95: 12 of 12 → 0 of 12 each | Not re-measured (single-band fits unchanged in 1.7.0) |
| Stop-code-3 rows | `docs/01-user-guide.md`; U3 record, part (e) | 1.6.0, 2026-12-04 | Code-3 rows are poor (C3) | Not re-measured (single-band fits unchanged in 1.7.0) |
| Values under the mask (S4) | `docs/01-user-guide.md`, "What changes in 1.6.0"; U7 record; `outputs/benchmark_prepaper_fixes/u7/` | 1.6.0, 2026-12-04 | No leak of masked values; cost on masked fits | Not re-measured; on the SGA spot check (B2, 1.7.0) the hand-made NaN mask equals the fit's own blanking bit for bit |
| Multi-band first iteration (MB2) | `docs/10-multiband.md`, "Geometry-parameterised solve"; U7 record | 1.6.0, 2026-12-04 | Faint band no longer takes a bright band's harmonics; cost | Not re-measured; 1.7.0 changed the weighting of the bands |
| Outer regularization (1.3.0 rule) | `docs/08-outer-regularization.md`, section 6; `reference/2026-12-05-outer-regularization-1-7-0.md` | 1.7.0, 2026-12-05 (rows of the removed rules: `31f5f82`) | Flux-unit independence (largest geometry change 5.7e-14 under rescaling); faint-zone ε and PA errors 0.64 and 0.56 of the free fit's on Huang2013 mocks; centre drift not held (HSC: larger than the free fit's on six of nine at strength 3) | Done (B4). The Asteris timing ratio 1.04 is a 1.3.0 value |
| LSB auto lock | `docs/07-lsb-features.md`, section 5.2; `reference/2026-12-05-session-b-quick-items-1-7-0.md` | 1.7.0, 2026-12-05 | The lock leaves the fit before it unchanged; drift and run time on six HSC edge cases | Done (B2) |
| WLS example (Legacy Survey) | `outputs/example_variance_map/` | files dated 2026-08-12 (pre-1.1.0, pre-1.6.0 intensity) | A real OLS/WLS comparison exists | Rerun before use; do not quote its old error ratios. The population evidence on SGA-2020 is now B6's (a catastrophic OLS fit on 12 galaxies) |
| Multi-band color-gradient mock | `outputs/example_color_gradient/` (script `examples/example_color_gradient/run_color_gradient_demo.py`) | figure dated 2026-08-15 (pre-1.1.0) | A known-truth comparison of forced, independent and joint fits exists | Rerun, archive the numbers |
| Five-band real data | `docs/10-multiband.md`, "Performance" | May 2026, asteris | Historical only | Deferred (data not on the machine) |

## Documents that disagree with the code

Found while writing this audit (2026-12-04). None changes the code. All six were fixed in
the U6 pass of the same day; the list is kept as the record of what was wrong.

1. `docs/03-algorithm.md`, "Per-Isophote Fitting Loop", lazy evaluation: "60 gradient
   evaluations against 414 ... a median wall-clock saving of 24% (IQR 23.0-24.1%)". The
   archive `benchmarks/draft_timings/reference_timings.json` holds 61 against 423 and a
   median runtime ratio of 0.7905 (saving 21 %, IQR 20.0-21.6 %), as
   `docs/technical/1.3-why-fast.md` quotes. (Archive, not code; `check_draft_numbers.py`
   does not guard `03-algorithm.md`.)
2. `docs/10-multiband.md`, limitation 10: says single-band forced photometry reports
   `intens_err = 0.0` for fewer than two samples, and that the WLS branch reports the
   inverse-variance weighted mean "regardless of `integrator`". Code since 1.6.0: single-band
   gives `NaN` for one sample (`extract_forced_photometry`), and both single- and
   multi-band forced rings use `_ring_average`, which reports the median under the median
   integrator also with a variance map.
3. `docs/04-architecture.md`, "Output Contract", debug block: lists `ndata`, `nflag`,
   `grad`, `grad_error`, `grad_r_error`, `grad_harmonic`; the code also writes
   `intens_err_fixed_geometry` and `intens_fit_intercept` (the user guide lists them).
4. `docs/03-algorithm.md`, "Current Caveats", first item: "the separate functions use an
   SVD-based solve". True under OLS only; under WLS the separate function also solves
   the normal equations (`fit_first_and_second_harmonics`), as `04-architecture.md`
   states correctly.
5. `docs/03-algorithm.md`, "Geometry Update Mapping": does not state that the update caps
   ε at 0.95 (`fit_isophote`); a reader cannot learn that a free fit never reports
   b/a < 0.05.
6. `docs/01-user-guide.md`, "Speed and numba", and the `pyproject.toml` comment: the
   no-numba speed ("at the 1.4.0 speed", "half the speed") has no controlled measurement
   (T5).

## Remaining decisions and open items before drafting

Settled since the 2026-08 audit (no action): eccentric-anomaly OLS error scale on the
fitted model and angle (2026-08); gradient value and error from one ring statistic
(2026-08); invalid variances excluded, not clamped (2026-08); the default multi-band path
supported (2026-08-15); the 1.6.0 fixes of review items C1-C20 (input preparation,
configuration strictness, multi-band errors, two-ring clipping, centre, partial rings,
fixed-shape multi-band, `sigma_bg`, the second intensity error, the edge-on rescue).

Open:

1. **Session B: done on isoster 1.7.0, except one unit.** Every number marked "Yes" in
   the 2026-12-04 version of the table above was re-measured on isoster 1.7.0 (package
   code at git `7f72433`) on 2026-12-05/06 and archived with its version, commit, date,
   machine and load in `docs/publication/reference/2026-12-05-*.md`; the status table of
   `docs/publication/README.md` lists them. The three-way timing (B7) ran on 2026-12-08.
   Pending: an independent check of a sample of the new numbers on a frozen export (B9),
   and the decision whether to re-time on 1.8.0 (no accurate timing of 1.8.0 exists). The photutils comparison (B3: warm-up, several
   timings per tool and configuration, alternating order, medians) is checked in CI:
   `benchmarks/performance/check_speedup_claims.py` rebuilds the README, `CLAUDE.md`,
   `CITATION.cff` and this file's clauses from `reference_speedup.json`, including the
   243/237/6 coverage figures and the version and date labels, and refuses an archive
   whose case counts do not add up. The technical-chapter timings (B1, sample undercount
   fixed first) are checked by `benchmarks/draft_timings/check_draft_numbers.py`. Not
   re-measured: the numbers new in 1.6.0 (U2-U7), the body of the SGA-2020 round-2 record,
   the round-2 speed paragraph (isoster 1.0.0), the Legacy Survey WLS example and the
   colour-gradient mock.
2. **Reference configuration of the paper.** The round-2 headline arm uses eccentric
   anomaly (`samp_cubic_ea`), the default does not. Decide which configuration the paper
   calls "isoster" in each figure and state it. On the 1.7.0 fits the choice costs little:
   the default (cubic read) reaches a truth RMS of 0.542 % on the disks and 0.565 % on the
   ellipticals against 0.437 % and 0.535 % for the headline arm (`log_on`; B5). In the
   1.0.0 fits the default was the bilinear read (1.106 % and 1.253 %).
3. **Which intensity error the profiles show.** Recommended: `intens_err_with_geometry`
   for error bars, `intens_err` only for comparisons with photutils/IRAF. State the
   correlated-noise limit (I3).
4. **Multi-band in the paper.** Whether it is a Method subsection, an appendix or a later
   paper; if kept, state MB5 (joint intercept on partial rings), MB9 (no second error
   column) and the deferred five-band validation; rerun and archive the color-gradient
   mock.
5. **LSB reference configuration.** Outer regularization (1.3.0 rule), auto lock, or
   neither. Both now have evidence on 1.7.0 (B4, B2): at the default strength the
   regularization steadies ε and PA but does not hold a contaminated centre (larger drift
   than the free fit on six of nine HSC edge cases); the lock leaves the fit before it
   unchanged. A planted-halo test is still needed for any claim about outer photometry.
   State which rows (stop codes) the LSB profiles keep (C4).
6. **Eccentric-anomaly validation figure.** A recovery map over ellipticity,
   signal-to-noise and masked fraction, comparing polar/post-hoc, eccentric/post-hoc and
   eccentric/in-loop fits, is still missing.
7. **Documents.** The six items above are fixed (U6). The technical chapter was brought to
   1.6.0 in U6 (commit `7983ca4`, review items D2, D3, D6, D7, D9, D12, D14) and checked
   again by the U7 documents review; session B brought its timings (B1) and its
   outer-regularization numbers (§1.4.3, §1.6; unit B8) to 1.7.0. Still check a chapter
   passage against this audit before reusing it.
