# Algorithm and Implementation Notes

This document describes the behavior of the current code path in `isoster/sampling.py`, `isoster/fitting.py`, and `isoster/driver.py`.

## Pipeline Overview

Regular mode in `fit_image` (`isoster/driver.py`) runs:

1. First free-geometry isophote at `sma0` (`fit_isophote`), started at `x0`, `y0`; when they are `None`, at the middle of the pixel grid, `((w - 1) / 2, (h - 1) / 2)` (pixel centres sit at integer coordinates; `(w / 2, h / 2)` until 1.6.0, half a pixel off).
2. Optional inward growth until `max(minsma, 0.5)`, but only when `minsma < sma0` and the anchor isophote stop code is acceptable (`0`, `1`, or `2`).
3. Central pixel (`fit_central_pixel`), the `sma = 0` row, returned only when `minsma <= 0`. Since 1.6.0 it is read at the centre of the innermost fitted ring (the ring the inward growth would seed the next one from, as photutils does); with `fix_center=True`, or when no ring was usable, at the starting centre. Before 1.6.0 it was always read at the starting centre, which can be pixels from the fitted one. It gets stop code `-1` (and `valid=False`) when the pixel is masked, non-finite, or outside the image.
4. Outward growth until `maxsma`.
5. Optional CoG attachment (`compute_cog`) in regular mode.

The inward-first execution order is unconditional. It does not affect the
output: the inward loop uses no outward result, and the returned
`results["isophotes"]` list is assembled in ascending SMA order. (The order was
introduced for an earlier design of the outer regularization that built a
reference geometry from the inner rings; that design was removed in 1.3.0.)

Mode selection priority is:

1. `template` provided (e.g., results dict, FITS path, or isophote list).
2. Regular mode.

(`template_isophotes` is deprecated and will be removed in a future version.)

## Sampling and Angle Spaces

`extract_isophote_data` uses `map_coordinates` to sample intensities along ellipse coordinates computed by `compute_ellipse_coords`.

Sampling density:

- `n_samples = max(64, int(2*pi*sma))`

Interpolation and rejected samples:

- The image is read with a cubic B-spline by default since 1.1.0 (`sampling_interpolation="cubic"`, prefiltered once per image); `sampling_interpolation="bilinear"` restores the earlier read. Details and the fallbacks to bilinear reads are in `docs/04-architecture.md`, "Core Modules".
- The mask is read at the nearest pixel; a sample on a masked pixel or outside the image is dropped.
- A sample whose interpolated intensity is not finite (NaN or infinite) is dropped. For a cubic read the driver flags non-finite pixels in the mask first.
- A variance map is always read bilinearly; a sample whose variance is not finite or not positive is dropped.

Angle semantics:

- Regular mode (`use_eccentric_anomaly=False`): harmonics use `phi` (position angle), and `angles is phi`.
- Eccentric-anomaly mode (`use_eccentric_anomaly=True`): harmonics use `psi`. The geometry update consumes those `psi`-basis coefficients **directly** — there is no conversion back to `phi`. `phi` is carried alongside (and sigma-clipped in lockstep) so the angular bookkeeping stays aligned for diagnostics and error propagation, but it does not enter the update. Consuming the `psi` coefficients directly is **correct, not an approximation**: the Jedrzejewski geometry corrections are themselves derived from an eccentric-anomaly parametrisation of the trial ellipse. A major-axis offset `d` puts a pure `cos(psi)` term of amplitude `-d*grad` into the sampled ring; a minor-axis offset a pure `sin(psi)` term with an extra `1/(1-eps)`; an ellipticity error a pure `cos(2*psi)` term with `a*grad/(2*(1-eps))`; a PA error a pure `sin(2*psi)` term. Inverting those four relations reproduces exactly the `(1-eps)`, `2*(1-eps)/sma` and `((1-eps)**2 - 1)` factors in the update code. It is the default `phi` mode that feeds the formulas coefficients from the wrong basis, for IRAF/photutils compatibility; the error vanishes as `eps -> 0`.

  Do **not** justify the `phi` mode with a fixed-point argument ("the iteration drives the residual to zero, so the basis cannot matter"). The map `tan(phi) = (1 - eps) * tan(psi)` is nonlinear and does not preserve which Fourier orders vanish: a pure `cos(3*psi)` residual at `b/a = 0.3` has exactly zero first- and second-order content in `psi` but a first-order cosine coefficient of `-0.180` in `phi`. The two bases place the fixed point in different locations, so real higher-order structure leaks into the geometry update in `phi` mode.

  Earlier versions of this line, and of the comments in `fitting.py`, claimed geometry updates used `phi`; that was never what the code did (corrected in `80618bb`).

The returned structure is `IsophoteData(angles, phi, intens, radii, variances)` where `angles` is the harmonic-fit angle basis and `variances` is `None` when no variance map is provided.

## Per-Isophote Fitting Loop

`fit_isophote` iterates up to `maxit`:

1. Sample data for current geometry.
2. Sigma-clip sampled profile (`sigma_clip`).
3. Early quality exits:
   - stop code `1` when `actual_points < total_points * (1.0 - fflag)`.
   - stop code `3` when `len(intens) < 6` (or the harmonic solve is singular); the ring then reports its best earlier iteration if there is one, NaN otherwise (see the user guide, "What a code-3 row reports").
4. Fit first/second harmonics by least squares.
5. Compute radial gradient using offset SMA sampling.
   - **Both rings clipped alike** (1.6.0): the ring at `sma` + step (and at `sma` + 2 steps
     when the second baseline is taken) is sigma-clipped with the same `sclip`, `nclip`,
     `sclip_low` and `sclip_high` as the fitted ring, so the gradient is a clipped mean minus a
     clipped mean. Before 1.6.0 only the fitted ring was clipped. On a trial ring much rounder
     than a thin galaxy the few bright samples where the ring crosses the disk are the ones a
     3-sigma clip removes, and the gradient came out positive (+1.766 instead of -3.394 at true
     eps 0.9), which failed the first ring. Multi-band (`compute_joint_gradient`) clipped
     neither ring; it now clips both by the rule of its solve (per band, AND across bands under
     shared validity; each band alone under loose validity).
   - **Lazy Evaluation**: If `use_lazy_gradient=True`, the gradient is evaluated only
     on iteration 0 and reused for subsequent iterations. It is re-evaluated if
     convergence stalls (3 iterations without amplitude improvement), when the cached
     gradient has no error estimate, and after a first failed gradient check (step 6). Measured on the
     reference fit: **60 gradient evaluations against 414** for the classical path, a
     median wall-clock saving of 24% (IQR 23.0-24.1%) over eighteen sessions. The
     iteration count is unchanged; the saving is in sampling passes per iteration.
     See `docs/technical/1.3-why-fast.md`, whose numbers are produced and checked by
     `benchmarks/draft_timings/`.
6. Apply gradient quality checks (outward mode only):
   - uses `maxgerr`, sign checks, and a two-strike `lexceed` rule before stop code `-1`.
   - A gradient of exactly zero gives stop code `-1` at once, inward or outward.
7. Compute dominant harmonic amplitude and geometry correction target.
8. Track the best geometry by minimal `effective_amp = abs(max_amp) + sigma_amp * central_penalty`. The second term is the central regularization (zero unless `use_central_regularization=True`); `sigma_amp` is the 1-sigma error of a geometry harmonic amplitude on the ring, which puts the penalty in flux units (1.3.0). The outer regularization adds nothing here.
9. Converge when `abs(max_amp) < conver * convergence_scale * effective_rms` and `i >= minit`. The test is `i >= minit` with `i` counted from zero, so `minit + 1` iterations run before a ring can converge (7 with the default); photutils tests `i >= minit - 1` and runs `minit`.
   - **Noise Floor**: If `sigma_bg` is provided, `effective_rms = max(rms, sigma_bg)` (1.6.0; `sigma_bg / sqrt(N)` before, an error of the mean that a per-sample scatter rarely falls below). Interpolated samples scatter less than the pixel noise; the floor stops the test from chasing asymmetries the noise cannot resolve. Without a variance map the same `sigma_bg` floors the scatter in `intens_err`.
   - **Geometry stability** (`geometry_convergence=True`, off by default, switched on automatically with the outer regularization): the ring also converges (stop code `0`) when the largest change of `x0/sma`, `y0/sma`, `eps` and `pa/pi` stays below `geometry_tolerance` for `geometry_stable_iters` consecutive iterations after `minit`.
10. If iterations reach `maxit` without convergence, return best-so-far geometry with stop code `2`.

The returned ring carries optional blocks:

- parameter errors (`compute_errors=True`), computed on the best iteration
- higher-order harmonics (`compute_deviations=True`, sequential or simultaneous), attached on convergence and on the stop-code-`2` fallback. Since 1.2.4 they are measured on the samples and gradient of the best iteration, the one whose geometry and intensity the ring reports, in every mode (before, on the last iteration's samples, except ISOFIT `original`).
- aperture metrics (`full_photometry=True` or `debug=True`)

## Geometry Update Mapping

With the default `geometry_update_mode="largest"`, the dominant first/second harmonic term selects the parameter update:

- max index `0` (`A1`) -> center shift (minor-axis direction component).
- max index `1` (`B1`) -> center shift (major-axis direction component).
- max index `2` (`A2`) -> position-angle update.
- max index `3` (`B2`) -> ellipticity update with bounds/wrap handling.

Constraint flags (`fix_center`, `fix_pa`, `fix_eps`) zero the corresponding harmonic terms in the dominance selection step.

With `use_outer_center_regularization=True`, each step of an outward ring is then multiplied by `1 / (1 + strength * s^2)`, where `s` is the 1-sigma uncertainty of that parameter on the ring (its step-per-amplitude factor times `sigma_amp`) divided by its tolerance (`outer_reg_tolerance`). The factor is applied before the `clip_max_*` caps. Inward rings are never damped, and the feature is skipped under `simultaneous_harmonics=True`. See `docs/08-outer-regularization.md`.

`geometry_update_mode="simultaneous"` applies all four corrections in every iteration instead; the total center shift is then clipped at `max(clip_max_shift, 0.05*sma)`.

## Safety and Damping
- **Gradient SNR Damping**: If the local radial gradient is noisy ($SNR < 3$), the iteration step size (`geometry_damping`) is dynamically reduced to prevent overfitting the noise floor.
- **Step Clipping**: Hard limits (`clip_max_shift`, `clip_max_pa`, `clip_max_eps`) restrict the maximum geometry update per iteration. This prevents runaway divergence when the model temporarily evaluates across an image defect or extreme noise.

## Gradient of the harmonic normalization

The stored harmonics `a_n`, `b_n` are the raw sine and cosine amplitudes along the ring divided by `sma * |dI/da|`, which turns an intensity ripple into a fractional radial displacement of the isophote. Two different gradients exist in a fit, and since 1.4.0 they are not the same number:

- **The fit's gradient** (`compute_gradient`, debug column `grad`) is the difference between the ring at `sma` and the next ring outward, the rule of photutils and IRAF `ellipse`; since 1.6.0 both rings are sigma-clipped like the fitted ring. It sets the length of the geometry steps, feeds the `maxgerr` test, the LSB lock and the geometry errors, and with `use_lazy_gradient=True` it is measured on the ring's first iteration and reused.
- **The harmonic gradient** (`compute_harmonic_gradient`, debug column `grad_harmonic`) is measured once, after the ring has settled, on the reported ellipse. It is the difference between the rings at `sma / (1 + r)` and `sma * (1 + r)` divided by their distance, with `r = astep` for geometric steps and `r = astep / sma` for linear ones. Both rings are read with the same sampling kernel, sigma-clipped and averaged (mean or median) like the fitted ring. Only `a_n`, `b_n` and their errors divide by it.

Why two: plotted against radius on linear axes a galaxy profile flattens outward, so the straight line from `sma` to the next ring is shallower than the slope at `sma`. For the geometry steps that only changes how long a step is, and the fit converges where the first and second harmonics vanish whatever the step length. For the harmonics it is a bias: a denominator that is too small makes every `a_n`, `b_n` too large, by 13 % at the effective radius of a de Vaucouleurs profile with `astep = 0.1` and by more further out. Before 1.4.0 the denominator also belonged to the ring's starting ellipse (lazy gradient) and its two rings were clipped differently. The centred difference removes the leading error term. What remains, on Sersic mocks with a planted harmonic, is below 1 % while the logarithmic slope `-dlnI/dlna` of the ring is below 3 and at most 2.4 % up to a slope of 5 (`astep = 0.1`); at a slope of 12 it is 15 % low. The error reverses sign where a profile steepens outward (a flat core, the inner side of a break).

Consequences:

- isoster's `a_n`, `b_n` are smaller than those of photutils or IRAF `ellipse` on the same image, by the ratio `grad / grad_harmonic` of the ring: a median of 1.15 to 1.26 between 0.1 and 2 reference radii on 200 SGA-2020 galaxies. There is no fixed conversion factor. Signs and significances are the same.
- When the harmonic gradient cannot be measured (one of its rings is empty or outside the image, or the slope is not negative) the harmonics are not measured: 0.0 with zero errors in a free fit, `NaN` in forced photometry. There is no fallback to the fit's gradient. On the same SGA-2020 sample this removes the harmonics of 4 rings in 10,805.
- The cost is two extra ring reads per ring: 8 % of the bare fit at the median (9 % with a variance map).
- Multi-band fits use the same centred gradient per band since 1.5.0 (`compute_harmonic_gradient_mb`; `docs/10-multiband.md`, "Gradient of the harmonic normalization"). Up to 1.4.1 they divided by a one-sided gradient.
- Where the profile is steep the harmonics are now slightly too small instead of much too large: 2.4 % at most up to a logarithmic slope of 5 and about 5 % at a slope of 6 for `astep = 0.1`. Forced photometry tests only that the harmonic gradient is negative, not that it is significant, so on a ring of pure noise it returns either `NaN` or a large, meaningless value; a free fit withholds such rings through `maxgerr`.
- The error of `a_n`, `b_n` does not include the uncertainty of the gradient they are divided by.

Measurements: `docs/publication/reference/2026-12-02-harmonic-gradient.md`.

## Integrators

Supported config values:

- `mean`
- `median`
- `adaptive` (switches to `median` when `sma > lsb_sma_threshold`)

`adaptive` requires `lsb_sma_threshold` by config validation.

## Weighted Least Squares (Variance Map)

When `variance_map` is provided to `fit_image`, all harmonic fits switch to WLS:

**OLS (default)**: minimizes `||y - Ax||²`, covariance = `(A^T A)^-1 * σ²_res` where `σ²_res` is estimated from residuals.

**WLS**: minimizes `||W^{1/2}(y - Ax)||²` with `W = diag(1/σ²_i)`:
- Normal equations: `(A^T W A) x = A^T W y`
- Covariance: `(A^T W A)^-1` — exact, no residual scaling needed.

**Gradient error** (WLS): `σ_grad = sqrt(Var(mean_c) + Var(mean_g)) / Δr` where `Var(mean) = Σσ²_i / N²` for the mean integrator; the median integrator uses `π N / (2 (Σ 1/σ_i)²)` instead.

**Reported intensity** (1.6.0, decision 1): the average of the samples that survive clipping, as photutils reports it (`_ring_average`). Mean integrator: the inverse-variance weighted mean `Σ(I_i/σ²_i) / Σ(1/σ²_i)` with a variance map, with `intens_err = sqrt(1 / Σ(1/σ²_i))`; the plain mean without one, with `intens_err = rms / sqrt(N)` (rms: scatter about the harmonic model). Median integrator: the median, with `intens_err = sqrt(π N / (2 (Σ 1/σ_i)²))` with a variance map and `sqrt(π/2) rms / sqrt(N)` without. Before 1.6.0 the mean integrator reported the constant term `I0` of the harmonic fit (error `sqrt(C[0,0])` under WLS). On a complete, evenly sampled ring the two agree to rounding; on a partial ring (masked, clipped or off the image) they do not: the constant term extrapolates the five-term model over the missing arc, the mean describes the arc that was measured. `I0` stays in the debug output as `intens_fit_intercept`, and the column `usable_fraction` gives the measured share of the ring: samples kept after masking, the image edge and clipping, over the `max(64, int(2πa))` sample positions of the full ring. Clipped samples count as unusable because the column describes exactly the samples behind the reported number (`ndata` and `nflag` in the debug output separate clipping from masking). See `docs/04-architecture.md`, "Gradient error and ring statistics".

The OLS path is byte-identical when `variance_map=None`. All WLS branches are gated by `if variances is not None`.

The WLS error propagation above was cross-checked against the autoprof variance-map derivation (internal review record, not part of the public docs tree).

## Forced and Template Modes

### Template-based forced (`template`)

- Accepts results dict, FITS path, or list of isophote dicts.
- Sorts template by `sma`.
- Reuses each template isophote geometry at its own SMA.
- Handles `sma == 0` via `fit_central_pixel`.
- A template given as a results dict, or since 1.2.4 as a FITS/ASDF path, keeps the `sampling_switch_sma` of the fit that produced it.
- Forced rings share the sampling kernel and the harmonic and gradient measurement with regular mode, but their intensity is reduced differently and several settings do not apply; see `docs/04-architecture.md`, "Forced Photometry Contract".

## Stop Codes

Current `isoster` fitting emits:

- `0`: success
- `1`: too many flagged points
- `2`: max-iteration fallback (best-so-far geometry)
- `3`: an iteration ran out of usable samples (the row reports the best earlier iteration, if any)
- `-1`: gradient-related failure; also an invalid central pixel (`sma = 0` row masked, non-finite, or outside the image)


Canonical user-facing reference: `docs/01-user-guide.md`.

## Current Caveats

- Since 1.4.1 the read, masking, clipping and five-term fit of each iteration run in one compiled routine (`numba_kernels.ring_iteration`) when numba is installed and the ring is sampled in polar angle. It solves the normal equations where the separate functions use an SVD-based solve, so the two agree to rounding (median shift 1e-13 of the reported errors), not bit for bit. A fit therefore depends at that level on whether numba is installed, as it already did in 1.4.0 through the smaller kernels. On rings that have not settled (outer rings whose geometry still jumps between iterations, or that oscillate between two states) the iteration amplifies any such difference: an image changed in its 13th digit moves those rings as much as the change of routine does. See `docs/04-architecture.md`, "Compiled ring iteration".
- Since 1.5.1 the multi-band fit has the same kind of routine (`numba_kernels_mb.joint_ring_iteration`) on its default path (shared validity, one mask for all bands, joint solve with co-fitted intercepts). The separate joint fit already solved the normal equations, so only the order of the sums changes; results agree with 1.5.0 to rounding and a multi-band fit likewise depends at that level on whether numba is installed. Since 1.5.2 its clipping, its gradient rings and its harmonics are compiled too: the first two exactly (their sums are taken in NumPy's order), the harmonics to rounding. See `docs/04-architecture.md`, "Compiled multi-band iteration".
- Central regularization uses `previous_geometry` propagated by regular `fit_image` outward/inward growth when enabled.
- In `compute_gradient`, both linear and multiplicative growth use `/ delta_r` normalization (where `delta_r = step` for linear or `sma * step` for multiplicative).
- `build_isoster_model` filters on `sma > 0` and drops rows with non-finite intensity/geometry values, but does not filter by stop-code quality. It does ignore, with a warning, the harmonics of any ring whose summed amplitude Σₙ √(aₙ² + bₙ²) is ≥ 1 (1.1.2): such a ring can set Δr/r ≥ 1, a corrected radius ≤ 0 that draws the central intensity in the outskirts. Linear interpolation between rings below the bound stays below it, so every pixel keeps a positive radius.
- In a regular fit, harmonics are reported only for rings with stop code 0 or 2, in every harmonic mode; any other ring stores 0.0 for `a_n`, `b_n` and their errors (a ring that stops with code 1 on its first iteration has no harmonic keys and no geometry-error keys at all). Forced photometry instead stores the measured value, or `NaN` for a ring or order it cannot measure, and does not apply the `maxgerr` rule of the next item. Before 1.1.2, single-band in-loop ISOFIT (`simultaneous_harmonics=True`, `isofit_mode='in_loop'`) kept the joint-fit values of a ring that then failed. Those values were divided by `sma * |gradient|` with a gradient the fit could not measure (stop −1), so they were large (median amplitude 0.21 on twelve SGA-2020 galaxies), and the renderer turned them into outer-zone residuals of 50–670 σ.
- Since 1.2.0 a converged ring also stores zero harmonics when the relative gradient error of its stored iteration exceeds `maxgerr` or is undefined. Such rings reach stop 0 or 2 by three routes: `permissive_geometry=True` accepts a ring whose gradient error cannot be computed, the fitter tolerates one exceedance before stopping, and inward rings skip the test. Their `a_n`, `b_n` were divided by a gradient the fit did not measure. On the round-2 mocks this affects 1.5–2.3 % of converged rings and makes no model worse; on SGA-2020 it removes the outer-zone loss of `permissive_geometry` against the default (14.5 % → 1.8 % of galaxies). The `a_n_err` columns tell a zeroed ring from a measured one: a zeroed ring has `a_n = b_n = 0` with zero errors, while a measurement has non-zero errors (the one exception is an in-loop ISOFIT ring with exactly as many samples as parameters, which stores measured `a_n`, `b_n` with zero errors). Record: `docs/publication/reference/2026-10-21-noise-harmonics-withholding.md`.
- Since 1.2.1 `build_isoster_model` solves each pixel's radius r = R(r) (its elliptical radius in the geometry interpolated at r) with three fixed-point steps from the outer ring's geometry and then bisects, on [0, sma_max], every pixel those steps leave inconsistent by more than 0.1 px. Before, the steps oscillated where the geometry twists (bars, bulge-to-disk transitions) and left such pixels at a radius no ring passes through: on SGA-2020 spirals 20 % of the inner zone, which drew spiral cores at 2.05 sigma where photutils' renderer drew the same fit at 1.45 (issue 2). The isoster fit's spiral cores now read 1.28 sigma; on the round-2 S4G mocks the whole-aperture truth RMS is lower by more than 2 % on 49 % of models and higher on 0.8 %. Other pixels are unchanged; the render takes 1.5-2.8 times as long (median 2.0 on eight SGA spirals). Record: `docs/publication/reference/2026-10-21-renderer-radius-solve.md`.
- Since 1.2.2 the thresholds of that radius solve are one keyword, `radius_tolerance` (default 1e-4 px), in place of the fixed 0.1 px (fixed-point convergence and consistency) and 0.01 px (bisection); the harmonic angle is evaluated in the frame of the solved radius. A radius off by 0.1 px is an intensity off by 0.1 times the local gradient per pixel, which is not small in a galaxy core (GitHub issue 1). On 12 round-2 S4G inputs (`samp_cubic_ea`, log-linear, harmonics on) the 1.2.1 model differed from a 1e-9 px solve by 0.15 % (median) and up to 0.47 % of the model RMS; at 1e-4 px the difference is 4e-4 % (median) and at most 7e-4 %, and the median render time went from 0.008 to 0.012 s. On a sample of the round-2 mocks rescored against the truth (8 galaxies per sample, `samp_cubic_ea`, log-linear, harmonics on, full aperture) the median truth RMS went from 0.588 to 0.540 % on S4G (48 inputs; lower by more than 2 % on 54 %, higher on 15 %) and from 0.609 to 0.542 % on Huang2013 (72 inputs; 36 % and 3 %); the outer zone did not change. The full rescore (0.516 to 0.450 % on all 1,800 S4G inputs, 0.580 to 0.568 % on all 837 Huang2013 inputs) is in `docs/publication/reference/2026-11-29-round2-rescore-1-2-2.md`. Where rings cross, several radii are consistent and the solve returns one of them.
- Since 1.2.2 `flag_cross` is a geometric test (GitHub issue 2): ring i is flagged when ring i-1 is not entirely inside it, found by expressing the inner boundary in the outer ring's frame. The earlier test (centre shift above half the semi-major axis, or decreasing area) missed rings that intersect through a small shift or a rotation, and flagged nested rings with a large shift. Rings that only touch are not flagged; the boundary is sampled at 720 points, so a crossing shallower than about 1e-5 of the radius can be missed.
- Since 1.2.0 `build_isoster_model` draws harmonic order n of a ring only where its amplitude signal-to-noise √(aₙ² + bₙ²) / √((σ_aₙ² + σ_bₙ²) / 2) is at least `harmonic_min_snr` (default 2; 0 draws all). About half the converged ring-orders of the round-2 mocks are below 2. On noisy mocks the cut lowers the outer-zone RMS against the truth by 6–11 % (median) and keeps bars (S4G inner and mid zones unchanged); on SGA-2020 the residuals are unchanged, since pixel noise dominates the outskirts. The profile is not changed. An order whose errors are missing (profiles written without them) is drawn uncut, with a warning. Record: `docs/publication/reference/2026-10-21-noise-harmonics-withholding.md`.
- Since 1.4.0 the stored harmonics are divided by a gradient measured for that purpose, a centred difference on the reported ellipse, and no longer by the fit's own one-sided gradient; see [Gradient of the harmonic normalization](#gradient-of-the-harmonic-normalization) below. The fit's own gradient is unchanged: a one-sided (outward) difference between `sma` and the next radius step, as in photutils.
- `build_isoster_model` unwraps the position angle with period π before interpolating it over `sma`, and negates the odd-order harmonic coefficients (`a3, b3, a5, ...`) of every ring the unwrap rotated by an odd number of half-turns, because `sin(nθ)` and `cos(nθ)` change sign under `pa + π` for odd `n` while the ellipse does not. Before 1.1.1 the coefficients were not negated, so one `pa` jump larger than π/2 between consecutive rings (typically the sub-pixel inner rings of a round galaxy) rendered the `m = 3` term with the wrong sign over the rest of the galaxy. Even orders are invariant and untouched.
