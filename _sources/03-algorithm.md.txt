# Algorithm and Implementation Notes

This document describes the behavior of the current code path in `isoster/sampling.py`, `isoster/fitting.py`, and `isoster/driver.py`.

## Pipeline Overview

Regular mode in `fit_image` (`isoster/driver.py`) runs:

1. First free-geometry isophote at `sma0` (`fit_isophote`), started at `x0`, `y0`; when they are `None`, at the middle of the pixel grid, `((w - 1) / 2, (h - 1) / 2)` (pixel centres sit at integer coordinates; `(w / 2, h / 2)` until 1.6.0, half a pixel off). If it fails: up to `max_retry_first_isophote` perturbed starts, then `first_isophote_fail_count - 1` probes at the next growth steps, then (1.6.0, only when `max_retry_first_isophote > 0`) the moment rescue at `sma0` and `2 * sma0`; see [First isophote of very flat galaxies](#first-isophote-of-very-flat-galaxies). The first acceptable ring becomes the anchor.
2. Optional inward growth until `max(minsma, 0.5)`, but only when `minsma < sma0` and the anchor isophote stop code is acceptable (`0`, `1`, or `2`).
3. Central pixel (`fit_central_pixel`), the `sma = 0` row, returned only when `minsma <= 0`. Since 1.6.0 it is read at the centre of the innermost accepted ring (stop code 0, 1 or 2, or any ring with `permissive_geometry=True`: the ring the inward growth would seed the next one from, as photutils does); with `fix_center=True`, or when no ring was usable, at the starting centre. Before 1.6.0 it was always read at the starting centre, which can be pixels from the fitted one. It gets stop code `-1` (and `valid=False`) when the pixel is masked, non-finite, or outside the image.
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

`extract_isophote_data` uses `map_coordinates` to sample intensities along ellipse coordinates computed by `compute_ellipse_coords`. It is the reference read. A default free-fit iteration (polar-angle sampling, no in-loop ISOFIT, numba available) does not call it: one compiled call, `numba_kernels.ring_iteration` (1.4.1), reads the ring with the same interpolation, drops the same samples, clips, and solves the five-term fit through its normal equations; the samples agree with `map_coordinates` to about 1e-15 relative on float64 input. The rings compared with it for the radial gradient are read by a second compiled call with the same rules, `numba_kernels.read_clipped_ring_samples` (since 1.8.0; until then by `extract_isophote_data`). See `docs/04-architecture.md`, "Compiled ring iteration", for when each path runs.

Sampling density:

- `n_samples = max(64, int(2*pi*sma))`

Interpolation and rejected samples:

- The image is read with a cubic B-spline by default since 1.1.0 (`sampling_interpolation="cubic"`, prefiltered once per image); `sampling_interpolation="bilinear"` restores the earlier read. Details and the fallbacks to bilinear reads are in `docs/04-architecture.md`, "Core Modules".
- Masked pixels are set to `NaN` before any read (1.6.0), so their values enter nothing: the cubic prefilter sees the nearest unmasked value (by city-block distance, `distance_transform_cdt`) in their place, and a sample is dropped when any pixel of its 2 x 2 bilinear footprint is masked, or when it falls outside the image. The compiled ring iteration tests the same four pixels. Up to 1.5.x the mask was looked up at the nearest pixel only, the bilinear read blended masked values into samples next to the mask, and the cubic spline was built over them.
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
     gradient has no error estimate, and after a first failed gradient check (step 6). On the
     reference fit the lazy path makes about a seventh of the classical path's gradient
     evaluations at essentially the same iteration count, so the saving is in sampling
     passes per iteration. The counts and the wall-clock saving on isoster 1.7.0 are in
     `docs/technical/1.3-why-fast.md` ("What it saves"), produced and checked by
     `benchmarks/draft_timings/`.
6. Apply gradient quality checks (outward mode only):
   - uses `maxgerr`, sign checks, and a two-strike `lexceed` rule before stop code `-1`.
   - A gradient of exactly zero gives stop code `-1` at once, inward or outward.
7. Compute dominant harmonic amplitude and geometry correction target.
8. Track the best geometry by minimal `effective_amp = abs(max_amp) + sigma_amp * central_penalty`. The second term is the central regularization (zero unless `use_central_regularization=True`); `sigma_amp` is the 1-sigma error of a geometry harmonic amplitude on the ring, which puts the penalty in flux units (1.3.0). The outer regularization adds nothing here.
9. Converge when `abs(max_amp) < conver * convergence_scale * effective_rms` and `i >= minit`. The test is `i >= minit` with `i` counted from zero, so `minit + 1` iterations run before a ring can converge (7 with the default); photutils tests `i >= minit - 1` and runs `minit`.
   - **Noise Floor**: If `sigma_bg` is provided, `effective_rms = max(rms, sigma_bg)` (1.6.0; `sigma_bg / sqrt(N)` before, an error of the mean that a per-sample scatter rarely falls below). Interpolated samples scatter less than the pixel noise; the floor stops the test from chasing asymmetries the noise cannot resolve. Without a variance map the same `sigma_bg` floors the scatter in `intens_err` and the noise behind `intens_err_with_geometry`, the geometry errors and the in-loop ISOFIT harmonic errors, but not the default higher-harmonic errors (see [Fitting control](02-configuration-reference.md#3-fitting-control)).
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
- max index `3` (`B2`) -> ellipticity update with bounds/wrap handling: the new eps is capped at 0.95, a negative eps is reflected (and the PA turned by 90°), and an eps of exactly 0 becomes 0.05. With `fix_pa=True` the PA may not turn, so eps stops at 0 instead (since 1.8.0; before, the PA turned all the same).

Constraint flags (`fix_center`, `fix_pa`, `fix_eps`) zero the corresponding harmonic terms in the dominance selection step. So does a circle with a fixed PA for a `B2` that asks for a negative eps: the ring is at the edge of the allowed shapes, and that harmonic must neither prevent convergence nor hide the centre's. The rules are `ring_loop.largest_free_harmonic` and `ring_loop.step_ellipticity`, shared by single-band and multi-band fits.

With `use_outer_center_regularization=True`, each step of an outward ring is then multiplied by `1 / (1 + strength * s^2)`, where `s` is the 1-sigma uncertainty of that parameter on the ring (its step-per-amplitude factor times `sigma_amp`) divided by its tolerance (`outer_reg_tolerance`). The factor is applied before the `clip_max_*` caps. Inward rings are never damped, and the feature is skipped under `simultaneous_harmonics=True`. See `docs/08-outer-regularization.md`.

`geometry_update_mode="simultaneous"` applies all four corrections in every iteration instead; the total center shift is then clipped at `max(clip_max_shift, 0.05*sma)`.

## Safety and Damping
- **Gradient SNR Damping**: If the local radial gradient is noisy ($SNR < 3$), the iteration step size (`geometry_damping`) is dynamically reduced to prevent overfitting the noise floor.
- **Step Clipping**: Hard limits (`clip_max_shift`, `clip_max_pa`, `clip_max_eps`) restrict the maximum geometry update per iteration. This prevents runaway divergence when the model temporarily evaluates across an image defect or extreme noise.

## Gradient of the harmonic normalization

The stored harmonics `a_n`, `b_n` are the raw sine and cosine amplitudes along the ring divided by `sma * |dI/da|`, which turns an intensity ripple into a fractional radial displacement of the isophote. Two different gradients exist in a fit, and since 1.4.0 they are not the same number:

- **The fit's gradient** (`compute_gradient`, debug column `grad`) is the difference between the ring at `sma` and the next ring outward, the rule of photutils and IRAF `ellipse`; since 1.6.0 both rings are sigma-clipped like the fitted ring. It sets the length of the geometry steps, feeds the `maxgerr` test, the LSB lock and the geometry errors, and with `use_lazy_gradient=True` it is measured on the ring's first iteration and reused.
- **The harmonic gradient** (`compute_harmonic_gradient`, debug column `grad_harmonic`) is measured once, after the ring has settled, on the reported ellipse. It is the difference between the rings at `sma / (1 + r)` and `sma * (1 + r)` divided by their distance, with `r = astep` for geometric steps and `r = astep / sma` for linear ones. Both rings are read with the same sampling kernel and sigma-clipped like the fitted ring, and averaged with the unweighted mean (or the median), also when there is a variance map: the map only drops the samples the fit drops, as for the fit's own gradient (`intens` of the fitted ring is inverse-variance weighted with a map). Only `a_n`, `b_n` and their errors divide by it.

Why two: plotted against radius on linear axes a galaxy profile flattens outward, so the straight line from `sma` to the next ring is shallower than the slope at `sma`. For the geometry steps that only changes how long a step is, and the fit converges where the first and second harmonics vanish whatever the step length. For the harmonics it is a bias: a denominator that is too small makes every `a_n`, `b_n` too large, by 13 % at the effective radius of a de Vaucouleurs profile with `astep = 0.1` and by more further out. Before 1.4.0 the denominator also belonged to the ring's starting ellipse (lazy gradient) and its two rings were clipped differently. The centred difference removes the leading error term. What remains, on Sersic mocks with a planted harmonic, is below 1 % while the logarithmic slope `-dlnI/dlna` of the ring is below 3 and at most 2.4 % up to a slope of 5 (`astep = 0.1`); at a slope of 12 it is 15 % low. The error reverses sign where a profile steepens outward (a flat core, the inner side of a break).

Consequences:

- isoster's `a_n`, `b_n` are smaller than those of photutils or IRAF `ellipse` on the same image, by the factor `|grad_harmonic| / |grad|` of the ring (they are photutils' values times `grad / grad_harmonic`): on 200 SGA-2020 galaxies that factor has a median of 1.031 inside 0.1 reference radii and 1.139 to 1.214 between 0.1 and 2 (isoster 1.7.0, `benchmarks/harmonic_gradient/sga_check.py fit 200` then `factor`; record `docs/publication/reference/2026-12-05-session-b-quick-items-1-7-0.md`). On 1.4.0, before 1.6.0 clipped both rings of `grad`, it was 1.031 and 1.148 to 1.256 (`docs/publication/reference/2026-12-02-harmonic-gradient.md`, "SGA-2020"). There is no fixed conversion factor. Signs and significances are the same.
- When the harmonic gradient cannot be measured (one of its rings is empty or outside the image, or the slope is not negative) the harmonics are not measured: 0.0 with zero errors in a free fit, `NaN` in forced photometry. There is no fallback to the fit's gradient. On the same SGA-2020 sample this removes the harmonics of 4 rings in 10,805.
- The cost is two extra ring reads per ring: +7.9 % of the bare fit at the median (+9.1 % with a variance map), measured on 40 SGA-2020 cutouts with isoster 1.4.0 (same record, "Run time"); not re-measured on 1.7.0.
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

Without a variance map no weighted branch is entered: all WLS branches are gated by `if variances is not None`.

The WLS error propagation above was cross-checked against the autoprof variance-map derivation (internal review record, not part of the public docs tree).

## Intensity error with the geometry refit

**Column** `intens_err_with_geometry` (1.6.0; `isoster/intensity_error.py`). `intens_err` keeps the photutils meaning: `rms / sqrt(N)` without a variance map, `1 / sqrt(Σ 1/σ²_i)` with one (the median's forms under the median integrator). It treats the ring's samples as independent and its ellipse as known. Neither holds. On noise draws of the reviewer's mock (research note `outputs/research_intens_err/note-intensity-error.md`), it reads 0.414 of the actual scatter of `intens` at fixed sma on complete rings, 0.176 with a quarter of the image masked and 0.0596 with half masked. Two things are missing, and both are linear in the pixel noise:

1. **Shared pixels.** Each sample is a weighted sum of pixels, `s_i = Σ_p K_ip I_p`. A bilinear read has 2×2 weights. A cubic read of the prefiltered image is, seen from the pixels, the cardinal cubic spline `η(Δy) η(Δx)`, which decays by a factor 0.268 per pixel. It is truncated to the 4×4 taps of the read, which lowers the variance of a ring mean by about 1 % (research note, `validate_kernel.out`: 4×4 against 8×8 taps). Pixel indices are mirrored at the image edge as the read does. The samples' covariance is `σ² G` with `G = K S Kᵀ`: `S` is the variance map (`σ² = 1`) or the identity (white noise of unknown `σ²`). Neighbouring samples on a ring are 0.6 to 1 px apart, so they share pixels.
2. **The geometry refit.** The fit moves the centre, ellipticity and PA until the first and second harmonics of the samples vanish. Noise that has such a component therefore moves the ellipse, and at fixed sma the average moves with it on a sloping profile.

Let `w` be the averaging weights of the reported number (`f_i / Σ f` for the mean, with `f_i = 1/v_i` under a variance map and 1 without). Let `P` be the harmonic rows of the fit's linear map `M Aᵀ F`, with `M = (Aᵀ F A)⁻¹`, `A` the design of the fit and `F` its weights. Only the parameters the fit moved enter: `sin θ`, `cos θ` for the centre, `cos 2θ` for the ellipticity and `sin 2θ` for the PA. Let `D` hold the change of each sample's elliptical radius per unit change of those parameters. Linearising `P s = 0` about the converged ellipse, the noise `n` moves the geometry by `δ = −(g P D)⁻¹ P n` (`g` the radial gradient), and the average by `uᵀ n` with

```
u = w − Pᵀ b,    b = (P D)⁻ᵀ Dᵀ w
Var = σ² uᵀ G u = V_fixed + V_geometry
V_fixed    = σ² wᵀ G w
V_geometry = σ² (bᵀ P G Pᵀ b − 2 bᵀ P G w)
```

The gradient cancels. With `x'`, `y'` a sample's offsets along the major and minor axes, `a` the sma and `q = 1 − eps`, the columns of `D` are

```
∂r/∂x0  = (x'/a) cos PA − (y'/(a q²)) sin PA
∂r/∂y0  = (x'/a) sin PA + (y'/(a q²)) cos PA
∂r/∂eps = −y'² / (q³ a)
∂r/∂PA  = x' y' (1/q² − 1) / a
```

They hold for sampling uniform in polar angle and in eccentric anomaly alike, because sliding a sample along its ellipse does not change its elliptical radius to first order (the research note gave the polar form; checked against finite differences for both). A parameter whose column vanishes, such as the PA of a circle, is left out.

- **Noise level.** With a variance map `σ² = 1`. Without one, `σ² = RSS / (tr G − tr(M Aᵀ G A))`, from the residuals of the fit of the same design to the reported samples: for correlated samples `E[RSS] = σ² tr((1 − H) G)`, with `H` the fit's hat matrix. The denominator corrects for the kernel's smoothing and for the noise the harmonic fit absorbs. It is floored at `sigma_bg²`. A pixel of the map that is not a usable variance (an outer cubic tap next to a masked hole) counts with the ring's mean sampled variance.
- **Median.** The median is not linear in the samples. For Gaussian noise its asymptotic (Bahadur) form is linear in their signs, weighted by their densities at the median. Sheppard's formula `E[sign·sign] = (2/π) arcsin ρ` then gives `V_fixed = σ² Σ_ij arcsin(ρ_ij) / (N² mean(G_ii^(−1/2))²)`, which is `π σ²/(2N)` for independent samples. For the correlated samples of a ring the ratio of the median's variance to the mean's is 1.22–1.37, not π/2 (research note, Table 3), so the `sqrt(π/2)` rule of `intens_err` over-reports by 3–21 %. The geometry term uses the median's response weights `w_i ∝ G_ii^(−1/2)`, a refinement of the note's prototype, which used `1/N`; the two agree when the samples' variances are uniform.
- **Which samples.** The column is computed once per ring, for the iteration the ring reports, on its samples after masking and clipping. It therefore refers to the reported (clipped, weighted) average. The design is the five-term fit, or the extended one of an ISOFIT `in_loop` fit.
- **When nothing is refitted** (forced photometry; `fix_center`, `fix_eps` and `fix_pa` all set; rings under the LSB lock) `V_geometry = 0` and the column is the fixed-geometry part. With some parameters fixed, only the free ones enter. The central pixel is one pixel read as it is: `sqrt(variance)` with a map, `NaN` without.
- **NaN** with fewer than six samples, for a singular fit, or when `P D` is singular. The fixed-geometry part is kept in the debug output as `intens_err_fixed_geometry`.
- **Computation.** One compiled call per ring (`numba_kernels.ring_intensity_error`) does it. Since 1.8.0 the mean of a five-term fit has its own shorter routine, which sums over the pixels the ring touches. The median, in-loop ISOFIT and a nearly degenerate fit use the general routine described next, which computes the sums `Aᵀ F G F A`, `Aᵀ F G w`, `wᵀ G w`, `tr G` and the arcsin sum without forming `K`. Small, densely sampled rings (whose taps fit in a box of at most 16 pixels per sample) scatter `Kᵀ v` into a buffer of the pixels they touch. Other rings, and the median, visit the pairs of samples whose taps overlap: they are found by sorting the samples by their first tap and walking the next three columns, so every overlapping pair is found once, whatever the ring's shape (thin ellipses whose two branches touch included). Without numba the NumPy reference `intensity_error_numpy`, built on a sparse `K`, computes the same numbers (agreement 1e-9 or better in the tests).

**Calibration.** The script is `outputs/benchmark_prepaper_fixes/u4/calibration.py`, and its output is `calibration_200.out` next to it. It makes 200 noise draws of the reviewer's mock (Sersic n = 1.5, r_e = 15, eps 0.4, 201×201, white noise), runs a full fit on each draw and takes the rings with 15 < sma < 60. For each ring it compares the median of the column over the draws with the actual scatter of `intens` at that sma. The median over rings of that ratio is 1.02–1.07 on complete, star-masked and edge-cut rings, 1.11–1.19 with a quarter of the image masked, and 1.06–1.12 with half masked. This holds for bilinear and cubic reads, the mean with and without a variance map, and the median. `intens_err` reads 0.36–0.57, 0.16–0.26 and 0.05–0.08 on the same rings. Eccentric-anomaly sampling and the ISOFIT `in_loop` fit, which the note did not test, read 1.00–1.06. At fixed geometry (forced photometry of a flat image, sma 3, 12 and 50, 400 draws) the ratio is 0.91–1.04. The half-masked cubic median case needed a looser rule to count a ring (present in 30 % rather than 75 % of the draws, because its first ring often restarts at a perturbed sma0 and the draws split between two sma grids); it reads 1.12 (`calibration_half_median_200.out`).

**Limits.**

- **Structure that is not noise inflates the error without a map.** Anything in the residuals of the five-term fit counts as noise: interpolation error of a steep core, bars, arms, dust. On a PSF-convolved mock (FWHM 3.5 px) the no-map error reads 1.69 times the actual scatter at sma 2–8 with cubic reads and about 1.0 elsewhere; bilinear reads give 4.30 at sma 2–8 and 15.2 at sma 1–2. With a variance map it reads 0.92–1.05 everywhere (research note, Table 4). The error is then conservative, not optimistic.
- **Converged, unregularised geometry.** The geometry term assumes that the fit zeroed the harmonics. Stop code 2 rings satisfy this only approximately. The outer and central regularisation damp the geometry steps, so the geometry responds less than assumed and the term over-reports; this is not calibrated.
- **Correlated pixel noise** (resampled coadds) is not modelled. With Gaussian-smoothed white noise of correlation length 0.5 and 1 px, the fixed-geometry part reads 0.85 and 0.56 of the actual scatter at large sma, and 0.77 and 0.38 at small sma. A per-pixel variance map does no better (0.82 and 0.52), because it says nothing about covariance (research note, section 5). A user-supplied noise-correlation kernel is future work.
- **Rings are treated as independent.** Inner rings less than about 2 px apart share pixels, so their errors are correlated.
- **Inner rings and unsettled rings over-report** (60 noise draws per case, no variance map; `outputs/benchmark_prepaper_fixes/u7/item9/`). Below sma 3 px the geometry term dominates: up to 8.09 times the actual scatter with cubic reads and 61.4 with bilinear; median over those rings 43 times (17 with half the image masked and the median integrator). Edge-cut rings at sma 38 and 42 read 4.43 and 10.2 with in-loop ISOFIT (1.6 and 1.66 by default); a thin galaxy (eps 0.8) in eccentric anomaly 3.98 at the median over sma 3–30; the median integrator on a half-masked image 1.65 beyond sma 30. The column is conservative there, never optimistic.
- **Half rings.** The geometry term can be large (up to twice the fixed-geometry error on single rings): the centre is poorly constrained there, and that is real.
- **Multi-band rows** do not carry the column yet: the geometry is fitted jointly, and its response differs band by band (`docs/10-multiband.md`).

**Cost.** On 1.6.0, before the shorter routine of 1.8.0, single-band fits took 8.6–11.5 % longer (median of five alternating runs; `outputs/benchmark_prepaper_fixes/u4/timing_summary.out`), within the 15 % budget for a column computed by default, so there is no switch. See `docs/04-architecture.md`, "Gradient error and ring statistics".

## Forced and Template Modes

### Template-based forced (`template`)

- Accepts results dict, FITS path, or list of isophote dicts.
- Sorts template by `sma`.
- Reuses each template isophote geometry at its own SMA.
- Handles `sma == 0` via `fit_central_pixel`.
- A template given as a results dict, or since 1.2.4 as a FITS/ASDF path, keeps the `sampling_switch_sma` of the fit that produced it.
- Forced rings share the sampling kernel and the harmonic and gradient measurement with regular mode, but their intensity is reduced differently and several settings do not apply; see `docs/04-architecture.md`, "Forced Photometry Contract".

## First isophote of very flat galaxies

Research record: `docs/publication/reference/2026-12-04-edge-on-isophotes.md` (mechanism, mathematics, the options tested and the numbers below).

**Mechanism.** Without a variance map the gradient error comes from the scatter of the ring's own samples about their mean. On a trial ellipse much rounder than the galaxy that scatter is the galaxy crossing the ring, not noise. To first order the relative gradient error is `D / (2 * astep * sqrt(N))`, where `D` is a distance between the trial and the true shape, `D^2 = (ln(q_trial / q_true))^2 + (2 sinh|ln q| * dPA)^2 + (2 d_minor / b)^2 + (2 d_major / a)^2` (q = 1 − eps, `b` and `a` the minor and major axis, `d_minor`, `d_major` the centre offsets along them). The test `relative error < maxgerr` therefore passes only when `D < 2 * maxgerr * astep * sqrt(N)` (0.8 at sma 10, N = 64), whatever the signal-to-noise: from the default start (eps 0.2) a galaxy of eps 0.7 or more is outside, and the fit stops after two iterations before the update, which converges from there when the test is skipped, can walk in. With a variance map the error is the pixel noise and the test does what its name says. A second fault, the comparison ring left unclipped while the current ring was clipped, flipped the gradient's sign on round trial rings over thin disks (eps ≥ 0.9); 1.6.0 clips both rings the same way. The noise-based replacement of the gradient error without a variance map (option B9 of the study) was declined: it changes every fit.

**Moment rescue (1.6.0).** After the anchor, the retries and the probes have failed (and only when `max_retry_first_isophote > 0`), `_shared._first_isophote_moment_rescue` refits the first ring at `sma0`, then at `2 * sma0` (skipped beyond `maxsma`), from the shape given by `_shared._second_moment_shape`:

- the level is the 90th percentile of the image on a circle of radius `sma` about the starting centre (nearest-pixel samples inside the image, masked and non-finite ones dropped; at least 8): on an elongated galaxy the brightest samples of that circle are its crossings of the major axis, near the isophote of semi-major axis `sma`;
- the region is the set of pixels at or above the level in a box of half-size `2 * sma`, 8-connected to the centre pixel. Masked and non-finite ("blocked") pixels connect the region, so a masked core or a trail across the galaxy does not cut it, but enter the moments only where their point reflection about the centre is in the region (this restores a masked tip or side); the centre pixel must belong to the region, which needs at least 5 pixels;
- the unweighted second moments of the region about the starting centre, minus the 1/12 px² of a pixel's own extent, give q = sqrt(λ₂/λ₁) and the PA of the major eigenvector; eps is clipped to [0.05, 0.95].

The estimate is a start, not a measurement: on the synthetic suite it is within −0.040 to +0.016 of the true eps for single components without PSF, about 0.05 low with a 3-px PSF and down to −0.395 for bulge plus disk (study, exp08b, prototype estimator); the fit then corrects it. Every attempt goes into `first_isophote_retry_log` with `method="second_moments"`; a success sets `first_isophote_moment_rescue` and warns `FIRST_ISOPHOTE_MOMENT_RESCUE`. Multi-band takes the moments from the reference band and refits with the joint fitter. A fit that succeeds earlier never reaches the rescue and is unchanged. The rescue has no test that the source is a galaxy, and none is planned: on images without one it fitted a satellite trail through the centre (median eps 0.950 over 45 good rings) and a cosmic-ray track (0.949 over 43), while pure noise, flat images and a sky ramp still fail (`outputs/benchmark_prepaper_fixes/u7/item9/rescue_attack.log`). The flag `first_isophote_moment_rescue` is what a pipeline should check. On 1.6.0 (`outputs/benchmark_prepaper_fixes/u5/`): synthetic flat galaxies without a variance map, failures 208 → 0 and good fits 77 → 284 of 288; multi-band 165 → 0 and 120 → 285; 240 normal galaxies identical ring for ring; 8 real edge-ons 4 → 0 failures, 20 flat SGA-2020 galaxies 3 → 0.

**Thin rings.** `minor_axis_below_one_pixel` is set on every row where `sma * (1 - eps) < 1` (the fitted eps; always on the central pixel). With bilinear reads such a ring cannot resolve the light across the disk; its samples near the minor axis average disk and sky, and the fit is pulled round. On exponential disks fitted from the truth with polar-angle sampling (eps 0.7–0.95, noise-free and S/N 200), eps is low by 0.210–0.258 for a true minor axis below 0.5 px and by 0.014–0.042 at 0.5–1 px, and the flagged rings are low by 0.159–0.174 at the median (`outputs/benchmark_prepaper_fixes/u5/thin_ring_bias.log`; eccentric anomaly is similar except at eps 0.95, where it is 0.066 below 0.5 px). The flag does not change the fit.

**Sampling.** Polar-angle sampling, the default, places few samples on the outer major axis of a thin ring (9 % of them on its outer half at eps 0.9, against 66 % in eccentric anomaly; study, exp07) and weights the fit towards the minor axis. On real edge-on isophotes, which are not ellipses, that choice decides the reported eps: on 8 real edge-ons the median |eps − catalogue| is 0.096 with the default and 0.025 with `use_eccentric_anomaly=True` (1.6.0, `outputs/benchmark_prepaper_fixes/u5/real_edge_on_after.log`). The user guide recommends eccentric anomaly for edge-on systems; it is not the default because it changes normal fits too (study, section 6.3).

## Stop Codes

Current `isoster` fitting emits:

- `0`: success
- `1`: too many flagged points
- `2`: max-iteration fallback (best-so-far geometry)
- `3`: an iteration ran out of usable samples (the row reports the best earlier iteration, if any)
- `-1`: gradient-related failure; also an invalid central pixel (`sma = 0` row masked, non-finite, or outside the image)


Canonical user-facing reference: `docs/01-user-guide.md`.

## Current Caveats

- Since 1.4.1 the read, masking, clipping and five-term fit of each iteration run in one compiled routine (`numba_kernels.ring_iteration`) when numba is installed and the ring is sampled in polar angle. It solves the normal equations where the separate functions use an SVD-based solve without a variance map (with one they also solve the weighted normal equations, with the sums in another order), so the two agree to rounding (median shift 1e-13 of the reported errors), not bit for bit. A fit therefore depends at that level on whether numba is installed, as it already did in 1.4.0 through the smaller kernels. The two keep the same samples and clip them by the same rule: at 20 000 random ellipses on both sides of a mask edge, bilinear and cubic, the kept samples are identical, before and after 1.6.0's mask change, and so are the clipped ones at about 9 400 ellipses per setting (`outputs/benchmark_prepaper_fixes/u7/fix8/sample_rule_check*.log`, `clip_rule_check.log`). Only the solve differs. On rings that have not settled (outer rings whose geometry still jumps between iterations, inner rings of a few samples, rings that oscillate between two states, stop code 2) the iteration amplifies that difference, and the rings fitted after them start from the geometry they reached: an image changed in its 13th digit moves those rings as the change of routine does. The review measured 930.0 with numba against 309.9 without on a half-masked ring at sma 0.69 (on the pre-release code), and in 1.6.0 a stop-code-2 ring at sma 4.24 of a half-masked image reads 486.34 with numba against 485.28 without, its centre 0.03 px apart (`first_divergence.log`). See `docs/04-architecture.md`, "Compiled ring iteration".
- Since 1.8.0 the gradient rings, the harmonic fit of one order and the spline filter of the image are compiled as well, and agree with the separate functions to rounding in the same way. The compiled spline filter also serves multi-band fits and eccentric-anomaly sampling, so a cubic fit in any mode now differs in the last digits from 1.7.0 when numba is installed; without numba every result is that of 1.7.0 bit for bit, except with `fix_pa` or the central regularization, where an error was corrected (12 configurations, 40 SGA-2020 cutouts, `docs/publication/reference/2026-12-25-tuned-kernels.md`).
- Since 1.8.0 the default single-band fit also runs its whole iteration loop compiled (`ring_loop.ring_loop`), with the same numbers as the Python loop: on 40 SGA-2020 cutouts and 25 sets of options, the same stop codes and iteration counts, and values equal to the last one or two bits. Two smaller steps changed with it: the search for the pixels that fill masked holes (same pixels as SciPy's) and the calculation of `intens_err_with_geometry` for the mean (equal to 1e-9 or better).
- Since 1.5.1 the multi-band fit has the same kind of routine (`numba_kernels_mb.joint_ring_iteration`) on its default path (shared validity, one mask for all bands, joint solve with co-fitted intercepts). The separate joint fit already solved the normal equations, so only the order of the sums changes; results agree with 1.5.0 to rounding and a multi-band fit likewise depends at that level on whether numba is installed. Since 1.5.2 its clipping, its gradient rings and its harmonics are compiled too: the first two exactly (their sums are taken in NumPy's order), the harmonics to rounding. Since 1.8.0 the default multi-band fit runs its whole iteration loop compiled (`ring_loop_mb.joint_ring_loop`), with the numbers of its Python loop; the joint solve adds its sums in yet another order, so results agree with 1.7.0 to rounding. See `docs/04-architecture.md`, "Compiled multi-band iteration" and "Compiled multi-band loop".
- Central regularization uses `previous_geometry` propagated by regular `fit_image` outward/inward growth when enabled.
- In `compute_gradient`, both linear and multiplicative growth use `/ delta_r` normalization (where `delta_r = step` for linear or `sma * step` for multiplicative).
- `build_isoster_model` filters on `sma > 0` and drops rows with non-finite intensity/geometry values, but does not filter by stop-code quality. It does ignore, with a warning, the harmonics of any ring whose summed amplitude Σₙ √(aₙ² + bₙ²) is ≥ 1 (1.1.2): such a ring can set Δr/r ≥ 1, a corrected radius ≤ 0 that draws the central intensity in the outskirts. Linear interpolation between rings below the bound stays below it, so every pixel keeps a positive radius.
- In a regular fit, harmonics are reported only for rings with stop code 0 or 2, in every harmonic mode; any other ring stores 0.0 for `a_n`, `b_n` and their errors (a ring that stops with code 1 on its first iteration has no harmonic keys and no geometry-error keys at all). Forced photometry instead stores the measured value, or `NaN` for a ring or order it cannot measure, and does not apply the `maxgerr` rule of the next item. Before 1.1.2, single-band in-loop ISOFIT (`simultaneous_harmonics=True`, `isofit_mode='in_loop'`) kept the joint-fit values of a ring that then failed. Those values were divided by `sma * |gradient|` with a gradient the fit could not measure (stop −1), so they were large (median amplitude 0.21 on twelve SGA-2020 galaxies), and the renderer turned them into outer-zone residuals of 50–670 σ.
- Since 1.2.0 a converged ring also stores zero harmonics when the relative gradient error of its stored iteration exceeds `maxgerr` or is undefined. Such rings reach stop 0 or 2 by three routes: `permissive_geometry=True` accepts a ring whose gradient error cannot be computed, the fitter tolerates one exceedance before stopping, and inward rings skip the test. Their `a_n`, `b_n` were divided by a gradient the fit did not measure. On the round-2 mocks this affects 1.5–2.3 % of converged rings and makes no model worse; on SGA-2020 it removes the outer-zone loss of `permissive_geometry` against the default (14.5 % → 1.8 % of galaxies). The `a_n_err` columns tell a zeroed ring from a measured one: a zeroed ring has `a_n = b_n = 0` with zero errors, while a measurement has non-zero errors (the one exception is an in-loop ISOFIT ring with exactly as many samples as parameters, which stores measured `a_n`, `b_n` with zero errors). Record: `docs/publication/reference/2026-10-21-noise-harmonics-withholding.md`.
- Since 1.2.1 `build_isoster_model` solves each pixel's radius r = R(r) (its elliptical radius in the geometry interpolated at r) with three fixed-point steps from the outer ring's geometry and then bisects, on [0, sma_max], every pixel those steps leave inconsistent by more than 0.1 px. Before, the steps oscillated where the geometry twists (bars, bulge-to-disk transitions) and left such pixels at a radius no ring passes through: on SGA-2020 spirals 20 % of the inner zone, which drew spiral cores at 2.05 sigma where photutils' renderer drew the same fit at 1.45 (issue 2). The isoster fit's spiral cores now read 1.28 sigma; on the round-2 S4G mocks the whole-aperture truth RMS is lower by more than 2 % on 49 % of models and higher on 0.8 %. Other pixels are unchanged; the render takes 1.5-2.8 times as long (median 2.0 on eight SGA spirals). Record: `docs/publication/reference/2026-10-21-renderer-radius-solve.md`.
- Since 1.2.2 the thresholds of that radius solve are one keyword, `radius_tolerance` (default 1e-4 px), in place of the fixed 0.1 px (fixed-point convergence and consistency) and 0.01 px (bisection); the harmonic angle is evaluated in the frame of the solved radius. A radius off by 0.1 px is an intensity off by 0.1 times the local gradient per pixel, which is not small in a galaxy core (GitHub issue 1). On 12 round-2 S4G inputs (`samp_cubic_ea`, log-linear, harmonics on) the 1.2.1 model differed from a 1e-9 px solve by 0.15 % (median) and up to 0.47 % of the model RMS; at 1e-4 px the difference is 4e-4 % (median) and at most 7e-4 %, and the median render time went from 0.008 to 0.012 s. On a sample of the round-2 mocks rescored against the truth (8 galaxies per sample, `samp_cubic_ea`, log-linear, harmonics on, full aperture) the median truth RMS went from 0.588 to 0.540 % on S4G (48 inputs; lower by more than 2 % on 54 %, higher on 15 %) and from 0.609 to 0.542 % on Huang2013 (72 inputs; 36 % and 3 %); the outer zone did not change. The full rescore of those isoster 1.0.0 fits (0.516 to 0.450 % on all 1,800 S4G inputs, 0.580 to 0.568 % on all 837 Huang2013 inputs) is in `docs/publication/reference/2026-11-29-round2-rescore-1-2-2.md`; the fits re-made with isoster 1.7.0 are scored in `docs/publication/reference/2026-12-05-round2-mock-accuracy-1-7-0.md`. Where rings cross, several radii are consistent and the solve returns one of them.
- Since 1.2.2 `flag_cross` is a geometric test (GitHub issue 2): ring i is flagged when ring i-1 is not entirely inside it, found by expressing the inner boundary in the outer ring's frame. The earlier test (centre shift above half the semi-major axis, or decreasing area) missed rings that intersect through a small shift or a rotation, and flagged nested rings with a large shift. Rings that only touch are not flagged; the boundary is sampled at 720 points, so a crossing shallower than about 1e-5 of the radius can be missed.
- Since 1.2.0 `build_isoster_model` draws harmonic order n of a ring only where its amplitude signal-to-noise √(aₙ² + bₙ²) / √((σ_aₙ² + σ_bₙ²) / 2) is at least `harmonic_min_snr` (default 2; 0 draws all). About half the converged ring-orders of the round-2 mocks are below 2. On noisy mocks the cut lowers the outer-zone RMS against the truth by 6–11 % (median) and keeps bars (S4G inner and mid zones unchanged); on SGA-2020 the residuals are unchanged, since pixel noise dominates the outskirts. The profile is not changed. An order whose errors are missing (profiles written without them) is drawn uncut, with a warning. Record: `docs/publication/reference/2026-10-21-noise-harmonics-withholding.md`.
- Since 1.4.0 the stored harmonics are divided by a gradient measured for that purpose, a centred difference on the reported ellipse, and no longer by the fit's own one-sided gradient; see [Gradient of the harmonic normalization](#gradient-of-the-harmonic-normalization) below. The fit's own gradient is unchanged: a one-sided (outward) difference between `sma` and the next radius step, as in photutils.
- `build_isoster_model` unwraps the position angle with period π before interpolating it over `sma`, and negates the odd-order harmonic coefficients (`a3, b3, a5, ...`) of every ring the unwrap rotated by an odd number of half-turns, because `sin(nθ)` and `cos(nθ)` change sign under `pa + π` for odd `n` while the ellipse does not. Before 1.1.1 the coefficients were not negated, so one `pa` jump larger than π/2 between consecutive rings (typically the sub-pixel inner rings of a round galaxy) rendered the `m = 3` term with the wrong sign over the rest of the galaxy. Even orders are invariant and untouched.
