# Algorithm and Implementation Notes

This document describes the behavior of the current code path in `isoster/sampling.py`, `isoster/fitting.py`, and `isoster/driver.py`.

## Pipeline Overview

Regular mode in `fit_image` (`isoster/driver.py`) runs:

1. Central pixel estimate (`fit_central_pixel`).
2. First free-geometry isophote at `sma0` (`fit_isophote`).
3. Optional inward growth until `max(minsma, 0.5)`, but only when the anchor isophote stop code is acceptable (`0`, `1`, or `2`).
4. Outward growth until `maxsma`.
5. Optional CoG attachment (`compute_cog`) in regular mode.

The inward-first execution order is unconditional. It lets the outer-region
regularization feature build an inner reference before outward growth starts,
while the returned `results["isophotes"]` list is still assembled in ascending
SMA order.

Mode selection priority is:

1. `template` provided (e.g., results dict, FITS path, or isophote list).
2. Regular mode.

(`template_isophotes` is deprecated and will be removed in a future version.)

## Sampling and Angle Spaces

`extract_isophote_data` uses `map_coordinates` to sample intensities along ellipse coordinates computed by `compute_ellipse_coords`.

Sampling density:

- `n_samples = max(64, int(2*pi*sma))`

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
   - stop code `3` when `len(intens) < 6`.
4. Fit first/second harmonics by least squares.
5. Compute radial gradient using offset SMA sampling.
   - **Lazy Evaluation**: If `use_lazy_gradient=True`, the gradient is evaluated only
     on iteration 0 and reused for subsequent iterations. It is re-evaluated if
     convergence stalls (3 iterations without amplitude improvement). Measured on the
     reference fit: **60 gradient evaluations against 414** for the classical path, a
     median wall-clock saving of 24% (IQR 23.0-24.1%) over eighteen sessions. The
     iteration count is unchanged; the saving is in sampling passes per iteration.
     See `docs/technical/1.3-why-fast.md`, whose numbers are produced and checked by
     `benchmarks/draft_timings/`.
6. Apply gradient quality checks (outward mode only):
   - uses `maxgerr`, sign checks, and a two-strike `lexceed` rule before stop code `-1`.
7. Compute dominant harmonic amplitude and geometry correction target.
8. Track the best geometry by minimal `effective_amp = abs(max_amp) + regularization_penalty`.
9. Converge when `abs(max_amp) < conver * convergence_scale * effective_rms` and `i >= minit`.
   - **Noise Floor**: If `sigma_bg` is provided, `effective_rms = max(rms, sigma_bg / sqrt(N))`. This prevents overfitting noise-induced asymmetries in LSB regions.
10. If iterations reach `maxit` without convergence, return best-so-far geometry with stop code `2`.

On convergence, optional blocks are attached:

- parameter errors (`compute_errors=True`)
- higher-order harmonics (`compute_deviations=True`, sequential or simultaneous)
- aperture metrics (`full_photometry=True`)

## Geometry Update Mapping

The dominant first/second harmonic term selects the parameter update:

- max index `0` (`A1`) -> center shift (minor-axis direction component).
- max index `1` (`B1`) -> center shift (major-axis direction component).
- max index `2` (`A2`) -> position-angle update.
- max index `3` (`B2`) -> ellipticity update with bounds/wrap handling.

Constraint flags (`fix_center`, `fix_pa`, `fix_eps`) zero the corresponding harmonic terms in the dominance selection step.

## Safety and Damping
- **Gradient SNR Damping**: If the local radial gradient is noisy ($SNR < 3$), the iteration step size (`geometry_damping`) is dynamically reduced to prevent overfitting the noise floor.
- **Step Clipping**: Hard limits (`clip_max_shift`, `clip_max_pa`, `clip_max_eps`) restrict the maximum geometry update per iteration. This prevents runaway divergence when the model temporarily evaluates across an image defect or extreme noise.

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

**Gradient error** (WLS): `σ_grad = sqrt(Var(mean_c) + Var(mean_g)) / Δr` where `Var(mean) = Σσ²_i / N²`.

**Intensity error** (WLS): `intens_err = sqrt(Σσ²_i / N²)` (exact variance of the mean).

The OLS path is byte-identical when `variance_map=None`. All WLS branches are gated by `if variances is not None`.

The WLS error propagation above was cross-checked against the autoprof variance-map derivation (internal review record, not part of the public docs tree).

## Forced and Template Modes

### Template-based forced (`template`)

- Accepts results dict, FITS path, or list of isophote dicts.
- Sorts template by `sma`.
- Reuses each template isophote geometry at its own SMA.
- Handles `sma == 0` via `fit_central_pixel`.

## Stop Codes

Current `isoster` fitting emits:

- `0`: success
- `1`: too many flagged points
- `2`: max-iteration fallback (best-so-far geometry)
- `3`: too few points
- `-1`: gradient-related failure


Canonical user-facing reference: `docs/01-user-guide.md`.

## Current Caveats

- Central regularization uses `previous_geometry` propagated by regular `fit_image` outward/inward growth when enabled.
- In `compute_gradient`, both linear and multiplicative growth use `/ delta_r` normalization (where `delta_r = step` for linear or `sma * step` for multiplicative).
- `build_isoster_model` filters on `sma > 0` and drops rows with non-finite intensity/geometry values, but does not filter by stop-code quality. It does ignore, with a warning, the harmonics of any ring whose summed amplitude Σₙ √(aₙ² + bₙ²) is ≥ 1 (1.1.2): such a ring can set Δr/r ≥ 1, a corrected radius ≤ 0 that draws the central intensity in the outskirts. Linear interpolation between rings below the bound stays below it, so every pixel keeps a positive radius.
- Harmonics are reported only for rings with stop code 0 or 2, in every mode; any other ring stores 0.0 for `a_n`, `b_n` and their errors. Before 1.1.2, single-band in-loop ISOFIT (`simultaneous_harmonics=True`, `isofit_mode='in_loop'`) kept the joint-fit values of a ring that then failed. Those values were divided by `sma * |gradient|` with a gradient the fit could not measure (stop −1), so they were large (median amplitude 0.21 on twelve SGA-2020 galaxies), and the renderer turned them into outer-zone residuals of 50–670 σ.
- Since 1.2.0 a converged ring also stores zero harmonics when the relative gradient error of its stored iteration exceeds `maxgerr` or is undefined. Such rings reach stop 0 or 2 by three routes: `permissive_geometry=True` accepts a ring whose gradient error cannot be computed, the fitter tolerates one exceedance before stopping, and inward rings skip the test. Their `a_n`, `b_n` were divided by a gradient the fit did not measure. On the round-2 mocks this affects 1.5–2.3 % of converged rings and makes no model worse; on SGA-2020 it removes the outer-zone loss of `permissive_geometry` against the default (14.5 % → 1.8 % of galaxies). The `a_n_err` columns tell a zeroed ring from a measured one: a measurement never has zero error. Record: `docs/publication/reference/2026-10-21-noise-harmonics-withholding.md`.
- Since 1.2.1 `build_isoster_model` solves each pixel's radius r = R(r) (its elliptical radius in the geometry interpolated at r) with three fixed-point steps from the outer ring's geometry and then bisects, on [0, sma_max], every pixel those steps leave inconsistent by more than 0.1 px. Before, the steps oscillated where the geometry twists (bars, bulge-to-disk transitions) and left such pixels at a radius no ring passes through: on SGA-2020 spirals 20 % of the inner zone, which drew spiral cores at 2.05 sigma where photutils' renderer drew the same fit at 1.45 (issue 2). The isoster fit's spiral cores now read 1.28 sigma; on the round-2 S4G mocks the whole-aperture truth RMS is lower by more than 2 % on 49 % of models and higher on 0.8 %. Other pixels are unchanged; the render takes 1.5-2.8 times as long (median 2.0 on eight SGA spirals). Record: `docs/publication/reference/2026-10-21-renderer-radius-solve.md`.
- Since 1.2.2 the thresholds of that radius solve are one keyword, `radius_tolerance` (default 1e-4 px), in place of the fixed 0.1 px (fixed-point convergence and consistency) and 0.01 px (bisection); the harmonic angle is evaluated in the frame of the solved radius. A radius off by 0.1 px is an intensity off by 0.1 times the local gradient per pixel, which is not small in a galaxy core (GitHub issue 1). On 12 round-2 S4G inputs (`samp_cubic_ea`, log-linear, harmonics on) the 1.2.1 model differed from a 1e-9 px solve by 0.15 % (median) and up to 0.47 % of the model RMS; at 1e-4 px the difference is 4e-4 % (median) and at most 7e-4 %, and the median render time went from 0.008 to 0.012 s. On a sample of the round-2 mocks rescored against the truth (8 galaxies per sample, `samp_cubic_ea`, log-linear, harmonics on, full aperture) the median truth RMS went from 0.588 to 0.540 % on S4G (48 inputs; lower by more than 2 % on 54 %, higher on 15 %) and from 0.609 to 0.542 % on Huang2013 (72 inputs; 36 % and 3 %); the outer zone did not change. The full rescore (0.516 to 0.450 % on all 1,800 S4G inputs, 0.580 to 0.568 % on all 837 Huang2013 inputs) is in `docs/publication/reference/2026-11-29-round2-rescore-1-2-2.md`. Where rings cross, several radii are consistent and the solve returns one of them.
- Since 1.2.2 `flag_cross` is a geometric test (GitHub issue 2): ring i is flagged when ring i-1 is not entirely inside it, found by expressing the inner boundary in the outer ring's frame. The earlier test (centre shift above half the semi-major axis, or decreasing area) missed rings that intersect through a small shift or a rotation, and flagged nested rings with a large shift. Rings that only touch are not flagged; the boundary is sampled at 720 points, so a crossing shallower than about 1e-5 of the radius can be missed.
- Since 1.2.0 `build_isoster_model` draws harmonic order n of a ring only where its amplitude signal-to-noise √(aₙ² + bₙ²) / √((σ_aₙ² + σ_bₙ²) / 2) is at least `harmonic_min_snr` (default 2; 0 draws all). About half the converged ring-orders of the round-2 mocks are below 2. On noisy mocks the cut lowers the outer-zone RMS against the truth by 6–11 % (median) and keeps bars (S4G inner and mid zones unchanged); on SGA-2020 the residuals are unchanged, since pixel noise dominates the outskirts. The profile is not changed. An order whose errors are missing (profiles written without them) is drawn uncut, with a warning. Record: `docs/publication/reference/2026-10-21-noise-harmonics-withholding.md`.
- `build_isoster_model` unwraps the position angle with period π before interpolating it over `sma`, and negates the odd-order harmonic coefficients (`a3, b3, a5, ...`) of every ring the unwrap rotated by an odd number of half-turns, because `sin(nθ)` and `cos(nθ)` change sign under `pa + π` for odd `n` while the ellipse does not. Before 1.1.1 the coefficients were not negated, so one `pa` jump larger than π/2 between consecutive rings (typically the sub-pixel inner rings of a round galaxy) rendered the `m = 3` term with the wrong sign over the rest of the galaxy. Even orders are invariant and untouched.
