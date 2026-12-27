# Configuration Reference

## Overview

`IsosterConfig` is a Pydantic model that defines all tunable parameters for the isophote
fitting algorithm. It contains 65 parameters organized into the 14 sections below, covering
geometry initialization, fitting control, quality control, output options, and advanced
algorithm modes.

Source: `isoster/config.py` (`IsosterConfig`)

Pydantic validation enforces type constraints, value ranges, and cross-parameter
consistency (e.g., `minit <= maxit`, `integrator='adaptive'` requires `lsb_sma_threshold`,
all `harmonic_orders >= 3`).

Since 1.6.0 the checks are stricter, in `IsosterConfig` and `IsosterConfigMB` alike:

- An unknown field is an error. A misspelt option used to be dropped without a word.
  Files written by an older version still load: the readers keep only known fields.
- Assignment after construction is validated as construction is, couplings included:
  `config.use_outer_center_regularization = True` turns on `geometry_convergence` with
  the same warning as passing it to the constructor.
- `fit_image` and `fit_image_multiband` check the configuration again when the fit starts.
  `config.model_copy(update=...)` is a Pydantic method that skips every check, so an invalid
  value set that way (`maxsma=inf`, `minit > maxit`, ...) used to reach the fit; it is now
  refused with the constructor's error, and couplings apply as they would there.
- `x0`, `y0`, `pa`, `minsma` and `maxsma` must be finite (`maxsma=inf` never ended).
- `harmonic_orders` may not repeat an order.

---

## Units and Conventions

Quantities in result dicts and per-isophote rows use the following units throughout:

| Quantity | Units | Notes |
|----------|-------|-------|
| `sma`, `minsma`, `maxsma`, `sma0` | pixels | Semi-major axis lengths. |
| `x0`, `y0` (and `x0_err`, `y0_err`) | pixels | Image center coordinates. |
| `pa` (and `pa_err`) | radians | `0 <= pa < pi`; QA figures display PA in degrees. |
| `eps` (and `eps_err`) | dimensionless | `0 <= eps < 1`. |
| `intens`, `intens_err`, `intens_err_with_geometry`, `rms` | image flux units | Same units as the input image pixels. `usable_fraction` (1.6.0) is dimensionless. |
| `a{n}`, `b{n}` (and errors) | dimensionless | Bender-style fractional-radius perturbations: raw harmonic amplitudes divided by `sma * \|gradient\|` (see the User Guide output reference for the sign convention). |
| `grad`, `grad_error`, `grad_harmonic` | flux per pixel | `grad`: the fit's radial intensity gradient `dI/da` (one-sided); `grad_harmonic`: the centred gradient that normalizes `a{n}`, `b{n}` (1.4.0); `grad_r_error` is dimensionless. |
| multi-band `rms`, `grad`, `grad_error` (no band suffix) | each band's noise (dimensionless) | 1.7.0, with `band_noise_normalization=True` (default): these pool the bands, so they are in units of each band's noise scale `s_b`; per-band columns (`intens_<b>`, `rms_<b>`, `grad_<b>`, ...) keep their band's flux units. With the switch off, mixed raw units as in 1.6.0. See `docs/10-multiband.md`. |
| `tflux_e`, `tflux_c`, `cog`, `cog_annulus` | image flux units | Integrated fluxes. |
| `npix_e`, `npix_c`, `ndata`, `nflag` | counts | Pixel/point counts. |

---

## Parameter Reference

### 1. Geometry Initialization

Initial ellipse geometry. When `x0` or `y0` is `None`, the middle of the pixel grid is used. Pixel centres sit at integer coordinates, so an image `w` pixels wide spans `-0.5` to `w - 0.5` and its middle is `(w - 1) / 2` (1.6.0; `w / 2` before, half a pixel off). The same rule applies to the multi-band fitter.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `x0` | `None` | `Optional[float]` | Initial center x coordinate. `None` uses `(image.shape[1] - 1) / 2`. |
| `y0` | `None` | `Optional[float]` | Initial center y coordinate. `None` uses `(image.shape[0] - 1) / 2`. |
| `eps` | `0.2` | `float` (0 <= eps < 1) | Initial ellipticity. |
| `pa` | `0.0` | `float` | Initial position angle in radians. |

**Interaction notes:**

- These values seed the first isophote at `sma0`. Subsequent isophotes inherit geometry
  from the previous converged fit.
- Template-based forced photometry uses geometry from the template, overriding these.
- When `fix_center=True`, `x0` and `y0` remain constant throughout the run.
  Similarly for `fix_pa` and `fix_eps`.

---

### 2. SMA Control

Semi-major axis stepping and bounds.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `sma0` | `10.0` | `float` (> 0) | Starting semi-major axis length in pixels. |
| `minsma` | `0.0` | `float` (>= 0) | Minimum SMA to fit. Set > 0 to skip central region. |
| `maxsma` | `None` | `Optional[float]` (> 0) | Maximum SMA. `None` uses `max(image_height, image_width) / 2`. |
| `astep` | `0.1` | `float` (> 0) | Step size for SMA growth. |
| `linear_growth` | `False` | `bool` | If `True`, `sma_next = sma + astep`. If `False`, `sma_next = sma * (1 + astep)`. |

**Interaction notes:**

- The driver fits at `sma0` first, then grows inward from `sma0` to
  `max(minsma, 0.5)`, then outward to `maxsma`.
- When `minsma <= 0.0`, a central pixel (SMA=0) result is prepended automatically.
- Geometric growth (default) gives denser sampling near the center and sparser sampling
  at large radii. Linear growth gives uniform spacing.
- Validated: `maxsma >= minsma` when both are specified (a smaller `maxsma` is an error).

---

### 3. Fitting Control

Iteration limits and convergence criteria.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `maxit` | `50` | `int` (> 0) | Maximum iterations per isophote. |
| `minit` | `6` | `int` (> 0) | Iterations before the convergence test is first applied; `minit + 1` iterations run before a ring can converge (see the notes below). |
| `conver` | `0.05` | `float` (> 0) | Convergence threshold: `max_harmonic_amplitude / rms`. |
| `convergence_scaling` | `'sector_area'` | `str` | Scale convergence threshold with SMA. Options: `'none'`, `'sector_area'`, `'sqrt_sma'`. |
| `sigma_bg` | `None` | `Optional[float]` (> 0) | Explicit background noise level per pixel (sigma), in image units. `IsosterConfigMB` (1.7.0) also takes one value per band, a list in band order or a `{band: value}` dict, each in its band's units; a single number is the same raw value in every band. |
| `use_lazy_gradient` | `True` | `bool` | Enable Lazy Gradient Evaluation (Modified Newton Method). |

**Interaction notes:**

- Convergence is declared when the largest harmonic amplitude drops below
  `conver * rms * scale_factor`, where `scale_factor` depends on `convergence_scaling`.
- When `sigma_bg` is provided, it is a lower bound on the ring's scatter in the
  convergence test: `effective_rms = max(rms, sigma_bg)`. Interpolated samples scatter
  less than the pixel noise, so `rms` dips below it and the test would chase
  asymmetries the noise cannot resolve. Before 1.6.0 the bound was
  `sigma_bg / sqrt(N)`, an error of the mean, which a per-sample scatter rarely falls
  below: the floor acted only on a few of the brightest rings (review C20). On the mocks below it now takes fewer
  iterations (mean 7.87 to 7.47 on rings with signal to noise above 3) with the same
  geometry there; on the faintest rings the ellipticity error went from 0.0125 to 0.0099.
- Without a variance map, `sigma_bg` is also a floor on the noise behind these errors
  (1.6.0): `sigma_bg` on the scatter in `intens_err` (single-band and multi-band alike);
  `sigma_bg**2` on the per-pixel noise behind the single-band `intens_err_with_geometry`;
  `sigma_bg**2` on the residual variance that scales the geometry errors (`x0_err`,
  `y0_err`, `eps_err`, `pa_err`) and the higher-harmonic errors of in-loop ISOFIT
  (`simultaneous_harmonics=True`, `isofit_mode='in_loop'`). It does **not** floor the
  default higher-harmonic errors (`a3_err`, `b3_err`, `a4_err`, `b4_err`, ...), which come
  from a separate fit of each order after the ring has converged, nor the errors of
  post-hoc ISOFIT (`isofit_mode='original'`) or of the harmonics in forced photometry
  (`fitting.compute_deviations` and `fit_higher_harmonics_simultaneous` take no floor). In
  multi-band the same holds: the default `independent` harmonic errors are not floored, the
  `shared` and `simultaneous_*` ones are. On Sersic mocks with pixel noise 1 and `sigma_bg = 1` (`outputs/benchmark_prepaper_fixes/u3/f_sigma_bg_floor.py`), the spread of the reported intensity over 150 noise draws was 1.78 times the median reported `intens_err` without the floor and 1.39 times with it (cubic reads; bilinear 1.96 and 1.12). With a variance map the map is the noise and
  `sigma_bg` floors no error.
- Multi-band (1.7.0): with one `sigma_bg` per band, each band's errors are floored at its own
  value and the convergence test, which pools the bands, at `sqrt(Σ w_b σ_b² / Σ w_b)` (the
  reference band's value under `harmonic_combination='ref'`). Under
  `band_noise_normalization` the values are divided by each band's noise scale together
  with the image, so the floors act as in raw units.
- `use_corrected_errors=True` (default) includes the radial gradient uncertainty term
  in the geometric error formulas. This correctly inflates error bars in LSB regions
  where gradient measurement is uncertain, preventing the reported "false confidence"
  of standard residual-based methods.
- `'sector_area'` (default) matches photutils behavior and eliminates most stop=2
  failures at outer isophotes. The scale factor grows with SMA.
- `'none'` uses a constant threshold (legacy behavior).
- `'sqrt_sma'` multiplies by `sqrt(sma)`.
- `use_lazy_gradient=True` (default) calculates the radial gradient only on the first
  iteration and reuses it for subsequent iterations. This is measured: on the reference fit the lazy path performs **61 gradient evaluations against 423** for the classical path, with a median wall-clock saving of $21\%$ (IQR $20.0$–$21.6\%$) across eighteen sessions (isoster 1.7.0; in 1.8.0 the saving is smaller, roughly 10% in a rough measurement). See [`technical/1.3`](technical/1.3-why-fast.md); the figures are produced by `benchmarks/draft_timings/` and checked against its committed archive.
  The gradient is re-evaluated if convergence stalls for 3 iterations. Note this is a
  fast *approximation*, not an exact reformulation: converged geometries differ from
  the `use_lazy_gradient=False` reference, negligibly at high S/N but by up to
  $2.5\sigma$ on the worst isophote at $S/N = 10$.
- `minit` is not the smallest number of iterations: The test is `i >= minit` with `i` counted from zero, so `minit + 1` iterations run before a ring can converge (7 with the default); photutils tests `i >= minit - 1` and runs `minit`. Lowering it saves little
  time, because the default update changes one geometry parameter per iteration and needs
  about seven iterations anyway: on 40 SGA-2020 cutouts `minit=1` gave 6.7 iterations per ring
  against 8.2 (run time x0.89) and changed the stop code of 88 of 2,402 rings; see
  `docs/publication/reference/2026-12-02-speed-review.md`.
- Validated: `minit <= maxit`.

---

### 4. Geometry Update Control

Controls how geometry corrections are applied during iteration.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `geometry_damping` | `0.7` | `float` (0 < d <= 1) | Damping factor for geometry corrections. Each correction is multiplied by this value. |
| `geometry_update_mode` | `'largest'` | `str` | `'largest'`: update only the parameter with the largest harmonic amplitude (coordinate descent). `'simultaneous'`: update all four parameters each iteration. |
| `clip_max_shift` | `5.0` | `Optional[float]` (> 0) | Maximum allowed center shift (pixels) per iteration. `None` to disable. |
| `clip_max_pa` | `0.5` | `Optional[float]` (> 0) | Maximum allowed PA change (radians) per iteration. `None` to disable. |
| `clip_max_eps` | `0.1` | `Optional[float]` (> 0) | Maximum allowed ellipticity change per iteration. `None` to disable. |
| `geometry_convergence` | `False` | `bool` | Enable secondary convergence based on geometry stability. Set to `True` automatically (with a `UserWarning`) when `use_outer_center_regularization=True`. |
| `geometry_tolerance` | `0.01` | `float` (> 0) | Threshold for geometry convergence metric. |
| `geometry_stable_iters` | `3` | `int` (>= 2) | Consecutive stable iterations required for geometry convergence. |
| `permissive_geometry` | `False` | `bool` | Enable photutils-style "best effort" geometry updates that continue even from failed fits. |

**Interaction notes:**

- `geometry_damping=0.7` is validated across 20 Huang2013 galaxies. Use `0.5` with
  `geometry_update_mode='simultaneous'` for stability. Use `1.0` for undamped legacy
  behavior.
- **Gradient SNR Damping**: `isoster` dynamically reduces `geometry_damping` in low surface brightness regions when the radial gradient is noisy (SNR < 3). This stabilizes the solver in the outer disk without affecting performance in high-S/N regions.
- **Step Clipping**: `clip_max_shift`, `clip_max_pa`, and `clip_max_eps` provide hard limits on per-iteration geometry changes. This prevents noise-induced "catastrophic jumps" that poison the geometry for all subsequent SMAs. These are safeguards and default values are relaxed enough to not interfere with real structural variations. In `'simultaneous'` mode the centre limit applies to the length of the whole shift vector and is `max(clip_max_shift, 0.05 * sma)`.
- `'largest'` mode (default) matches isofit/photutils coordinate-descent behavior.
  `'simultaneous'` updates x0, y0, PA, and eps every iteration, typically converging
  in fewer iterations but requiring lower damping.
- Geometry convergence declares success when
  `max(|delta_eps|, |delta_pa/pi|, |delta_x0/sma|, |delta_y0/sma|) < geometry_tolerance`
  for `geometry_stable_iters` consecutive iterations, even if the harmonic criterion is
  not met. This is a supplementary criterion useful for challenging outer isophotes.
- `permissive_geometry=True` always updates geometry from the latest fit, even when the
  fit failed. This prevents cascading failures where one bad isophote poisons all
  subsequent geometry propagation. `None` gradient errors are treated as acceptable.
- Both `geometry_update_mode` options respect `fix_center`, `fix_pa`, and `fix_eps`.

---

### 5. Quality Control

Sigma clipping and data quality thresholds.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `sclip` | `3.0` | `float` (> 0) | Symmetric sigma clipping threshold. |
| `nclip` | `1` | `int` (>= 0) | Number of sigma clipping iterations. `0` disables clipping. |
| `sclip_low` | `None` | `Optional[float]` | Sigma clipping threshold on the low side, given as a positive number of sigma. Overrides `sclip` on the low side when set. |
| `sclip_high` | `None` | `Optional[float]` | Sigma clipping threshold on the high side, given as a positive number of sigma. Overrides `sclip` on the high side when set. |
| `fflag` | `0.5` | `float` (0-1) | Maximum fraction of sigma-clipped sample points (masked points are removed during sampling and do not count). Exceeding this triggers stop_code=1. |
| `maxgerr` | `0.5` | `float` (> 0) | Maximum relative error in the local radial gradient. Exceeding this triggers stop_code=-1. A converged ring whose relative gradient error exceeds it (or is undefined) stores zero harmonics (1.2.0). |

**Interaction notes:**

- `fflag` only counts sigma-clipped points as flagged. Mask-excluded points are removed
  during sampling before the harmonic fit.
- For high-ellipticity galaxies (eps > 0.6), relax `maxgerr` to 1.0-1.2 to prevent
  excessive gradient-error failures.
- `sclip_low` and `sclip_high` enable asymmetric clipping, useful when bright sources
  contaminate one tail of the intensity distribution.
- Sigma clipping is applied every iteration within `fit_isophote` and once in forced
  photometry extraction.

---

### 6. Constraints

Fix individual geometry parameters during iterative fitting.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `fix_center` | `False` | `bool` | Fix center coordinates (x0, y0) during fitting. |
| `fix_pa` | `False` | `bool` | Fix position angle during fitting. |
| `fix_eps` | `False` | `bool` | Fix ellipticity during fitting. |

**Interaction notes:**

- Fixed parameters retain their initial values (from `x0`/`y0`/`eps`/`pa` config or
  inherited from the previous isophote) throughout all iterations.
- `fix_pa=True` with a free ellipticity: where the galaxy is elongated at right angles to
  the fixed PA, the best allowed shape is a circle, and the ring reports `eps = 0` at the
  fixed PA. Up to 1.7.0 such a ring, or a nearly round one that noise pushed below
  `eps = 0`, had its PA turned by 90° in spite of `fix_pa`, with stop code 0. On a round
  galaxy about half of the rings therefore report exactly `eps = 0`; their `eps_err` does not
  describe a value that sits on this limit.
- When all three are `True`, fitting becomes pure photometry extraction with
  predetermined geometry (still iterates for convergence unless using `template`).
- Constraints are respected by both `'largest'` and `'simultaneous'`
  `geometry_update_mode`.
- The curve-of-growth crossing flag (`compute_cog=True`) is computed from the ring
  geometry alone and does not read these switches; rings with fixed geometry never cross.

---

### 7. Eccentric Anomaly

Sampling mode for high-ellipticity isophotes.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `use_eccentric_anomaly` | `False` | `bool` | Step the eccentric anomaly (psi) uniformly instead of the position angle, distributing samples more evenly around an elongated ellipse. Recommended for edge-on and other very flat galaxies: on 8 real edge-on disks the median \|eps − catalogue\| was 0.096 with polar-angle sampling and 0.025 with this (user guide, "Very flat (edge-on) galaxies"). |
| `sampling_interpolation` | `"cubic"` | `str` | How ring samples are read from the image. `cubic` (default since 1.1.0): a prefiltered cubic B-spline computed once per image, exact at pixel centres and close to the profile between them. `bilinear` (default before 1.1.0): the four surrounding pixels, which overestimates a steep convex profile between pixel centres. On PSF-convolved mocks (harmonic-off log-linear models; both reads fitted with isoster 1.7.0) the cubic read halves the truth error of multi-component ellipticals (Huang2013, 1.267 → 0.618 %) and lowers that of barred disks by a quarter (S4G, 1.462 → 1.092 %), with no failures; it is more than 20 % worse on 2 of 2,637 inputs (4 in the isoster 1.0.0 fits, all on the noisiest images, where a cubic read being about 20 % noisier than a bilinear one outweighs its smaller bias). Cost: a one-time spline prefilter of the whole image, proportional to its area, and a dearer read of every ring sample (a 4 × 4 instead of a 2 × 2 pixel footprint). Since the compiled ring iteration of 1.4.1 made the rest of the fit faster, the prefilter is a large share of the difference on a large image, so fit cutouts rather than full mosaics (since 1.8.0 the prefilter is compiled and faster; the costs below were not re-measured). The measured costs on isoster 1.7.0 (whole-fit ratio, prefilter per megapixel) are in the technical chapter, §1.3.2 and §1.6.5, checked against `benchmarks/draft_timings/reference_timings.json`; the 1 to 3 % of a whole fit quoted for 1.1.0 was measured at the round-2 campaign medians (`docs/publication/reference/2026-10-11-round2-combined-summary.md`). Accuracy: the round-2 record on isoster 1.7.0 (`docs/publication/reference/2026-12-05-round2-mock-accuracy-1-7-0.md`). Multi-band fits read with the same kernel through `IsosterConfigMB.sampling_interpolation`. Non-finite pixels are excluded from the rings through the mask and replaced by their nearest finite neighbour before the prefilter, so a hole disturbs nearby rings no more than under a bilinear read (0.03 % against 0.15 % if it were zeroed). |
| `sampling_cubic_min_sma` | `0.0` | `float` | In `cubic` mode, rings with sma below this value (pixels) are still read bilinearly, which avoids spline ringing around a core sharper than the pixel grid. `0` uses cubic everywhere. |
| `sampling_cubic_max_sma` | `0.0` | `float` | In `cubic` mode, rings with sma above this value (pixels) are read bilinearly. A bilinear read averages the four surrounding pixels and carries about 20 % less noise than a cubic read (`benchmarks/exhausted/analysis/ring_noise_response.py`), with no bias where the profile is flat on the pixel scale. `0` keeps cubic out to the last ring. Needs a size prior; prefer the two self-contained triggers below. |
| `sampling_cubic_max_relative_rms` | `0.0` | `float` | In `cubic` mode, once the relative scatter of the samples along the ring, `rms / intens`, exceeds this value on two consecutive outward rings, every remaining outward ring is read bilinearly (one-way switch; inward rings are untouched). The ring's own statistics decide where noise outweighs the bilinear read bias, so no galaxy size is needed. `0.1` (per-sample signal-to-noise below 10) fires at a median 2.2 Re on the Huang2013 mocks and matches the 2 Re oracle. `0` disables. The fit result reports the switch radius as `sampling_switch_sma`. |
| `sampling_cubic_min_snr` | `0.0` | `float` | Alternative trigger for the same switch: the ring signal-to-noise `intens / intens_err` below this value on two consecutive outward rings (a ring with `intens <= 0` counts as below). `200` fires at a median 1.7 Re on the mocks with the same gain. `0` disables. Either trigger may be used; both on means whichever fires first. |

**Interaction notes:**

- When `True`, sampling steps psi uniformly. This is *more* even than stepping phi —
  the arc length per unit psi varies by a factor of `a/b` over the ellipse, against a
  larger variation per unit phi — but it is **not** uniform in arc length. Recommended
  for eps > 0.3.
- Harmonics are fitted in psi-space and the geometry update consumes those psi-basis
  coefficients **directly**; there is no conversion back to phi. That is the correct
  operation rather than an approximation, because the Jedrzejewski corrections are
  themselves derived from an eccentric-anomaly parametrisation. See
  [`03-algorithm.md`](03-algorithm.md) for the derivation.
- Affects both regular fitting and template-based forced photometry extraction.

**Sampling kernel notes (test before use on real data):**

- Every threshold quoted for `sampling_cubic_max_relative_rms` and `sampling_cubic_min_snr`
  was calibrated on the Huang2013 mocks (Gaussian noise, no contaminants, no variance
  map), where the ring signal-to-noise stays above 100 out to about 2 Re. Survey images
  (HSC, Legacy Surveys) reach that regime much earlier, so a threshold copied from the
  mocks may switch most of a real galaxy to bilinear reads. Run a few galaxies with the
  switch off and on, compare the `sampling_switch_sma` radii with the profiles, and pick
  the threshold from that comparison before enabling either trigger in production.
- With a `variance_map`, `intens_err` is the propagated per-pixel noise of the weighted
  fit, not the empirical scatter along the ring, so the signal-to-noise trigger then
  follows the variance map. Correlated noise in coadds makes that error optimistic. The
  scatter trigger always uses the empirical `rms`, which also contains real azimuthal
  structure (arms, bars, unmasked sources) and therefore fires earlier on such galaxies.
- Both triggers are one-way and outward only. A galaxy whose profile flattens into a
  bright, smooth envelope after the switch keeps bilinear reads there; set the threshold
  low enough that this happens only where the rings are genuinely noise-dominated.
- Rule of thumb for `sampling_cubic_min_snr`: a bilinear read is the better estimator of a
  ring once its relative bias is below about `0.55 / (S/N)`. The bilinear bias is a few
  tenths of a percent outside the core, which gives thresholds of 100–200 on the mocks;
  on survey images any value from 20 to 100 switches only where the noise already exceeds
  that bias several times over, and a value that is too low costs at most cubic's +20 %
  ring noise over the part of the galaxy that stays cubic. Lowering the threshold never
  made any zone worse than plain cubic on the mocks.
- `build_isoster_model()` auto-detects whether eccentric anomaly was used from the
  isophote dicts (the value of the `'use_eccentric_anomaly'` key, which free-fit and
  forced-photometry rows both carry). Can be overridden explicitly.

---

### 8. Higher-Order Harmonics / ISOFIT

Controls for simultaneous harmonic fitting following Ciambur (2015).

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `simultaneous_harmonics` | `False` | `bool` | Enable true ISOFIT simultaneous harmonic fitting. |
| `harmonic_orders` | `[3, 4]` | `List[int]` | Harmonic orders to fit. All values must be >= 3. |
| `isofit_mode` | `'in_loop'` | `str` | ISOFIT algorithm variant: `'in_loop'` or `'original'`. |

**Interaction notes:**

- When `simultaneous_harmonics=False` (default), higher-order harmonics (a3, b3, a4, b4,
  etc.) are fitted post-hoc after geometry convergence. Orders 1-2 are always used
  internally for geometry updates. The stored harmonics are measured on the samples and
  gradient of the best iteration, the one whose geometry and intensity the ring reports
  (1.2.4; earlier versions used the last iteration's samples).
- When `simultaneous_harmonics=True`, higher-order harmonics are fitted jointly with
  geometry harmonics inside the iteration loop. This accounts for cross-correlations and
  yields cleaner RMS estimates.
- `isofit_mode='in_loop'` fits all orders simultaneously inside the loop (more
  aggressive). `isofit_mode='original'` matches Ciambur (2015): 5-parameter fit inside
  the loop for geometry, then simultaneous post-hoc fit for higher orders; that post-hoc
  fit runs only when `compute_deviations=True`. `isofit_mode` is only meaningful when
  `simultaneous_harmonics=True`.
- In every mode, harmonics are reported only for rings with stop code 0 or 2 whose
  relative gradient error is within `maxgerr`; other rings store 0.0 for `a_n`, `b_n`
  and their errors. (Before 1.1.2, `in_loop` kept the joint-fit values of rings that
  then failed; before 1.2.0, converged rings kept them without a measured gradient;
  see `docs/03-algorithm.md`, "Current Caveats".)
- Falls back to 5-parameter fit when the number of sample points is less than
  `2 * len(harmonic_orders) + 5` (the minimum for the extended design matrix).
  A `RuntimeWarning` is emitted on first fallback per isophote.
- ISOFIT coefficients are stored as `[I_0, A_1, B_1, A_2, B_2, A_n1, B_n1, ...]` where
  the k-th higher order occupies indices `5+2k` and `5+2k+1`.
- Validated: all entries in `harmonic_orders` must be >= 3.
- ISOFIT overhead: in-loop ISOFIT does not run the compiled ring iteration of the default
  fit (1.4.1), so since 1.4.1 most of its cost is the compiled iteration it forgoes. Since 1.8.0
  it also forgoes the compiled ring loop, so the ratio is now much larger (about 10 in a rough
  measurement). The
  ratio to the default fit on isoster 1.7.0 is in `docs/technical/1.4.1-eccentric-anomaly-isofit.md`,
  "Compute overhead", checked against `benchmarks/draft_timings/reference_timings.json`
  (1.31 on isoster 1.1.0, archive at git `a8063d7`). The earlier "25-35 %" had no recorded
  source.

---

### 9. Central Regularization

Stabilizes the geometry of the innermost rings, where few pixels sample
each ring. Among the iterations of a ring, the fit records the one with
the smallest harmonic amplitude. With this option a penalty for the
change of geometry from the previous ring is added to that amplitude, so
an iteration close to the previous ring is preferred:

```
effective_amp = |max_amp| + sigma_amp * lambda_c(sma) * sum_p w_p * dp^2
lambda_c(sma) = central_reg_strength * exp(-(sma / central_reg_sma_threshold)^2)
```

`dp` is the change of parameter `p` from the previous ring (pixels for
the centre, dimensionless for `eps`, radians for `pa`, where 179° and 1°
are 2° apart; up to 1.7.0 they counted as 178° apart), and `sigma_amp`
is the 1-sigma error of a geometry harmonic amplitude on the ring.
Since 1.3.0 the penalty is multiplied by `sigma_amp`, which puts it in
the flux units of the image: the fit no longer changes when the image is
multiplied by a constant. (Before, multiplying a test image by 0.001
changed the ellipticity by 0.17.) The default strength was not re-tuned
for the new scale.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `use_central_regularization` | `False` | `bool` | Enable the central regularization. |
| `central_reg_sma_threshold` | `5.0` | `float` (> 0) | Radius scale in pixels. The strength fades as `exp(-(sma/threshold)^2)`. |
| `central_reg_strength` | `1.0` | `float` (>= 0) | Strength at `sma = 0`, in units of the ring's harmonic-amplitude noise per unit squared geometry change. 0 = off, 1 = moderate, 10 = strong. |
| `central_reg_weights` | `{'eps': 1.0, 'pa': 1.0, 'center': 1.0}` | `dict` | Relative weights of the ellipticity, PA and center terms. Unknown keys are rejected. |

**Interaction notes:**

- Regularization penalizes large geometry changes relative to the previous isophote,
  stabilizing fits in noisy central regions.
- The penalty decays to effectively zero beyond approximately 3x the threshold SMA.
- Per-parameter weights allow selective regularization (e.g., fix center strongly but
  allow PA to vary by setting `{'eps': 1.0, 'pa': 0.1, 'center': 5.0}`).
- Requires a previous isophote for comparison; has no effect on the first isophote
  at `sma0`.

---

### 10. Output and Features

Toggle optional output quantities.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `compute_errors` | `True` | `bool` | Calculate parameter errors (x0_err, y0_err, eps_err, pa_err). |
| `use_corrected_errors` | `True` | `bool` | Include gradient uncertainty term in error propagation. |
| `compute_deviations` | `True` | `bool` | Calculate higher-order harmonic deviations (a3, b3, a4, b4, etc.) post-hoc. |
| `full_photometry` | `False` | `bool` | Calculate aperture flux integration metrics (tflux_e, tflux_c, npix_e, npix_c). |
| `compute_cog` | `False` | `bool` | Calculate curve-of-growth photometry (cog, cog_annulus, area_annulus, flag_cross, flag_negative_area). |
| `debug` | `False` | `bool` | Include debug fields (ndata, nflag, grad, grad_error, grad_r_error, grad_harmonic, and since 1.6.0 intens_fit_intercept and intens_err_fixed_geometry) and enable verbose output. |

**Interaction notes:**

- `compute_deviations` controls the post-hoc harmonic deviation calculation, run once
  after the geometry has converged.
- With `simultaneous_harmonics=True` and `isofit_mode='in_loop'`, the stored harmonics are
  those of the joint fit and no second, post-hoc set is computed; `compute_deviations`
  then matters only for a ring whose joint fit fell back to five parameters. With
  `isofit_mode='original'` the higher orders come from the post-hoc simultaneous fit,
  which runs only when `compute_deviations=True`; with `compute_deviations=False` the
  columns are present but hold 0.0.
- See the "Photometry Outputs" section below for details on `full_photometry` vs
  `compute_cog`.

---

### 11. Integration Mode

Controls how the representative intensity is derived from sampled points.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `integrator` | `'mean'` | `str` | Integration method: `'mean'`, `'median'`, or `'adaptive'`. |
| `lsb_sma_threshold` | `None` | `Optional[float]` (> 0) | SMA threshold in pixels for switching to median in adaptive mode. |

**Interaction notes:**

- `'mean'` reports the mean of the clipped samples, inverse-variance weighted with a variance map (1.6.0; the harmonic-fit constant term `y0_fit` before, now the debug column `intens_fit_intercept`).
- `'median'` reports `np.median(intens)` of the sigma-clipped samples.
- `'adaptive'` uses `'mean'` for SMA <= threshold, `'median'` for SMA > threshold.
  The mean is the more precise estimator where the noise is Gaussian; the median is more
  robust to contaminating sources in the faint outskirts.
- Validated: `lsb_sma_threshold` must be provided when `integrator='adaptive'`.
- See the "Integration Modes" section below for architectural details.

---

### 12. Automatic LSB Geometry Lock

Single-pass free-then-locked outward growth. Starts in free mode, commits a lock to the last clean isophote once the gradient diagnostics cross the LSB thresholds, then continues outward with fixed center/eps/PA and a robust integrator.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `lsb_auto_lock` | `False` | `bool` | Enable the automatic LSB geometry lock. When `False`, `fit_image` behaves exactly as before — zero behavior change for existing users. |
| `lsb_auto_lock_maxgerr` | `0.3` | `float` (> 0) | Trigger threshold on the relative gradient error `|grad_error / grad|`. More sensitive than `maxgerr=0.5`, so the lock commits before a `stop_code=-1` would have. |
| `lsb_auto_lock_debounce` | `2` | `int` (1–10) | Number of consecutive triggered outward isophotes required before the lock commits. Debounces single-isophote noise spikes. |
| `lsb_auto_lock_integrator` | `'median'` | `str` | Integrator applied to locked-region isophotes. One of `'mean'` or `'median'`. `'median'` is more robust to the contaminants that typically trigger the lock in the first place. |

**Interaction notes:**

- **Conflict with geometry locks**: `lsb_auto_lock=True` raises `ValidationError` when combined with `fix_center=True`, `fix_pa=True`, or `fix_eps=True`. The auto-lock is meaningful only when outward growth starts from free geometry.
- **`debug` requirement**: the detector reads `grad`, `grad_error` and the stop code off each isophote dict. If the caller leaves `debug=False`, isoster emits a `UserWarning` and internally promotes `debug=True` for the duration of the fit.
- **Lock anchor**: the isophote immediately *before* the trigger streak — not the trigger isophote itself, whose geometry may already have drifted.
- **One-way state machine**: once the lock commits, the mode stays locked for the remainder of outward growth. Inward growth and the central pixel are never locked.
- **Forced photometry unaffected**: the auto-lock applies only to regular `fit_image` calls. When combined with template-based forced photometry (`template=[...]`), `fit_image` emits a `UserWarning` and the feature is silently inactive.
- **Sampling / harmonic modes**: the auto-lock is agnostic to `use_eccentric_anomaly`, `simultaneous_harmonics`, and isofit-style modes — the detector only inspects per-isophote gradient diagnostics.

Result dict additions when `lsb_auto_lock=True`:

- `result["lsb_auto_lock"]` (`bool`): echoes that the auto-lock was used.
- `result["lsb_auto_lock_sma"]` (`float` or `None`): SMA at which the lock committed, or `None` if it never triggered.
- `result["lsb_auto_lock_anchor_sma"]` (`float` or `None`): SMA of the true geometry anchor — the last clean isophote before the debounce streak whose geometry the lock froze to (the `lsb_auto_lock_anchor` per-row marker, in contrast, goes on the committing trigger isophote). `None` if the lock never committed.
- `result["lsb_auto_lock_count"]` (`int`): number of outward isophotes fit under locked geometry.

Per-isophote additions (every isophote when `lsb_auto_lock=True`; inward isophotes and the central pixel always carry `False`, keeping the schema uniform for FITS round-trips):

- `iso["lsb_locked"]` (`bool`): fit under locked geometry.
- `iso["lsb_auto_lock_anchor"]` (`bool`): `True` only on the first locked isophote.

---

### 13. Outer Region Center Regularization

(The heading and the name of the switch are historical: the centre, the
ellipticity and the position angle are all damped.)

A soft complement to the automatic LSB lock. On every outward ring, each
geometry step (centre, `eps`, `pa`) is shrunk according to how well that
ring's own data can measure the parameter:

```
s_p  = (1-sigma uncertainty of parameter p on this ring) / (tolerance of p)
step = free step / (1 + outer_reg_strength * s_p^2)
```

A bright ring, which measures the parameter much better than the
tolerance, moves freely. A ring lost in the noise stays near the ring
before it. The rule compares the ring's own noise with a tolerance, so
the fit does not change when the image is multiplied by a constant.
Geometry is never frozen (unlike `lsb_auto_lock`).

The feature is disabled by default. Turn it on when the geometry of the
faint outer rings wanders because of noise. It does **not** stop a
centre drift caused by bright neighbours: for that use a better mask,
`fix_center`, or `lsb_auto_lock`. Full reference, evidence and
limitations: `docs/08-outer-regularization.md`.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `use_outer_center_regularization` | `False` | `bool` | Enable the outer regularization. When `False`, the fit is unchanged. |
| `outer_reg_strength` | `3.0` | `float` (≥ 0) | Strength of the damping (formula above). The default reduces the outer wander of the geometry without a measurable cost in the residual; `10` is a stronger setting. |
| `outer_reg_tolerance` | `{'center': 0.05, 'eps': 0.05, 'pa': 0.1}` | `dict` | Geometry change the data must be able to detect before a ring moves freely: `center` as a fraction of sma, `eps` dimensionless, `pa` in radians. A ring whose 1-sigma uncertainty on a parameter equals the tolerance has that step halved at strength 1. A smaller tolerance damps that parameter more. All three keys are required and must be positive; `float('inf')` (`.inf` in YAML) leaves that parameter undamped. |
| `outer_reg_sma_onset` | `None` | `float` (> 0) or `None` | Optional radius (pixels) at which the feature switches on. `None`: the full strength applies at every outward ring, and the noise scaling alone keeps bright rings free. When set, the strength is multiplied by `1 / (1 + exp(-(sma - onset) / width))`. |
| `outer_reg_sma_width` | `None` | `float` (> 0) or `None` | Width (pixels) of that ramp; only used when `outer_reg_sma_onset` is set. `None` means `0.4 * outer_reg_sma_onset`. |

**Removed in 1.3.0:** `outer_reg_mode` and `outer_reg_ref_sma_factor`
(the pull toward an inner reference geometry), and `outer_reg_weights`
(the per-parameter weights, which duplicated the tolerances: a weight
`w` is the same as dividing that parameter's tolerance by `sqrt(w)`, and
a weight of `0` is a tolerance of `float('inf')`). Passing any of them
raises an error that says "removed in 1.3.0"; delete it from the
configuration. See `docs/08-outer-regularization.md`, section 9.

**Interaction notes:**

- **With `lsb_auto_lock`**: the two can be used together. The regularization damps the rings before the lock fires; after the lock the geometry is fixed and there is nothing left to damp.
- **Outward rings only**: inward rings are never damped.
- **`outer_reg_sma_onset < sma0`**: the ramp is already past its midpoint on the first ring, so the onset has little effect; a `UserWarning` is emitted at config time.
- **Fixed geometry flags**: a parameter held by `fix_center`, `fix_pa`, or `fix_eps` never moves, so there is no step to damp for it. No warning is emitted.
- **Forced photometry unaffected**: the feature applies only to regular `fit_image` calls. When combined with template-based forced photometry, `fit_image` emits a `UserWarning` and the feature is silently inactive.
- **Sampling / harmonic modes**: no interaction with `use_eccentric_anomaly`. With `simultaneous_harmonics=True` the feature is skipped for the whole fit, because the step damping is not connected to the joint ISOFIT fit; a `UserWarning` is emitted at config time.
- **`geometry_convergence`**: enabling this feature sets `geometry_convergence=True`, with a `UserWarning` if it was left at `False`. A damped ring ends when its geometry stops changing.
- **Variance map**: recommended. Without one, the ring's noise is estimated from its scatter about the harmonic model, which also contains real structure the model does not describe.

Result dict additions when `use_outer_center_regularization=True`:

- `result["use_outer_center_regularization"]` (`bool`): echoes that the feature was used.

No per-isophote fields are added.

---

### 14. First Isophote Robustness

Retry and failure detection for the first isophote at `sma0`. When the first isophote
fails and cannot be recovered, the fit returns only the central pixel; these options let
the driver retry with perturbed starting conditions before declaring failure.

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `max_retry_first_isophote` | `3` | `int` (0-20) | Maximum retry attempts for the first isophote when it fails (stop code not in `{0, 1, 2}`). Each attempt perturbs `sma0` and/or the initial geometry (`eps`, `pa`). The schedule holds 10 entries, so values above 10 add nothing. `0` disables the retries and the moment rescue (1.6.0) alike. |
| `first_isophote_fail_count` | `3` | `int` (1-10) | Number of consecutive initial isophotes that must all fail before declaring `FIRST_FEW_ISOPHOTE_FAILURE`. Default 3 means the first isophote at `sma0` plus the next 2 growth steps must all have unacceptable stop codes. |

**Interaction notes:**

- Retries run only when the first isophote at `sma0` fails, so the default adds near-zero
  overhead when it already succeeds. The fixed schedule tries `(0.8 * sma0, same
  geometry)`, `(1.3 * sma0, same geometry)`, `(0.6 * sma0, near-circular eps=0.05)`,
  `(1.5 * sma0, pa + pi/4)`, `(0.5 * sma0, eps=0.05, pa + pi/2)`, then an extended cycle,
  stopping at the first acceptable isophote.
- The probe loop runs only when the anchor and all retries failed: the driver tries
  `first_isophote_fail_count - 1` further growth steps, and the first acceptable probe
  becomes the anchor. `result["first_isophote_failure"]` is set to `True` (with a
  `FIRST_FEW_ISOPHOTE_FAILURE` warning) only when the anchor, every retry/probe attempt
  and the moment rescue below failed.
- **Moment rescue** (1.6.0): when the anchor, the retries and the probes have all failed,
  and `max_retry_first_isophote > 0`, the first ring is refitted from the ellipticity and PA
  of the image's second moments about the starting centre, at `sma0` and then at `2 * sma0`
  (skipped beyond `maxsma`). The moments are those of the connected region above the level
  of the brightest tenth of a circle of radius `sma0` (masked and non-finite pixels excluded).
  It is the last resort for very flat galaxies, whose first ring fails from a round start.
  When it supplies the first ring, `result["first_isophote_moment_rescue"]` is `True` and a
  `FIRST_ISOPHOTE_MOMENT_RESCUE` warning gives the starting shape. It does not count towards
  `max_retry_first_isophote`. Multi-band takes the moments from the reference band.
  The rescue shares the retries' switch rather than having its own: it is a retry (a new
  start for the same ring), it runs only where the fit would otherwise return nothing, and
  `0` keeps its documented meaning of "no retries" without an exception.
- Each retry attempt is logged in `result["first_isophote_retry_log"]`; moment-rescue
  attempts carry `method="second_moments"` (with `eps`, `pa` and `stop_code` `None` where the
  moments were undefined).

### 15. Multi-Band Noise Normalization (`IsosterConfigMB` only, 1.7.0)

| Parameter | Default | Type | Description |
|-----------|---------|------|-------------|
| `band_noise_normalization` | `True` | `bool` | Divide each band by its own noise scale `s_b` before the joint fit and multiply its flux-unit columns back afterwards, so the fit does not depend on any band's flux units. `False` reproduces 1.6.0 (to rounding since 1.8.0); a temporary switch, to be removed after a release or two. |
| `band_noise` | `None` | `Optional[dict \| list]` | Each band's noise scale, in its flux units (a list in band order or a `{band: value}` dict, every value positive and finite). Skips the estimate. Ignored when `band_noise_normalization=False`. |
| `band_weights` | `None` (all 1.0) | `Optional[dict \| list]` | A relative preference between bands; under the normalization the effective weight is `w_b / s_b²` in raw units, so weights of `1/σ_b²` set by hand would count the noise twice. |

**Interaction notes:**

- Without `band_noise` the scale comes from the variance map (square root of the median of
  its finite positive entries), else from the image: `1.4826 · MAD / √6` of the second
  differences `I(x-2) - 2 I(x) + I(x+2)` of pixels two apart, on a regular grid of about 10,000 positions per
  direction, skipping masked and non-finite pixels and blank runs (five equal pixels in a
  row, as in an area without data filled with zeros or a constant; a `UserWarning` names the
  band when they are more than 10 % of its differences). If the scale is zero or not finite,
  a `UserWarning` names the band and the source used instead: the image's second
  differences (when the map has no usable entry), else the robust spread of the pixel
  values, else 1.0. The first two scale with the band's flux, so the fit stays independent
  of its units; only 1.0 (a constant or empty band) does not. A noise-free galaxy is not a
  fallback case: its profile's curvature is read as noise (a noise-free Sérsic band gives a
  small scale, 0.014037 in the 1.7.0 review, with no warning), so pass `band_noise` or
  variance maps for noise-free mocks. The result records `band_noise_scales` and
  `band_noise_sources`.
- A result saved before 1.7.0 (FITS or ASDF) has no `band_noise_normalization` key and
  loads with `False`, the setting its fit ran with; a config you write yourself (YAML or
  keyword arguments) without the key takes the default, `True`.
- The pooled columns `rms`, `grad` and `grad_error` are in units of each band's noise
  (see Units and Conventions above).
- `sigma_bg` values, scalar or per band, are given in raw units and divided by each band's
  scale with the image.
- Forced photometry (`template_isophotes`) and `harmonic_combination='ref'` are normalized
  too. Not normalized: a one-band configuration (fitted by single-band isoster, which does
  not depend on the flux unit) and a direct call of `fitting_mb.fit_isophote_mb`, which fits
  the arrays it is given.
- The warning of `geometry_parameterized_solve=False` about bands whose intensities differ by
  more than a factor of 30 compares them in noise units under the normalization (a ratio of
  signal-to-noise); bands that differ only in flux units do not trigger it.
- Full description: `docs/10-multiband.md`, section "Fits independent of each band's flux
  units".

---

## Variance Map / WLS Fitting (via `variance_map`)

Weighted Least Squares fitting is enabled by passing a per-pixel variance map to
`fit_image()`. This is a function-level parameter, not an `IsosterConfig` field.

```python
results = fit_image(image, config=config, variance_map=variance_map)
```

With a variance map the ring error `intens_err` is the exact weighted-least-squares error,
and the optional cubic-to-bilinear switch `sampling_cubic_min_snr` therefore reads its
signal-to-noise from the map rather than from the scatter along the ring (see the sampling
kernel notes above).

### Input requirements

| Requirement | Behavior |
|-------------|----------|
| Shape must match `image` | `ValueError` raised on mismatch |
| `NaN` / `inf` values (non-finite) | Marked invalid; the corresponding sample is dropped during sampling, one warning emitted per call |
| Non-positive values (0, negative) | Marked invalid; the corresponding sample is dropped during sampling, one warning emitted per call |
| Caller's array | Never mutated (copy-on-write) |

A variance entry is only usable if it is finite and strictly positive. Entries that fail
this test carry no usable noise information, so the sample at that pixel is dropped from
sampling entirely — the same treatment already given to masked pixels — rather than being
kept with a substitute value. This guarantees that a ring's reported statistic (intensity,
gradient) and its reported uncertainty always describe the identical set of samples. An
earlier version of this feature instead substituted a large sentinel (`1e30`) for
non-finite entries and clamped non-positive entries to a tiny value (`1e-30`); both have
been retired because they left the flagged pixel in the sample set while distorting its
weight, which could shrink a reported gradient error by roughly fifteen orders of
magnitude and silently defeat the `maxgerr` check, the signal-to-noise damping, and the LSB
auto-lock. See `docs/04-architecture.md`, section "Invalid-variance policy", for the full
account and a measured real-data example.

### Interaction with other parameters

- `variance_map=None` (default): ordinary least squares; the weighted machinery is not engaged.
- Compatible with all geometry constraints: `fix_center`, `fix_pa`, `fix_eps`.
- Compatible with `simultaneous_harmonics=True` (isofit mode).
- Compatible with `template` forced photometry mode.

---

## Forced Photometry (via `template`)

Forced photometry is performed by passing the `template` argument to `fit_image()`. This
bypasses the iterative fitting loop and extracts intensity at predetermined geometries.

### Template-Based Variable Geometry

Uses per-SMA geometry from a previous isoster run. Each isophote in the template
provides its own x0, y0, eps, and pa, enabling variable geometry along the radial
profile. This is the IRAF `ellipse` forced-mode equivalent for multiband analysis.

The `template` argument accepts:
- A results dict (e.g., from a previous `fit_image()` call)
- A file path (str/Path) to a FITS file saved by `isophote_results_to_fits()`, or to an
  ASDF file saved by `isophote_results_to_asdf()` (chosen by the `.asdf` extension)
- A list of isophote dicts containing at least `sma`, `x0`, `y0`, `eps`, and `pa`.

A results dict or a results file also carries the `sampling_switch_sma` of the fit that
wrote it; forced mode then switches from cubic to bilinear reads at the same radius.

```python
# Fit reference band
results_g = isoster.fit_image(image_g, mask_g, config)

# Apply g-band geometry to r-band
results_r = isoster.fit_image(image_r, mask_r, config, template=results_g)
```

### Config parameters silently dropped in forced mode

Template-based forced mode bypasses the iterative fitting loop entirely. The following
config parameters have no effect in forced mode:

- `maxit`, `minit`, `conver`, `convergence_scaling` (no iteration)
- `geometry_damping`, `geometry_update_mode`, `permissive_geometry` (no updates)
- `fflag` (no flagging check)
- `full_photometry` (aperture photometry not computed)
- `compute_errors` (the geometry errors `x0_err`, `y0_err`, `eps_err`, `pa_err` are 0.0;
  `intens_err` and the harmonic errors are still computed)
- `compute_cog` (curve-of-growth not computed in forced extraction)
- `integrator='adaptive'` (treated as `'mean'`, with one warning per fit since 1.6.0).
  Since 1.6.0 the intensity is the same average of the clipped samples a free fit
  reports (before, with a variance map, the inverse-variance weighted mean whatever the
  integrator)
- `maxgerr` (the regular fit's rule that zeroes the harmonics of a ring with a poorly
  measured gradient is not applied; a forced harmonic is the measured value or `NaN`)

`compute_deviations` is honoured: forced mode measures `a_n`, `b_n` and their errors on
each fixed ring (see the User Guide, "Higher harmonics in forced mode").

---

## Photometry Outputs

### `full_photometry` -- Aperture Photometry

Direct pixel summation from the 2D image within elliptical and circular apertures.
Computed per-isophote via `compute_aperture_photometry()` in `fitting.py`.

Output fields added to each isophote dict:

| Field | Description |
|-------|-------------|
| `tflux_e` | Total flux within the elliptical aperture |
| `tflux_c` | Total flux within the circular aperture (radius = SMA) |
| `npix_e` | Number of valid pixels in the elliptical aperture |
| `npix_c` | Number of valid pixels in the circular aperture |

### `compute_cog` -- Curve-of-Growth Photometry

Model-based cumulative flux profile derived from the fitted 1D intensity profile using
trapezoidal annular integration. Computed post-sweep in `driver.py` via `cog.py`. This
method never touches raw pixels; it integrates the analytic annular flux from the fitted
intensity values and ellipse geometry.

Output fields added to each isophote dict:

| Field | Description |
|-------|-------------|
| `cog` | Cumulative flux enclosed within the isophote |
| `cog_annulus` | Annular flux contribution from this isophote |
| `area_annulus` | Area this ring adds beyond the largest ellipse inside it; never negative, so a ring smaller than an inner one adds nothing and the next ring is not counted twice (1.2.4) |
| `flag_cross` | True when the previous (inner) isophote is not entirely inside this one: the two ellipses intersect, or do not enclose one another. Computed from centre, ellipticity and position angle. A diagnostic of the fitted rings; it does not constrain the fit. |
| `flag_negative_area` | True when the ellipse area decreases from the previous ring to this one |
| `flag_cog_interpolated` | True when the ring had no finite intensity and the curve used one interpolated in `sma` between its measured neighbours (1.6.0). Before, one such ring made every later `cog` NaN. Rings beyond the last measured one stay NaN. |

The crossing test reads `pa`, `x0` and `y0` on every row as well as `sma` and `eps`, so a
row list passed to `isoster.cog.compute_cog` directly must carry all five.

### When to Use Each

- Use `full_photometry=True` for ground-truth aperture flux measured directly from the
  image. Suitable for total magnitude estimation and aperture correction work.
- Use `compute_cog=True` for model-derived cumulative flux profiles. Suitable for smooth
  growth curves and enclosed-flux diagnostics where pixel noise should be suppressed.

---

## Integration Modes

### Sub-pixel Interpolation

Ring intensities are read with the kernel set by `sampling_interpolation` (inside the
compiled ring iteration on the default path, through `scipy.ndimage.map_coordinates` on the
reference path; the two agree to about 1e-15): a prefiltered cubic B-spline (`order=3`) by default since 1.1.0,
or bilinear (`order=1`) on request. Variance maps are always read bilinearly, a sample is
dropped when any pixel of its 2 x 2 bilinear footprint is masked (1.6.0), and aperture photometry always reads the raw image. The
multi-band path reads with the same kernel through `IsosterConfigMB.sampling_interpolation`.

### Mean Integrator (`integrator='mean'`)

Reports the average of the samples that survive sigma clipping (1.6.0, as photutils does):
the plain mean without a variance map, error `rms/√N`; the inverse-variance weighted mean
with one, error `1/√(Σ 1/σ²_i)`. Until 1.6.0 it reported the constant term of the
least-squares harmonic fit, which equals the mean on a complete ring but, on a partial
(masked, clipped or off-image) ring, extrapolates the five-term model over the missing arc.
That constant term is kept in the debug output as `intens_fit_intercept`; the column
`usable_fraction` says how much of the ring the average describes.

### Median Integrator (`integrator='median'`)

Reports `np.median(intens)` of the sigma-clipped intensity samples. More robust to
contamination from bright foreground objects or cosmic rays, but discards the harmonic
model information. Its error bar is the mean's `rms/√N` scaled by the
Gaussian-asymptotic median factor `√(π/2) ≈ 1.25` (the median is a noisier
estimator than the mean for Gaussian noise). This `√(π/2)` scaling now applies uniformly to
`intens_err` whether or not a `variance_map` is supplied — an earlier version applied it
only when no variance map was given, understating the reported intensity error under WLS.
Forced photometry reports the same average as a free fit (1.6.0; before, with a variance
map it reported the inverse-variance weighted mean whatever the integrator).

The reported ring **gradient** does not use this weighted-intensity path at all: it always
uses an unweighted mean or median of the same two rings, with a matching error formula
(`sum(v_i)/N**2` for the mean, and the normal-theory median form
`pi*N/(2*(sum 1/sqrt(v_i))**2)`, which reduces to `pi*sigma**2/(2N)` for uniform variance).
This is a deliberate difference from the intensity, which under WLS is the
inverse-variance-weighted mean of the clipped samples (the weighted harmonic intercept
before 1.6.0) — see `docs/04-architecture.md`, section
"Gradient error and ring statistics", for the full formulas and the reasoning behind the
asymmetry. Without a variance map, the same helper falls back to a scatter-based error
computed from the sampled intensities; because that scatter includes real galaxy structure
along the ring, it is an upper bound on the noise rather than a pure noise estimate.

### Adaptive Integrator (`integrator='adaptive'`)

Switches between mean and median based on SMA:

- SMA <= `lsb_sma_threshold`: uses mean (of the clipped samples)
- SMA > `lsb_sma_threshold`: uses median

Rationale: inner high-S/N isophotes benefit from the precision of the mean, while
outer low-S/N isophotes benefit from the robustness of the median against noise spikes.

### Comparison with photutils

The photutils `BILINEAR` integrator uses area-weighted sector integration, which is
architecturally different from isoster's point-sampling path. Photutils reads bilinearly
at the sub-pixel level; isoster reads with a cubic B-spline by default (bilinear with
`sampling_interpolation="bilinear"`), and the integration geometry differs too. Isoster
samples discrete points along the ellipse; photutils integrates over sectors spanning
the annular width.

---

## Known Limitations

The following limitations are documented based on the current implementation state.

1. **Template-based forced mode reports fewer fields.** The `template` mode produces
   isophote dicts with zero-valued geometry errors and no aperture photometry.
   Intensity, RMS, geometry and, with `compute_deviations=True`, the higher harmonics
   are measured. There is no typed result schema that marks which fields a mode fills.

2. **No stop-code filtering in model builder.** `build_isoster_model()` accepts all
   rows with `sma > 0` and finite intensity/geometry values regardless of stop code.
   Rows with non-finite `intens`, `x0`, `y0`, `eps`, or `pa` are dropped automatically,
   but stop codes are not consulted; users should pre-filter isophotes by stop code
   before model reconstruction for best results.

3. **CLI exposes only a subset of config.** Advanced options (eccentric anomaly, ISOFIT
   harmonics, CoG, permissive geometry) are not available via CLI flags. Use the Python
   API or a YAML config file.

4. **Serial template-based execution.** Template-based forced mode processes
   each SMA sequentially. No parallel execution path exists.

5. **Central regularization requires previous isophote.** The regularization penalty
   compares against the previous isophote's geometry. It has no effect on the first
   isophote at `sma0`, which may still exhibit instability in low-S/N centers.

6. **Gradient estimator is tightly coupled.** The current gradient computation uses a
   fixed two-radius finite-difference scheme. Alternative estimators are not configurable.
   The fit's gradient is one-sided (outward, between `sma` and the next radius step, as in
   photutils), which is too shallow on a profile that flattens outward. Since 1.4.0 the
   stored harmonics no longer divide by it: they use a centred difference measured on the
   reported ellipse (see the algorithm notes, "Gradient of the harmonic normalization").
   The geometry steps, the `maxgerr` test and the geometry errors still use the one-sided
   gradient.

7. **Fixed sampling density formula.** Sampling density follows
   `max(64, int(2 * pi * sma))` and does not adapt to ellipticity, S/N, or local
   curvature.
