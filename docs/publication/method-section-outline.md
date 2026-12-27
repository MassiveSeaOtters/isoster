# Detailed outline for the isoster Method section

> Rewritten on 2026-12-04 for isoster 1.6.0 (branch `prepaper-fixes`) from the code;
> replaces the 2026-08 version, which described pre-1.1.0 code.
>
> Numbers and evidence claims brought to the session B records (isoster 1.7.0, package
> code at git `7f72433`; `docs/publication/reference/2026-12-05-*.md`) on 2026-12-06.
> Where a claim's meaning changed, the text says so. isoster 1.7.0 changes multi-band fits
> only; the single-band method described here is the same.
>
> isoster 1.8.0 (2026-12-26) compiles the whole iteration loop of a default ring, makes
> `fix_pa` hold the position angle, and takes the central regularization's PA change over
> half a turn. The method is otherwise the same. All numbers here are 1.7.0 or older.

Target: a concise ApJ software and method paper.
Status: outline only. `docs/publication/latex/manuscript.tex` holds the Introduction and
the timing-benchmark section (`sections/timing-benchmark.tex`); the Method section is not
written.
Companion: `docs/publication/method-code-consistency-audit.md` lists every method claim
with its code, tests and status. Claim IDs in brackets below (for example [S3]) point to
it; a claim marked `do not claim` there must not appear in the paper.

## Editorial principle

The Method section explains the estimator and the design choices that set isoster apart.
It is not the user manual. Name a configuration option only when the name makes an
experiment reproducible. Flag lists, column dictionaries, command examples, installation
and roadmaps stay in the online documentation or an appendix.

The central narrative:

> isoster keeps the interpretable harmonic estimator of classical isophote analysis
> (Jedrzejewski 1987), runs the whole iteration loop of a default ring in one compiled call
> so the repeated image operations are cheap, uses a per-pixel variance map when one is given, reports what each
> ring actually measured (its clipped-sample average, two error estimates, the usable share
> of the ring), and offers optional, explicit safeguards for flat galaxies and faint
> outskirts.

This is bounded on purpose: it does not say every optional feature helps every galaxy.

Numbers. The Method section quotes no benchmark numbers; it points to Section 3. Session B
re-measured the existing numbers on isoster 1.7.0 (2026-12-05/06; one record per unit in
`docs/publication/reference/2026-12-05-*.md`). The three-way timing was re-run on 1.7.0
(unit B7, record `2026-12-08-three-way-timing-1-7-0.md`), and an
independent check of a sample of the new numbers (unit B9) is still to come. The status
table of `docs/publication/README.md` and the audit's "Evidence status" table say which
numbers are current and which are history.

## Recommended section architecture

### 2. Method

Opening paragraph, about 100-150 words:

- Input: a background-subtracted image, an optional bad-pixel mask (any non-zero value is
  bad), an optional per-pixel variance map, and a starting ellipse (by default the middle
  of the pixel grid, `a = 10` px, `ε = 0.2`, `PA = 0`) [D1, K2].
- Output: one row per ring: the ellipse geometry and its errors, the ring's intensity with
  two errors, the usable share of the ring, higher-order deviations, a stop code (how the
  ring ended) and flags; optionally the curve of growth [I1-I4, C1, O2].
- The estimator is the classical harmonic correction scheme; isoster changes how samples
  are read, what is reported, how errors and higher harmonics are computed, and which
  optional safeguards exist.
- Point to Figure 1 for the image-level and per-ring flow.

#### 2.1 Harmonic isophote estimator

Purpose: define what isoster estimates, without repeating the historical review of the
Introduction.

Main ideas:

1. A trial ellipse has centre `(x0, y0)`, semi-major axis `a`, ellipticity `ε = 1 − b/a`
   and position angle PA. It is read at `N = max(64, int(2πa))` positions [S1].
2. The clipped samples are fitted with
   `I(θ) = I0 + A1 sin θ + B1 cos θ + A2 sin 2θ + B2 cos 2θ` [H1]. Sigma clipping
   (default one round at 3σ about the ring mean) comes first.
3. The first- and second-order terms are turned into corrections of centre, PA and ε
   through the local radial intensity gradient (Jedrzejewski 1987). Default: only the
   parameter tied to the largest of the four terms moves (a coordinate descent); one
   sentence on the option to move all four at once [H4].
4. Convergence is operational: after at least seven iterations, the largest of the four
   terms must fall below 0.05 times a sector-area factor times the scatter of the samples
   about the fit (floored at `sigma_bg` when one is given). It is not a statistical test.
   A geometry-stability criterion is an option and comes on with the outer regularization
   [H6, H7]. Each ring reports the iteration whose largest term was smallest [H8].
5. The ring's intensity is the average of its clipped samples (mean, inverse-variance
   weighted mean, or median), not the constant term `I0` of the fit. On a complete ring the
   two agree; on a ring cut by a mask, clipping or the image edge `I0` extrapolates the
   fitted shape over the missing arc. This is a 1.6.0 change; state it plainly [I1].
6. Higher-order deviations: `a_n = A_n/(a |dI/da|)` with a centred gradient measured on
   the reported ellipse (Section 2.5) [HH1, G6]. Since that gradient must be negative for
   a ring to carry harmonics, the absolute form equals the signed Bender et al. form
   `−A_n/(a dI/da)` on every single-band row. The settled wording is in
   `docs/technical/1.4.6-diagnostics-qa.md`; the per-mode storage of multi-band harmonics
   belongs in Section 2.7 [MB10].

Equations to include:

- ellipse coordinates (polar angle; eccentric anomaly in Section 2.5);
- the five-term model;
- one compact equation, or a citation, for the geometry corrections;
- the convergence criterion;
- the normalized higher-order coefficient.

Avoid:

- a catalogue of every stop condition (Table 2);
- a statistical reading of the convergence threshold;
- "eccentric anomaly gives equal arc lengths" [HH6].

#### 2.2 Image-level radial fitting sequence

Purpose: show how single-ring fits become a profile. Pair with the left half of Figure 1
and the pseudocode below.

Main ideas:

1. Start at the given centre or the middle of the pixel grid; fit the first ring
   ("anchor") at `sma0` [D1].
2. If the first ring fails (a stop code other than 0, 1, 2), try a fixed schedule of
   smaller and larger radii at the same centre, some with ε reset to 0.05 or the PA
   rotated (a fixed ε or PA is kept); then probe the next two growth steps from the original start [D2].
3. Then the moment rescue (1.6.0; on by default, it follows `max_retry_first_isophote`, so
   `max_retry_first_isophote=0` turns it off with the retries): refit at `sma0` and
   `2·sma0` from the ε and PA of the second moments of the bright region around the
   centre (a fixed ε or PA is kept, as in the retries). This rescues very flat galaxies
   whose first ring otherwise fails, and leaves every fit that succeeded earlier unchanged
   bit for bit [D3]. If everything fails the fit warns and returns at most the central
   pixel.
4. Grow inward from the anchor down to `max(minsma, 0.5)` px, each ring seeded from the
   last acceptable one, without the gradient test [D4].
5. The `a = 0` row is the pixel at the centre of the innermost accepted ring (codes 0-2;
   the ring the inward growth would seed the next one from) (1.6.0) [D5].
6. Grow outward from the anchor to `maxsma` (default half the larger image side), radii
   growing geometrically (`a(1 + astep)`, `astep = 0.1`). Every ring is kept whatever its
   stop code; the next ring starts from the last acceptable one (codes 0-2). Growth does
   not stop at a failed ring or at the image edge, only at `maxsma` [D6].
7. Optional, during outward growth: the switch from cubic to bilinear reads, and the
   automatic LSB lock (Section 2.6) [L1, L6].
8. Sort the rows by `a`, flag rings whose minor axis is below one pixel, and optionally
   add the curve of growth [D7, O3, P1].
9. Forced photometry is a side branch: each ring is read at a template's geometry, with
   the same read and the same ring average, and nothing is refitted [F1-F3].

Do not list the 65 configuration fields.

#### 2.3 Efficient sampling and iterative computation

Purpose: explain where the speed comes from before the benchmarks of Section 3.

Main ideas:

1. All `N` coordinates of a ring are computed as arrays. The image is read with a cubic
   B-spline by default (since 1.1.0): the image is turned into spline coefficients once
   per fit, after non-finite pixels are filled and flagged as bad; bilinear reads are an
   option. Since 1.6.0 masked pixels are `NaN` at entry and a sample is dropped when any
   pixel of its 2 × 2 footprint is masked (S4, adopted 2026-12-05; up to 1.5.x the
   nearest pixel was tested). The variance map is always read bilinearly [S3-S5].
2. On the default path (mean integrator, polar-angle sampling, no ISOFIT or
   regularization) the whole iteration loop of a ring is one compiled call (numba translates
   it to machine code at first use; 1.8.0): read, drop bad samples, clip, solve the
   five-term normal equations, gradient, convergence test, step. Other fits iterate in
   Python, mostly around one compiled read-and-fit per iteration. Near-degenerate or
   singular fits, eccentric-anomaly sampling and the in-loop ISOFIT solve run the
   NumPy/SciPy reference functions instead; the paths agree to rounding [S6, S7, H2]. Present this as the implementation of the
   cost model, not as the scientific novelty.
3. The cost per iteration is linear in `N` plus a 5 × 5 solve; a cubic read adds one
   spline prefilter per image, proportional to its area [T6].
4. The lazy gradient: the radial gradient needs one or two extra rings. isoster measures it
   on the first iteration and reuses it, measuring again only when the fit stalls, the
   cached value has no error, or the gradient test fails once. Say what this trades: the
   geometry steps and the gradient test may use a gradient from an earlier iteration's
   ellipse [G5, T3].
5. The two-dimensional model is a separate reconstruction from the profile, not part of
   the fit [P2].

Quantitative statements point forward to Section 3.2.

#### 2.4 Variance-aware fitting and uncertainties

Purpose: make the per-pixel variance support and the reported errors a stated
distinction, with their assumptions.

Main ideas:

1. Without a variance map: ordinary least squares; the coefficient covariance is
   `(AᵀA)⁻¹` times the residual variance (`N − 5` degrees of freedom) [E1].
2. With a variance map (variance, not inverse variance; same shape as the image): it is
   read at the same positions and the fit is weighted, `(AᵀWA)c = AᵀWy` with
   `W_ii = 1/σ_i²`; `(AᵀWA)⁻¹` is used as the covariance without rescaling. Calibrated only
   when the variances are right and the samples independent [V1].
3. Variance entries that are not finite and positive are marked invalid, with a warning;
   the samples that touch them are dropped [V2]. A uniform variance map does not give the
   same fit as no map, because the gradient error, and through it the step damping and the
   gradient test, is computed differently [V3].
4. Geometry errors propagate the coefficient covariance and the gradient's own error
   through the update relations [E1].
5. Two intensity errors (1.6.0):
   - `intens_err`, the photutils form `rms/√N` (or the weighted-mean error with a map):
     it treats samples as independent and the ellipse as known, so it reads well below the
     actual scatter of the intensity [I2];
   - `intens_err_with_geometry`: adds the covariance of samples that share pixels through
     the interpolation kernel and the response of the average to the geometry refit;
     on mocks it reads 1.02-1.19 times the actual scatter (isoster 1.6.0; single-band
     fits are unchanged in 1.7.0) [I3].
   Say which one the paper's error bars show (drafting gate 3) and state the limits:
   correlated pixel noise is not modelled; without a map, unresolved structure counts as
   noise.
   State also that the higher-harmonic errors (and the geometry errors on rings of about
   6 to 8 px) are smaller than the actual scatter: without a variance map the harmonic
   errors read 0.50-0.66 of it at 5.7-7.6 px and mostly 0.73-0.87 at 8.7-53 px (noise
   draws, documented with 1.8.0; user guide, "The harmonic errors are too small").
6. `sigma_bg`, optional: a floor on the per-sample scatter in the convergence test and,
   without a map, in the intensity and geometry errors (and in-loop ISOFIT harmonic
   errors); the default higher-harmonic errors are not floored [E2].
7. Point to the Legacy Survey OLS/WLS comparison of Figure 3, as an example, not a
   population calibration. State the population evidence with its size, which shrank on
   1.7.0: on SGA-2020 the OLS inner residual is more than 5 sigma above the weighted one on
   12 of 1,999 galaxies (46 under isoster 1.2.3); over all galaxies the weighted fit's
   inner-zone residual is better on 10.6 % and worse on 16.6 %; it steadies the outer
   centre (wander better on 9.8 %, worse on 1.9 %) and gives more fits with non-zero stop
   codes (more on 28.9 %, fewer on 0.9 %) (SGA-2020 round-2 record of 2026-12-05). So do
   not present the weights as a frequent gain in the residual on real data.

#### 2.5 Higher-order structure and eccentric-anomaly mode

Purpose: the non-elliptical shape measurement, and the eccentric-anomaly path with its
Jedrzejewski basis made explicit.

Main ideas:

1. Default: after the ring settles, each requested order (3 and 4) is fitted on its own on
   the reported iteration's samples, `c + a_n sin nθ + b_n cos nθ` [HH1].
2. The normalizing gradient is not the fit's one-sided gradient. It is a centred difference
   between rings at `a/(1 + astep)` and `a(1 + astep)` on the reported ellipse, clipped
   and averaged like the ring itself (1.4.0) [G6]. A ring stores harmonics only when it
   ended with code 0 or 2, its reported iteration passed the gradient test, and this
   gradient is measurable; otherwise zeros [HH4]. Consequence to state: isoster's
   amplitudes are smaller than photutils' by the ratio of the two gradients, while signs
   and significances agree [HH5].
3. `simultaneous_harmonics` (ISOFIT, Ciambur 2015) has two forms; keep them apart:
   - in-loop: the extended model (five terms plus the higher orders) is fitted every
     iteration; with too few samples or a singular solve that iteration falls back to the
     five terms, with a warning for too few samples [HH2];
   - original: the five-term iteration, then one joint fit of an intercept and the higher
     orders only, on the reported samples [HH3].
4. Eccentric-anomaly mode samples uniformly in ψ (`tan φ = (1 − ε) tan ψ`) and fits in ψ.
   This moves samples toward the major-axis ends: on a ring at ε = 0.9 and `a = 10`,
   66 % of the samples lie on the outer half of the major axis against 9 % for polar
   sampling (edge-on record, section 3.5) [S1, S2]. It is off by default.
5. The ψ-basis low-order coefficients enter the Jedrzejewski corrections directly, with no
   conversion to a φ series: the corrections are derived for an eccentric-anomaly
   parametrisation of the trial ellipse [H9]. Remove any wording that implies a
   conversion.
6. Motivation: strongly flattened systems. On eight real edge-on disks the median
   `|ε − catalogue|` is 0.096 with polar sampling and 0.025 with eccentric anomaly
   (isoster 1.6.0, edge-on record; single-band fits are unchanged in 1.7.0) [HH7]; defer
   any recovery claim to the Section 3.1 recovery map. On SGA-2020 (isoster 1.7.0)
   eccentric-anomaly sampling wins the inner-zone residual on 60.1 % of all galaxies and
   94 % of the elongated ones (b/a at most 0.55), and loses on 4.6 %.

Footnote at the first use of "uniform eccentric-anomaly sampling" [HH6]:

> Ciambur (2015) described this transformation as defining equal arc lengths on an
> ellipse. More precisely, equal increments in eccentric anomaly are equal angular
> increments on the auxiliary circle; physical arc length along the ellipse varies as
> `ds/dψ = sqrt(a² sin²ψ + b² cos²ψ)`.

Keep it factual, then return to the physical motivation: better coverage of major-axis
structure and an ellipse-adapted harmonic basis.

Settled since 2026-08 (no longer gates): the OLS error scaling in eccentric-anomaly mode
uses the fitted model and angle [H9]; the direct ψ-coefficient update is correct.

#### 2.6 Flat galaxies and low-surface-brightness outskirts

Purpose: present the safeguards as optional, transparent assumptions, from least to most
restrictive.

1. **Always on: damped, capped steps.** Each step is scaled by 0.7, reduced further when the
   gradient's signal-to-noise is below 3, and capped per iteration (centre 5 px, PA
   0.5 rad, ε 0.1); ε stays at or below 0.95, and with a fixed PA it stops at 0 instead of
   turning the PA by 90° (1.8.0) [H5].
2. **On by default: first-ring rescue for flat galaxies.** The moment rescue of Section 2.2
   (off with `max_retry_first_isophote=0`, together with the first-ring retries),
   with the reason the first ring fails: without a variance map, the gradient error comes
   from the samples' own scatter, and on a round trial ring across a flat galaxy that
   scatter is the galaxy [D3, G3]. Pair with the thin-ring flag: where the minor axis is
   below one pixel, ε is biased low and the row is flagged [O3].
3. **Option: geometry-stability convergence.** Stop when the geometry has stopped moving
   for three iterations, for noisy rings whose harmonic never falls below the threshold
   [H7].
4. **Option: outer regularization (1.3.0 rule).** On outward rings each step is multiplied
   by `1/(1 + λ s²)`, with `s` the parameter's own 1σ uncertainty on that ring divided by a
   tolerance (centre 0.05a, ε 0.05, PA 0.1 rad) and `λ = 3`, optionally ramped up with
   radius. A well-measured step passes nearly whole; a noise-dominated one is damped. It
   does not depend on the image's flux units, and it does not pull toward any reference
   geometry [L2, L3]. Write this one equation.
5. **Option: automatic lock.** After two consecutive outward rings with an unreliable
   gradient (code −1, gradient ≥ 0, or relative error above 0.3), freeze centre, ε and PA
   at the ring before that streak, switch to the median, and keep measuring intensity
   outward [L1]. Locked rings still run the gradient test and often carry code −1 [C4].
6. **Option: cubic-to-bilinear switch.** After two consecutive noise-dominated rings, read
   bilinearly from there on (less noise per sample); forced photometry honours the switch
   radius [L6].

Framing:

- These trade freedom for stability and can suppress real outer asymmetry if pushed.
- Options 3-6 are off by default and must be judged against the science goal.
- The HSC evidence does **not** show suppressed centroid drift at the default strength
  (meaning changed on 1.7.0, session B unit B4): on nine HSC edge cases the median centre
  drift is 15.55 px against 17.82 px for the free fit, and larger than the free fit's on
  six of the nine. What the default strength does is steady ε and PA (median largest PA
  step 8.80 → 4.70 deg, ε step 0.073 → 0.046). Strength 10 cuts the median drift to
  7.89 px but still drifts more than the free fit on three of the nine. Neither is
  unbiased halo photometry; contamination needs masking, `fix_center` or the lock.
- The outer regularization is skipped under `simultaneous_harmonics` (with a warning); do
  not claim the options combine freely [L4].

Figure 3 should show free and stabilized fits of the same galaxy, plus a planted-halo panel
once it exists.

#### 2.7 Multi-band joint fitting

Purpose: describe the extension in proportion to its maturity.

Status to state: the default configuration (shared sample validity, joint per-band
intercepts, the geometry-parameterised solve, `independent` higher harmonics, OLS or WLS)
is supported; `loose_validity=True` is supported and non-default; the two
`simultaneous_*` higher-harmonic modes are experimental and warn; the CLI arguments and the
output layout may still change [MB3, MB4].

Main ideas:

1. Three workflows with three different estimands: forced photometry (apertures from a
   reference band), independent fits (each band's own geometry), joint fit (one geometry
   from all bands, per-band intensities) [MB12, MB1].
2. For `B` bands sharing `N` good samples: one least-squares system of shape
   `(B·N) × (B + 4)`, `B` intercepts and four shared geometry columns [MB1].
3. The geometry-parameterised solve scales each band's shared columns by its gradient, so
   the shared unknowns are geometry steps and each band weighs in by its own
   signal-to-noise of the gradient; warn about the amplitude form at large flux ratios
   [MB2]. Since 1.7.0 each band is divided by its own noise before the fit
   (`band_noise_normalization`), so the joint geometry no longer depends on a band's flux
   units, also without variance maps, and that warning compares signal-to-noise
   (`docs/01-user-guide.md`, "What changes in 1.7.0").
4. Errors (1.6.0): the sandwich covariance of the solve, with each band's own noise; one
   band reproduces single-band [MB7].
5. Reported intensity: the joint intercept by default. On a partial ring this is the
   constant term of the joint fit, so it differs from the single-band intensity of
   Section 2.1; with centre, ε and PA all fixed each band reports exactly what a
   single-band fit would [MB5, MB6].
6. Higher harmonics: per-band centred gradients [MB8]. A compact table of the four modes
   and how each stores its harmonics (`independent` normalized; `shared` raw and
   band-distinct; `simultaneous_*` raw, one shared residual stored in each band's units, so
   band-distinct since 1.7.0 and identical across bands only in 1.6.0) [MB10].
7. A one-band call delegates to the single-band fit [MB11].
8. Limits: bands must be PSF-matched; variance maps all or none; no
   `intens_err_with_geometry` per band [MB9, MB13].

Do not call forced photometry biased or the joint fit unbiased. Figure 4 compares the
three estimands on a planted color-gradient mock.

A real five-band example is deferred, not required: the asteris cutouts are not on the
development machine and the existing B = 5 numbers are historical. State it as an evidence
limitation. If space is short, move this subsection and Figure 4 to an appendix or a later
paper; the single-band method stands alone.

#### 2.8 Outputs, diagnostics, and reproducibility

Purpose: how a user audits a fit, in one short subsection.

1. Each row: geometry and errors, `intens` and its two errors, `usable_fraction`,
   iteration count, stop code, higher harmonics and their errors, flags
   (`minor_axis_below_one_pixel`; with the curve of growth, `flag_cog_interpolated`)
   [O2, O3].
2. Stop codes in Table 2, separating "converged" from "kept but not converged" rows. Say
   what a failed row reports: a code-3 or code −1 ring still carries the intensity of its
   best iteration, and these rows are poor [C1-C3]. Say which codes the paper's profiles
   keep, and that the curve of growth uses every row [P1].
3. The standard QA figure (`docs/06-qa-functions.md`) puts the image with isophotes, the
   model, the residual, and the profiles of intensity, centre, ε, PA, harmonics and curve
   of growth side by side.
4. FITS output: four extensions, Primary, `ISOPHOTES`, `CONFIG`, `META`; the metadata
   records the first-ring retries, the moment rescue, the lock state and the read switch
   radius [O1].
5. Reproducing a fit needs those products plus the image, mask, variance map, software
   version and environment [O4].

ASDF, the Astropy conversion, CLI syntax and the full column list stay in the documentation.

### 3. Validation and demonstrations

Not part of the Method prose, but each method claim needs one. Every number here comes
from session B on the frozen publication commit, archived with version, commit, date and
machine.

#### 3.1 Geometry and harmonic recovery

- Sérsic and edge-on mocks with planted centre, ε, PA and selected higher orders
  (`benchmarks/utils/mockgal_adapter.py`, libprofit engine).
- A grid in ε, signal-to-noise, masked fraction and a contaminating source.
- Compare polar/post-hoc, eccentric/post-hoc and eccentric/in-loop fits.
- Report median bias, robust scatter, failure fraction, radial completeness, and the
  coverage of the errors, including `intens_err` against `intens_err_with_geometry`.
- Existing inputs: the round-2 mock campaigns, re-fitted with isoster 1.7.0 (record
  `2026-12-05-round2-mock-accuracy-1-7-0.md`). Headline arm `samp_cubic_ea` (eccentric
  anomaly, not the default), `log_on`: truth RMS 0.437 % on the S4G disks and 0.535 % on
  the Huang2013 ellipticals; it beats the best AutoProf / photutils model on 96 / 98 % and
  75 / 93 % of inputs. The default configuration is now nearly as accurate (0.542 % and
  0.565 %): its cubic read, not the fitter changes, made the difference against the 1.0.0
  fits (1.106 % and 1.253 % with the bilinear read). And the 1.6.0 edge-on study (not
  re-run; single-band fits are unchanged in 1.7.0).

#### 3.2 Runtime and fidelity

- isoster and photutils on the same synthetic and real cutouts at the frozen commit.
- Grid of image sizes, galaxy sizes, ellipticities, masks and depths; warm-up, repeated
  timings, interleaved order (the controlled protocol that `benchmarks/performance` now
  runs by default; its one image size says nothing about how the ratio scales with it).
- Report wall-time distributions and profile and geometry agreement, not only a ratio.
- Ablate the lazy gradient (report gradient evaluations and profile changes together) and
  numba (the compiled path against the reference path) separately.
- Record CPU, thread settings, dependency versions and run order.
- Current archived numbers: the photutils sweep on isoster 1.7.0 (2026-12-05, controlled
  protocol, median 58 times faster over 237 of 243 configurations); the technical-chapter
  timings on 1.7.0 (lazy-gradient saving 24 %, eccentric anomaly 1.64 and in-loop ISOFIT
  2.10 times the default fit, NumPy fallback 3.58 times slower); multi-band joint over
  separate 0.59 (g + r) and 0.45 (g + r + z). The three-way timing was re-run on 1.7.0
  (2026-12-08) [T1-T5]. None of these describes 1.8.0, which is faster, by more for
  single-band than for joint fits (rough ratios: `docs/publication/reference/2026-12-27-relative-costs-1-8-0.md`); re-time, or label every timing "isoster 1.7.0". Meaning changed: eccentric
  anomaly and in-loop ISOFIT are no longer nearly free (1.02 and 1.31 on 1.1.0), because
  both leave the compiled ring iteration.

#### 3.3 Survey noise and faint outskirts

- OLS against WLS on the Legacy Survey galaxy, with the variance-map provenance; the
  existing run is pre-1.1.0 and must be redone. The SGA-2020 population numbers of
  Section 2.4 (12 catastrophic OLS fits of 1,999) are the context.
- Free against stabilized geometry on the HSC example, with the 1.3.0 outer regularization
  and the lock: both re-measured on 1.7.0 (session B units B4 and B2). At the default
  strength the centre drift is not reduced on most galaxies (Section 2.6); the lock
  changes nothing inside its radius.
- A planted faint halo to measure how regularization or locking changes the profile. A
  real-image stability plot alone cannot establish accuracy.

#### 3.4 Multi-band feasibility, if retained

- The planted color-gradient mock separating forced, independent and joint estimands
  (`examples/example_color_gradient/run_color_gradient_demo.py`; the existing figure
  predates 1.1.0 and its numbers were not archived).
- Error calibration of the joint fit (isoster 1.6.0; not re-measured on 1.7.0, which
  changed the weighting of the bands) [MB7].
- Real five-band data: deferred (see Section 2.7).
- Report geometry recovery, per-band bias and scatter, radial extent, failure rate and
  run time.

## Required visual material

### Figure 1: algorithm flow and per-ring loop (required)

One two-part vector figure:

- **Left, image level:** inputs and their preparation → first ring with retries, probes
  and the moment rescue → inward growth → central pixel → outward growth with the optional
  read switch and lock transition → sorted profile, flags, curve of growth, FITS and QA
  products. Forced photometry as a short side branch.
- **Right, per ring:** coordinates → read (cubic or bilinear) and drop bad samples → clip →
  stop-code checks (1, 3) → five-term fit (OLS or WLS) → gradient (cached or measured) and
  its test → best iteration so far → convergence test → damped, capped step (optional outer
  regularization) → geometry-stability test → reported ring (average, errors, usable
  fraction, higher harmonics).
- Colour only distinguishes data operations, estimator operations and optional safeguards;
  dashed borders mark options.

### Figure 2: recovery and performance (required)

Four panels:

1. geometry and harmonic recovery bias against ε for the sampling modes;
2. recovered planted `a_4`, or edge-on structure, against truth;
3. wall time against total sampled points for isoster and photutils;
4. profile-fidelity distribution, with the lazy-gradient ablation as an inset.

Build from the session B fits and archives (isoster 1.7.0), not from cached headline
ratios.

### Figure 3: feature demonstrations (required)

Three columns:

1. Legacy Survey image with OLS against WLS intensity errors (and
   `intens_err_with_geometry`);
2. HSC galaxy, free against stabilized centre, ε, PA and profile;
3. planted faint halo, the stability-bias trade-off.

A fourth column is possible for the edge-on rescue (a flat galaxy that failed before 1.6.0
and fits now, with the thin-ring rows marked). Redraw from saved fit tables, not QA
screenshots.

### Figure 4: multi-band estimators (conditional)

1. schematic of the block design matrix;
2. planted color-gradient mock with a known band-dependent structure;
3. forced, independent and joint recovery of profile and geometry.

Only if multi-band stays in the main paper.

### Table 1: method modes and their purpose

Columns: capability, choice, intended use, main assumption, default. Rows: OLS or WLS;
polar or eccentric-anomaly sampling; post-hoc, ISOFIT-original or in-loop harmonics;
cubic or bilinear read (and the switch); mean, median or adaptive statistic; free,
regularized or locked outer geometry; first-ring retries and moment rescue; forced or free
(and, if kept, joint multi-band) geometry. Not a competitor feature matrix.

### Table 2: stop codes (small, optional)

Rows `0, 1, 2, 3, −1`: meaning, whether the ring seeds the next one (0-2 do), what the row
reports (the best iteration, also for 3 and −1), and what a pipeline should check (code 3
rows are poor [C3]; locked rings often carry −1 [C4]). Can be folded into prose.

## Compact pseudocode for Figure 1 or an appendix

Matches `isoster/driver.py: fit_image` and `isoster/fitting.py: fit_isophote` in 1.6.0
(unchanged in 1.7.0, which changes multi-band fits only; 1.8.0 runs the default ring's loop
in `isoster/ring_loop.py`, with the same steps). Brackets give the audit IDs.

```text
function fit_image(image, mask, variance, start, options):
    prepare inputs: 2-D float image (±inf -> NaN), boolean mask,
        invalid variance entries -> NaN                                         [K2, V2]
    if a template is given: return forced_photometry(template)                  [F1-F3]
    centre <- start.centre, or the middle of the pixel grid ((w-1)/2, (h-1)/2)  [D1]
    a_max  <- options.maxsma, or max(h, w)/2
    flag non-finite pixels as bad; compute cubic-spline coefficients once       [S3]

    # first ring                                                                [D2, D3]
    anchor <- fit_ring(sma0, centre, eps0, pa0)
    if anchor's stop code is not 0, 1 or 2:
        try the first max_retry entries of a fixed schedule of (radius, eps, pa)
            at the same centre; keep the first acceptable ring
        then probe the next (fail_count - 1) growth steps from the original start
        then, if retries are enabled: refit at sma0, then 2 sma0, from the eps and PA
            of the second moments of the bright region around the centre
    if no acceptable anchor:
        warn FIRST_FEW_ISOPHOTE_FAILURE; skip both growth loops (the result holds
            at most the central pixel row)

    # inward growth                                                             [D4]
    seed <- anchor
    for a in sma0/(1+astep), sma0/(1+astep)^2, ... while a >= max(minsma, 0.5):
        ring <- fit_ring(a, seed.geometry, gradient test off); keep ring
        if ring's code is 0, 1 or 2 (any code if permissive): seed <- ring

    if minsma <= 0: central row <- pixel at the centre of the last seed (innermost accepted ring)   [D5]

    # outward growth                                                            [D6, L1, L6]
    seed <- anchor; settings <- options
    for a in sma0(1+astep), sma0(1+astep)^2, ... while a <= a_max:
        ring <- fit_ring(a, seed.geometry, settings); keep ring, whatever its code
        if ring's code is 0, 1 or 2 (any code if permissive): seed <- ring
        if the read switch is on and two consecutive rings are noise-dominated:
            read bilinearly from here on; record the switch radius
        if the LSB lock is on and not yet engaged:
            count consecutive trigger rings (code -1, gradient >= 0, or
                relative gradient error > 0.3); reset the count otherwise
            if the count reaches 2:
                frozen <- the ring just before the streak
                settings <- options with centre, eps, PA fixed at frozen, median statistic
                seed <- frozen

    rows <- [central row] + inward rings (ascending a) + outward rings
    flag rows with a(1 - eps) < 1 pixel                                         [O3]
    if requested: add the curve of growth                                       [P1]
    return rows, the resolved configuration, metadata (retries, rescue, lock, switch)

function fit_ring(a, start_geometry, settings):
    geometry <- start_geometry; best <- none
    for i = 0 .. maxit-1:
        read N = max(64, int(2 pi a)) samples on the ellipse, cubic or bilinear;
            drop masked, off-image, non-finite and invalid-variance samples     [S1-S7]
        sigma-clip about the ring mean
        if too large a share of the unmasked samples was clipped (fflag):
            stop code 1; leave the loop                                         [C2]
        if fewer than 6 samples remain: stop code 3; leave the loop             [C1]
        fit I0 + A1 sin t + B1 cos t + A2 sin 2t + B2 cos 2t (OLS, or WLS with 1/sigma^2);
            if singular: stop code 3; leave the loop                            [H1-H3]
        rms <- scatter of the samples about the fit
        gradient <- the cached one-sided gradient, or measure it now (rings at a and
            a(1+astep), both clipped; a second baseline if the first is poor)   [G1-G5]
        outward only: gradient test; second failure -> stop code -1; leave the loop
        if this iteration's largest geometry harmonic is the smallest so far:
            best <- this iteration                                              [H8]
        if i >= minit and |largest harmonic| < conver * scale * max(rms, sigma_bg):
            stop code 0; leave the loop                                         [H6]
        step <- Jedrzejewski correction of the parameter of the largest harmonic [H4]
        step <- step * damping (0.7, less at low gradient S/N)
        outward, if enabled: step <- step / (1 + lambda s^2)                    [L2]
        cap the step; eps <= 0.95, below 0 reflect it and turn PA by pi/2
            (with a fixed PA stop at eps = 0); PA modulo pi                     [H5]
        if geometry convergence is on, i >= minit and the geometry has been
            stable for 3 iterations: stop code 0; leave the loop                [H7]
    if the loop ran out: stop code 2
    report the best iteration:                                                  [I1-I4, E1]
        intensity = average of its clipped samples (mean, weighted mean or median)
        intens_err, intens_err_with_geometry, usable_fraction, geometry errors
        higher harmonics: fitted per order on its samples, divided by a |grad_harmonic|
            (centred, on the reported ellipse), or zeros if the ring does not qualify   [HH1-HH4]
```

The published version uses scientific nouns, not internal function names, and shows forced
photometry as a short side branch.

## Material to move out of the main Method section

- module tree and public API inventory;
- all configuration fields and their defaults (65 single-band, 74 multi-band) and the
  validation rules;
- installation, dependencies, JIT compilation (numba) and command-line use;
- the FITS column list and ASDF examples;
- benchmark campaign machinery;
- a long competitor feature matrix;
- roadmap promises;
- full synthetic-demo scripts.

Cite these as online documentation, put them in appendices, or archive them with the
reproducibility package.

## Drafting gates

Settled since the 2026-08 version: the eccentric-anomaly OLS error scaling (fitted model
and angle); the gradient's value and error from one ring statistic; invalid variance
entries dropped rather than clamped. The pre-drafting review's code items were fixed in
1.6.0 (`docs/archive/review-pre-drafting-2026-12-03.md`).

The Method prose begins after these are settled:

1. **Session B: done on isoster 1.7.0.** Speed against
   photutils (controlled protocol), the lazy-gradient ablation, the mock and SGA campaigns,
   the harmonic amplitude ratio and multi-band speed were re-measured on 1.7.0 and
   archived with version, commit, date and machine (2026-12-05/06), and the three-way
   timing on 2026-12-08 (unit B7, shared machine). Still open: the independent check of a
   sample of the new numbers (unit B9), and whether to re-time on 1.8.0.
2. **Reference configuration.** Which configuration the paper calls "isoster" in each
   figure. The round-2 headline arm uses eccentric anomaly; the default does not. On
   1.7.0 the default is nearly as accurate (truth RMS 0.542 % against 0.437 % on the
   disks, 0.565 % against 0.535 % on the ellipticals, `log_on`), so the default is a
   defensible choice; eccentric anomaly cost 1.64 times the fit time in isoster 1.7.0
   (roughly 7 times in 1.8.0, whose default fit is much faster).
3. **Error bars.** Which intensity error the profiles show (recommended:
   `intens_err_with_geometry`; `intens_err` only beside photutils), and which stop codes
   the profiles keep.
4. **Multi-band.** Main text, appendix, or a later paper.
5. **LSB reference configuration.** Outer regularization, lock, or neither. The evidence
   is now on 1.7.0 (units B4, B2) and says the default-strength regularization does not
   hold a contaminated centre; a planted-halo test is still missing.
6. **Eccentric-anomaly recovery map** (Section 3.1), still missing.
7. **Documents.** Fix the canonical documents listed in the audit's "Documents that disagree
   with the code" and the technical-chapter items of the pre-drafting review before
   reusing chapter text.
