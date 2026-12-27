# Multi-Band Isoster

> **The default configuration is supported; some options are not.** See
> "Status" immediately below for exactly where the line falls. The
> public API and the Schema-1 output layout may still change between
> releases — that is a statement about interface stability, not about
> the correctness of the fit, and it is what the `isoster-mb` CLI
> banner refers to.
>
> History: Stage-1 (joint fit) shipped 2026-04-30; the Stage-3 backport
> campaign + Phase 39 finalization shipped 2026-05-04; the maturity
> campaign (joint-WLS gradient pooling, geometry-parameterised solve,
> shared-*shape* higher harmonics, `loose_validity` repair) merged to
> `main` on 2026-08-15. The locked design record (24 decisions captured
> from a structured interview before any code was written) and the record
> of the maturity campaign are the authors' internal notes
> (`docs/agent/`, which is not in the repository); this page carries
> what they decided.

## Status

The default configuration — shared validity, joint intercepts, the
geometry-parameterised solve and `independent` higher harmonics, in OLS or WLS —
is **supported**, not experimental, as of 2026-08-15. Two features keep their own
warnings and are called out where they appear below:

- `multiband_higher_harmonics ∈ {simultaneous_in_loop, simultaneous_original}`
  are **experimental** and emit a `UserWarning` when selected, because the
  single-band equivalent has benchmark regressions;
- `loose_validity=True` is **supported but non-default**. It is repaired and
  tested end to end, and it does *not* warn. It is a masking-policy choice
  (§"Validity policy" below), not an unfinished feature.

Real-data validation is concentrated on a small number of targets. The B=5
results quoted below (the Performance section and the Stage-1 performance bar)
were measured on real five-band asteris cutouts in May 2026, with the code of
that date. The cutouts are kept on the development machine, outside the
repository (`~/Downloads/asteris/objs`, the scripts' default; the outer
regularization demonstration was rerun on them under 1.7.0 on 2026-12-05, see
`docs/08-outer-regularization.md`), but the May timings have not been
re-measured since and are labelled as historical where they appear. Committed,
reproducible B=5 coverage is synthetic only.

Unlike the timings in the technical chapter, none of the multi-band numbers on
this page are checked against an archive. Most are not produced by a committed
harness either; the exception is the 1.7.0 section on flux units, whose numbers
come from the scripts in `benchmarks/mb_band_noise/` (commands in its README).
Treat them as recorded measurements with a date attached.

## Shared higher harmonics mean a shared *shape*

`multiband_higher_harmonics='shared'` fits one dimensionless, Bender-normalised
shape coefficient across bands, and writes each band's own raw amplitude back
into Schema 1.

This matters because a common shape deviation produces raw amplitude
`A_n_raw = -A_n_norm · sma · grad_b` in band `b` — proportional to *that band's*
radial gradient. Writing one identical raw value into every column therefore
cannot represent one shared shape once the gradients differ, and because
plotting divides by each band's own gradient, the reported normalised amplitudes
came out band-dependent *and* dependent on the bands' arbitrary flux units. For
a planted shape of 0.02 in both bands:

| units | reported normalised a4, band g | band r |
|---|---|---|
| original | 0.02000 | 0.02000 |
| band r × 10 | 0.11000 | 0.01100 |
| band r × 0.1 | 0.01100 | 0.11000 |

After the reparameterisation both bands report 0.02000 at every rescaling. The
raw per-band columns now legitimately differ — that is what a shared shape looks
like in raw units — and the invariant to check is that they *normalise* to one
value.

**The `simultaneous_in_loop` and `simultaneous_original` modes still fit one
amplitude shared by every band**, so they represent a shared intensity residual
rather than a shared shape. Under `band_noise_normalization` (1.7.0) that
amplitude is in each band's noise units and is stored as the amplitude times the
band's noise scale, so the raw columns differ between bands; with the switch off
they are identical, as in 1.6.0. That is a further reason those
modes keep their experimental warning, and it is why they no longer agree with
`shared` column-by-column. The default `independent` mode is unaffected: it fits
each band separately from its own gradient and was always self-consistent.

## Fits independent of each band's flux units (1.7.0)

Up to 1.6.0, multiplying one band's image by a constant `k` (a change of that band's
flux unit) moved the joint geometry. On five two-band Sersic mocks, with
`k = 0.5, 2, 10`, `nclip` 0 and 1, the ellipticity moved by up to 8.01e-02 and the
centre by up to 6.89 px without variance maps, and by up to 2.81e-02 and 5.49 px with
variance maps scaled by `k²`; up to 36 rings of a fit changed their iteration count or
stop code (`benchmarks/mb_band_noise/rescale_mocks.py`). Every quantity the fitter
compares across bands was in raw flux units: the weight of a band in the
geometry-parameterised solve (`w_b·grad_b²/var_b`, with `var_b = 1` without maps), the
pooled one-sided gradient that drives the `maxgerr` test, the step damping and the LSB
lock, the convergence scatter pooled over the bands, and a single raw `sigma_bg`.

Since 1.7.0 `fit_image_multiband` brings every band to its own noise units before the
fit (`band_noise_normalization=True`, the default):

1. It measures each band's noise scale `s_b`, in the band's flux units, and records
   where it came from (`result['band_noise_sources']`):
   - `given`: the user's `band_noise` (a list or a `{band: value}` dict); nothing is
     measured;
   - `variance_map`: with variance maps, the square root of the median of the map's
     finite positive entries;
   - `image`: without maps, a robust estimate from second differences of pixels
     two apart, `1.4826 · MAD / √6` (a second difference `x[i-2] - 2x[i] + x[i+2]`
     of white noise has variance `6σ²`, and it cancels a constant or linear
     background and most of a smooth galaxy profile). Horizontal and vertical
     differences are both used; a difference that touches a masked or non-finite
     pixel is dropped. The spacing of 2 (user decision, 2026-12-05) reads noise that
     resampling has correlated between neighbouring pixels, which spacing 1 reads
     as lower noise; the price is four times the leak of a steep profile's curvature
     (numbers below). Blank runs are dropped too: a difference whose five pixels
     `x[i-2] … x[i+2]` are all equal, as in an area without data filled with zeros
     or a constant (off a survey footprint), which would otherwise pull the estimate
     down (see "Blank areas" below);
   - `fallback`: when that gives zero or a non-finite number, with a `UserWarning`
     that names the band and the source it used. With maps, a map without a usable
     (finite, positive) entry falls back to the second differences of the image.
     Then, or without maps when the second differences are unusable (every one
     masked or blank) or mostly exactly zero (an image without noise whose light is
     flat or planar), the robust spread of the band's pixel values. Both of these
     scale with the band's flux, so the fit stays independent of its units: with a
     band that is a noise-free plane, multiplying it by 1000 moved the geometry by
     7.11e-15. Only the last resort, 1.0 for a constant or empty band, does not
     follow the units (the same test moved the geometry by 1.05e-05).

   A noise-free image is not a fallback case. The curvature of the galaxy profile
   is read as noise: a noise-free Sérsic band (n = 1.5, intensity 300 at
   r_e = 11 px) gives `s_r = 0.014037` from the image, with no warning, and the fit
   then weights it as if it were almost noiseless. Pass `band_noise`, or variance
   maps, for noise-free mocks.

   The estimates read a regular grid of about 10,000 positions per direction
   (about 20,000 differences), or the whole image when fewer than 1,000 differences
   are usable, so their cost hardly grows with the image.
2. It divides each band's image by `s_b` and its variance map by `s_b²`; a `sigma_bg`
   value is divided by its band's `s_b`. The fitter itself is unchanged.
3. After the fit it multiplies every column in a band's flux units back by `s_b`:
   `intens_<b>`, `intens_err_<b>`, `rms_<b>`, the debug `grad_<b>`,
   `grad_error_<b>` and `grad_harmonic_<b>`, the aperture sums `tflux_e_<b>` and
   `tflux_c_<b>`, the curve of growth `cog_<b>` and `cog_annulus_<b>`, and the raw
   harmonic columns `a<n>_<b>`, `b<n>_<b>` and their errors when `harmonics_shared` is
   true. The `independent` harmonics are dimensionless and are not touched.
4. The pooled columns `grad`, `grad_error` and `rms` stay in noise units: they add
   numbers of different bands, so they have no flux unit. Read them as
   dimensionless (a gradient of `-3` is three times each band's noise per pixel).

The fit then does not depend on any band's flux units. On the same five mocks the
ellipticity moved by at most 1.72e-13, the centre by at most 3.67e-11 px, and no
iteration count or stop code changed; `tests/multiband/test_band_noise_mb.py` checks
it for clipping on and off, shared and loose validity, joint and `ref` combination,
the `shared` and `simultaneous_*` harmonics, the LSB lock, the central and outer
regularizations, decoupled intercepts, per-band `sigma_bg`, a given noise, the curve of
growth and forced photometry: the rescaled band's flux columns scale by `k`, every
other column is unchanged.

**What changes in the weighting.** In noise units a band's weight in the solve is
`w_b · (grad_b/s_b)²`: the signal-to-noise of its gradient, which is what a variance
map already gave. A fit without maps therefore now weights the bands as a fit with
maps does. On two-band mocks with a known geometry (`benchmarks/mb_band_noise/accuracy_mocks.py`,
30 noise draws; median over the draws of each fit's median |eps error| over its rings):

| mock | 1.6.0, no maps | 1.7.0, no maps | 1.6.0, maps | 1.7.0, maps |
|---|---|---|---|---|
| bands with very different noise (0.05 and 2.0) | 2.01e-03 | 1.48e-04 | 1.46e-04 | 1.48e-04 |
| the same, band r in units 1000 times larger | 5.04e-03 | 1.48e-04 | 1.46e-04 | 1.48e-04 |
| similar bands (noise 1.0 and 1.2) | 1.74e-03 | 1.77e-03 | 1.72e-03 | 1.76e-03 |
| different profiles (n = 1 and n = 4) | 4.53e-03 | 4.07e-03 | 4.53e-03 | 4.53e-03 |
| 400 unmasked stars | 3.11e-02 | 3.42e-02 | 3.24e-02 | 3.24e-02 |
| galaxy filling the image | 1.09e-02 | 1.04e-02 | 1.10e-02 | 1.07e-02 |
| noise from the source (sky 0.3 and 0.5) | 1.48e-02 | 1.32e-02 | 1.28e-02 | 1.28e-02 |
| 30 masked stars per band | 1.95e-03 | 1.93e-03 | 2.00e-03 | 2.03e-03 |

Where the bands' noise differs, the fit without maps now matches the fit with maps;
where it is similar, little changes. The crowded field is the exception: the unmasked
stars inflate the image estimate in both bands, by different amounts (1.44 and 1.34 times
the noise, below), and the fit without maps is less accurate than 1.6.0's there. With
maps the normalization only changes the units the fit runs in (the last two columns
differ by rounding-level steps that change the path of a few rings). The "1.7.0, no
maps" column is measured with the spacing-2 estimate (`accuracy_summary.txt`); with the
spacing-1 estimate first implemented (`spacing1_accuracy_summary.txt`) it read 1.71e-03,
4.50e-03, 3.06e-02, 1.07e-02, 1.30e-02 and 1.94e-03 in the rows whose value changed.

**`band_weights` keep their meaning** as a relative preference between bands; the
effective weight of a band is `w_b / s_b²` in raw units. If you set the weights to
`1/σ_b²` by hand to compensate for different noise, set them back to 1: with the
normalization on, the noise would be counted twice.

**`sigma_bg`** may now be one value per band (a list in band order or a
`{band: value}` dict, each in its band's units); a single number keeps its 1.6.0
meaning, the same raw value in every band. With per-band values, each band's errors
are floored at its own value, and the convergence floor is
`sqrt(Σ w_b σ_b² / Σ w_b)` (the reference band's value under `ref`); in noise units it
is the same rule.

**Forced photometry and `harmonic_combination='ref'`** are normalized too, so their
columns are in the same units and their result records the same scales. Their per-band
columns do not change beyond rounding (forced photometry measures each band on its own;
under `ref` the geometry comes from one band), except one: under `ref`, `rms_<b>` of a
non-reference band is its scatter about a model that carries the reference band's
harmonic amplitudes, which in 1.6.0 were in the reference band's flux units (multiplying
the reference band by 10 changed it by up to 0.7 %); it is now in noise units and
independent of the units.

**Not normalized.** One-band calls (fitted by single-band isoster, which never
depended on the flux unit), and the per-ring function
`fitting_mb.fit_isophote_mb` called directly, which fits the arrays it is given.

**Switch.** `band_noise_normalization=False` gives the 1.6.0 fit (in 1.7.0 bit for bit,
checked on every multi-band harness set and on 64 fits covering every option; since 1.8.0
to rounding, apart from 1.8.0's `fix_pa` and central-regularization corrections); it
records no noise scales. It is a temporary switch, to be removed after a release or two.

**Results saved before 1.7.0.** A FITS or ASDF result written by 1.6.0 or earlier has no
`band_noise_normalization` in its config, and its fit ran without the normalization.
`isophote_results_mb_from_fits` and `isophote_results_mb_from_asdf` read the missing key
as `False`, so the loaded config describes the fit that ran: refitting the 1.6.0 files in
`tests/fixtures/files_1_6_0` from their loaded config reproduces them (exactly in 1.7.0,
to rounding since 1.8.0), whereas the new default would have moved eps by up to 3.29e-03. A config you write yourself is
different: a YAML file for `isoster-mb`, or keyword arguments, without the key takes the
new default, `True`.

**On the comparison harness** (`benchmarks/prepaper_fixes`, 1.7.0 against 1.6.0,
`outputs/benchmark_mb_band_noise/compare_after_band_noise.log` and `mock_truth_1d.log`):
single-band sets are identical. On the 96 SGA-2020 galaxies (g, r, z with variance maps)
most rings change only by rounding (median change of eps 3.4e-11), 122 rings swap stop
code between -1 and 0 (63 one way, 59 the other) because the pooled gradient behind the
`maxgerr` test is now in noise units, a few outermost rings move, and the 2-D residuals
do not change (median fractional residual 0.09508 to 0.09512 in g). These sets use the
variance maps, so the spacing of the image estimate does not touch them (identical with
either spacing, `compare_spacing2_vs_spacing1.log`). On the noisy mocks without maps
(`mb_mock`, two bands of equal signal-to-noise in different units) the 1-D geometry gets
closer to the truth (median eps error 0.0012 to 0.00105, 80 cases better and 38 worse;
0.00102, 80 and 37, with the spacing-1 estimate) and so do the 2-D residuals in the inner
and middle regions. With three bands and loose validity (`mb_mock_loose`) the change is
small and slightly favourable (median eps error 0.000957 to 0.000946, 40 better and 21
worse); with the geometry fixed (`mb_mock_fixed`) the intensities agree to rounding and
8 rings at a flux ratio of 100 between bands now pass the gradient test.

**Cost.** Five alternating runs of frozen copies of 1.6.0 and 1.7.0 with the spacing-1
estimate (the spacing-2 estimate reads the same number of differences; its own cost is
below)
(`benchmarks/mb_band_noise/timing.py`, `outputs/benchmark_mb_band_noise/timing_summary.txt`;
median over rounds): the 57-ring two-band mock 33.9 to 34.9 ms without maps (+2.9 %) and
37.5 to 37.2 ms with them; 40 two-band SGA-2020 galaxies 2032.9 to 2068.5 ms with maps
(+1.8 %) and 1847.0 to 1867.1 ms without (+1.1 %); a 2001 x 2001 px two-band mock 291.5
to 311.4 ms without maps (+6.8 %) and 345.3 to 347.7 ms with them (+0.7 %). The
normalization itself (estimate, division, scale-back) is 1.3 to 4.9 ms of the 2001 px
fit with the spacing-1 estimate and 4.5 ms with spacing 2 (`overhead.py`, the same fit
with the switch on and with pre-divided input and the switch off); the rest of the 2001 px difference is the fit on noise-unit numbers taking
a different path (188 instead of 168 gradient measurements there). Without maps the
estimate costs about half a millisecond per band whatever the image size, which is the
+2.9 % of the small 256 px mock.

**Accuracy and cost of the estimate** (`benchmarks/mb_band_noise/noise_estimate.py`,
`outputs/benchmark_mb_band_noise/noise_estimate.log`; the spacing-1 numbers in
`spacing1_noise_estimate.log`). On the eight mocks of the table above (seed 0) the grid
estimate is 0.971 to 1.004 times the whole-image value. Against the injected noise, on
the mocks without stars whose sky noise is 1 or more, it reads 0.993 to 1.014 times
(0.983 to 1.009 at spacing 1), 1.0142 in the band with the steep n = 4 centre (0.9917).
Spacing 2 picks up four times the curvature of a steep, bright profile: the band of noise
0.05 under a galaxy with `I_e = 100` reads 1.11 times its noise
(1.05). It reads 1.44 and 1.34 times in the crowded field (1.24 and 1.18), and 1.70 and
1.65 times the sky noise where the source's own noise dominates (1.71 and 1.66). Such
biases matter only where they differ between bands: the fit uses the ratio of the
bands' scales.

On SGA-2020 demo cutouts (g, r, z, masks applied; 8 galaxies taken evenly from the list
plus three northern ones), the grid estimate is within 0.0253 of the whole-image one
(relative) and the map estimate within 0.0037. Against the root median of the variance
map, the image estimate reads:

- six southern galaxies (DECaLS): 0.910 to 1.053 at spacing 2 (0.784 to 0.900 at
  spacing 1, `spacing1_noise_estimate.log`). The ratio of two bands' scales, which is
  what the fit uses, agrees with the map's within 11 % at either spacing;
- five northern galaxies (declination above 32.4 deg, the BASS and MzLS footprint of DR9): 0.468 to
  0.490 in g and r at spacing 2, and in the whole-image scan 0.205 to 0.213 at spacing 1
  and 0.466 to 0.526 at spacings 2, 3, 4 and 6; z reads 0.862 to 0.947 at spacing 2.
  The image and the map disagree by about a factor of 2 in g and r out to spacing 6, and
  the z to r ratio of the scales is 3.20 to 5.03 by the image against 1.76 to 2.71 by
  the map. The cause is not established.

**Use variance maps for resampled coadds.** Without them the fit weights the bands by
ratios that can be off by a factor of 2 on such data. Cost per band, median of 15
calls: 0.56 to 1.35 ms for the image estimate from 256² to 4000² px (the whole image
would take 3.1 to 894.7 ms), 0.06 to 0.10 ms for the map estimate, against 0.01 to 3.19
ms to divide the image by the scale.

**Blank areas.** Survey cutouts often fill the area outside the footprint with zeros: on
the SGA-2020 cutout of PGC1141731, 7.4 % of the g pixels and 12.8 % of the r pixels are
exactly zero, where the inverse variance is 0. Left unmasked, such an area (or one filled
with any constant) gives second differences that are exactly zero, and these pulled the
image estimate down with no warning: a band with noise 2.0 read 0.829, 0.390 and 0.069
times its noise with 19.8, 39.7 and 49.6 % of its columns zero-filled, and at 54.5 % the
estimate was zero and the band fell back to the spread of its pixel values, 17.498 times
its noise. The image estimate now leaves out blank runs, differences whose five pixels
`x[i-2] … x[i+2]` are all equal, and warns, naming the band, when they are more than 10 %
of its usable differences. The same band then reads 1.091, 1.124 and 1.110 times its
noise (1.095, 1.112 and 1.097 with the strip masked instead), and 1.095 at 54.5 %; on
PGC1141731 the image estimate over the map's went from 0.877 to 0.959 in g and from
0.897 to 1.071 in r (0.963 and 1.072 with the zero pixels masked)
(`benchmarks/mb_band_noise/blank_runs.py`, `outputs/benchmark_mb_band_noise/blank_runs.log`).

The rule asks for five equal pixels, not the difference's three, because integer images
repeat values by chance. On Poisson and rounded-Gaussian integer images with noise 0.5
to 6 counts (560 draws each), dropping differences whose three pixels are equal changed
the estimate in 52 and 42 draws, by up to a factor of 2; dropping runs of five changed it
in none. Continuous noise has no blank runs: on the eight mock scenarios above (seeds 0
to 4, grid and whole image) the estimate is bit-identical, and among the SGA cutouts of
the previous paragraph only PGC3080469 moved (0.6 % zero pixels in r; image over map
0.948 to 0.953, `noise_estimate_blank_runs.log`). Masking such areas, or passing
variance maps, is still the better choice.

On integer images the estimate is coarse for another reason, unchanged by the rule: the
second differences are integers, so their median absolute deviation is too. On Poisson
sky with noise 1, 2 and 5 counts (sky levels 1, 4 and 25) it reads 1.2105, 0.9079 and
0.9684 times the noise (median of 20 draws).

## Backport status: shipped vs not-shipped vs experimental

The table below tracks every Stage backport from single-band into the
multi-band path, plus the Phase 39 finalization. Use it to decide
whether the feature you want is available in this code path.

| Stage | Feature | Status |
|---|---|---|
| 1 | Joint multi-band fit (shared geometry, per-band intensities + harmonics) | ✅ shipped |
| A | `integrator='median'` for `intens_<b>` (decoupled mode) | ✅ shipped |
| B | `outer_reg_*` step damping measured against the ring's own noise (1.3.0 rule; centre, eps and PA all damped by default, as in single-band) | ✅ shipped |
| C | `lsb_auto_lock` family (matrix-mode lock, anchor capture, debounce) | ✅ shipped |
| D | `compute_cog` per-band curve-of-growth + `sky_offsets` post-hoc kwarg | ✅ shipped |
| F | `central_reg_*` (central geometry penalty, in noise units since 1.3.0) | ✅ shipped |
| H | Forced-photometry mode (`template_isophotes`) | ✅ shipped |
| H.1 | Post-hoc per-band harmonics in forced mode | ✅ shipped |
| I | ASDF I/O symmetry (`isophote_results_mb_to_asdf` / `_from_asdf`) | ✅ shipped |
| J | Parallel CLI (`isoster-mb` console script, separate from `isoster`) | ✅ shipped |
| 6 | Higher-order harmonic modes: `independent` / `shared` / `simultaneous_in_loop` / `simultaneous_original` | ✅ shipped (`simultaneous_*` carries an experimental warning) |
| E | Pull of the outer rings toward an inner reference geometry | ❌ dropped. The single-band version was removed in 1.3.0 after it was shown to damage ellipticity and intensity profiles on mocks with a known answer (`docs/08-outer-regularization.md`, section 6.2). |
| G | `'adaptive'` integrator | ⏸ deprioritized — superseded by Stage-C `lsb_auto_lock`. |
| — | ISOFIT (`simultaneous_harmonics` flag from single-band) | ❌ not ported. The Section-6 `multiband_higher_harmonics` enum is the multi-band replacement. |

## Known limitations and gotchas

Read this list before running multi-band on real data. Most items are
real-data findings codified during the Stage-3 campaign and the
pre-merge review pass.

1. **The outer regularization was redesigned in 1.3.0; multi-band results
   with it are not yet benchmarked.** Up to 1.2.4 the damping saturated
   (any positive eps / pa weight froze that parameter), which is why the
   multi-band default was center-only, `{1, 0, 0}`. The damping factor
   of that rule contained the squared inverse gradient in image flux
   units, which is very large in the faint outskirts. The 1.3.0 rule
   measures each step against the ring's own noise and leaves
   well-measured parameters free, so the default is now `{1, 1, 1}` as
   in single-band. The evidence for the new rule
   (`docs/08-outer-regularization.md`, section 6) is single-band; check
   the QA figures when you use it on a multi-band fit.

2. **`lsb_auto_lock` is for cD / massive ellipticals only.** On barred /
   spiral targets the lock fires inside the disc (sma ~ 100 px, well
   before the LSB regime) and pins outer geometry to the bar shape. The
   MAD-based scatter metric does NOT catch this; visual QA on the
   comparison panel does. The field docstring carries the galaxy-type
   caveat.

3. **Forced-photometry mode silently ignores several iteration-only
   features.** `lsb_auto_lock`, `use_outer_center_regularization`,
   `use_central_regularization`, `harmonic_combination='ref'`,
   and `multiband_higher_harmonics ∈ {shared,
   simultaneous_in_loop, simultaneous_original}` are no-ops under
   forced extraction. The driver emits a `UserWarning` listing which
   features were dropped (review fix B2).

4. **Bender-normalized harmonics are required for interpretation.** Raw
   `a_n_<b>` / `b_n_<b>` values scale with local flux and are NOT
   directly comparable across bands or rings. Under the raw-storage modes
   (`shared`, `simultaneous_*`) always plot `-A_n_raw / (a · dI/da_b)` per
   band — the signed per-band gradient. Under `independent` the stored values
   are already normalized and must be plotted as they are. The repo plotting
   helpers pick the right branch from `result['harmonics_shared']`
   (see `CLAUDE.md`). Forced photometry always stores per-band,
   already-normalized harmonics, so it returns `harmonics_shared=False`
   in every mode. The gradient of the normalization, `grad_harmonic_<b>`,
   is stored only with `debug=True`; without it the plotting helper falls back to a finite
   difference of `intens_<b>` against `sma`, so the "all bands normalize
   to one value" check of `shared` mode is exact only with `debug=True`.
   When `harmonics_shared` is true the QA figure draws its residual
   models without harmonics, because the renderer cannot draw raw
   amplitudes.

5. **PSF-matched inputs assumed.** No PSF handling in the driver. If
   the per-band PSFs differ, isophotes whose SMA is comparable to the
   worst PSF FWHM will carry PSF-mismatch artifacts; the user must
   accept that or PSF-match upstream.

6. **Variance maps are all-or-nothing.** Either every band has one
   (full WLS) or no band has one (full OLS). Mixed-mode rejection at
   driver entry.

7. **`compute_cog`'s raw curve-of-growth dips past the LSB transition**
   on real data because the joint solver's `I0_b` carries residual sky
   (~ −1×10⁻³ e⁻/s on denoised cutouts, even after upstream
   sky-subtraction). Use the `sky_offsets` post-hoc kwarg on
   `compute_cog_mb` to apply an outermost-tail-derived offset before
   plotting `cog`/`r1/2`. Demos under
   `examples/example_asteris_denoised/` apply this explicitly between
   FITS write and QA plot generation; raw FITS files always preserve
   uncorrected `intens_<b>`.

8. **Single-band `integrator='median'` requires
   `fit_per_band_intens_jointly=False`.** The matrix-mode joint LS
   solve cannot host a median (non-linear). The validator hard-errors
   the combination at config construction with a remediation hint.

9. **Sample-validity is shared across bands by default.** A sample is
   dropped from the joint solve if any band's mask flags it, any band
   has NaN there, or any band's variance is non-positive. Set
   `IsosterConfigMB.loose_validity=True` to relax this — see the
   "Loose validity (D9 backport)" subsection below for per-band-drop
   semantics, the `n_valid_<b>` column, and the optional
   `loose_validity_band_normalization` knob.

10. **Forced-mode `intens_err_<b>` (OLS) uses the population std.**
    `extract_forced_photometry_mb` returns `np.std(intens) / sqrt(n)`
    for the mean integrator and `sqrt(π/2) · np.std(intens) / sqrt(n)`
    for the median integrator (Gaussian-asymptotic median SEM),
    matching single-band `extract_forced_photometry`. Review fix H4
    originally used `ddof=1` here, leaving the two paths disagreeing by
    `sqrt(N/(N-1))` — about 0.8% at 64 samples. For `n < 2` the error
    is `NaN` rather than a misleading 0.0, as in single-band since
    1.6.0 (single-band reported 0.0 before). WLS branch: `1 / sqrt(Σ
    1/var_i)` is the exact MLE error. Like single-band, since 1.6.0 it
    reports the same average of the clipped samples as a free fit, the
    median under the median integrator (before, the
    inverse-variance-weighted mean regardless of `integrator`).

11. **Central-pixel `intens_err_<b>` reads the variance map under
    WLS** (review fix H3). In OLS mode (no variance map provided) the
    central-pixel record still reports `intens_err_<b> = 0.0` because
    a single sample admits no internal error estimate. `rms_<b>`
    stays `0.0` in both modes.

12. **`fit_image_multiband` does NOT mutate the user's
    `IsosterConfigMB`** (review fix H1). Internal resolution like the
    WLS / OLS variance-mode tag goes onto a `model_copy` so the
    caller's instance is safe to reuse across runs.

13. **`loose_validity=True` is supported but not yet the default.** Every
    band keeps its own surviving samples instead of the cross-band
    intersection. This matters more than it sounds: shared validity
    drops a sample from *every* band whenever *any* band rejects it, and
    on the HSC demo with its real per-band masks that discards 18-27% of
    usable samples routinely — and at one radius, where band g is fully
    masked, it discards **everything**, failing an isophote that r and i
    could each measure with 370 samples.

    Four defects were repaired in the 2026-08-15 maturity pass:

    - Forced photometry now honours the flag end to end (per-band
      sampling, clipping, statistics and jagged harmonics). An isophote
      fails only when *every* band is empty.
    - `intens_err_<b>` keeps its joint covariance when
      `fit_per_band_intens_jointly=True`; the direct ring SEM was
      understating by ~34% under incomplete angular coverage.
    - B=1 combined with `loose_validity=True` is now rejected at
      configuration time rather than failing every isophote mid-fit.
    - A test asserting that *all* locked rows share geometry was
      over-tight and has been corrected — see the note below.

    `compute_joint_gradient` now samples in the same validity mode as the
    solve, so the numerator and denominator of every geometry correction
    describe one sample set. It previously sampled shared-validity
    regardless, which let a single fully-masked band collapse the joint
    gradient to the "no usable ring" sentinel while other bands had full
    rings.

    **Not a defect:** the `lsb_auto_lock` trigger row carries its own
    geometry rather than the anchor's. It is fitted before the locked
    config exists, and `lsb_locked=True` there means "the lock committed
    here", not "this row is frozen"; the anchor is identified separately
    via `lsb_auto_lock_anchor_sma`. Single-band behaves identically. Only
    the rows with `lsb_auto_lock_anchor=False` are frozen, and those do
    share the anchor's geometry exactly in both validity modes.

14. **Ring reads use the same kernel as single-band.** `IsosterConfigMB` carries
    `sampling_interpolation` (default `"cubic"`, as in single-band since 1.1.0)
    with the same `sampling_cubic_min_sma` / `sampling_cubic_max_sma`
    fallbacks. The driver prefilters every band once per fit (9.98 ms for two
    500 px bands, 24.02 ms for five, isoster 1.7.0) and a numba kernel reads the
    coefficient stack, matching scipy's cubic read to 1e-14; the forced-photometry
    path and the B=1 delegation use the same field. Before 1.1.1 the multi-band
    sampler always read bilinearly, so a band fitted inside a stack differed from
    the same band fitted alone by the whole bilinear read bias: on the
    PSF-convolved n=2 Sersic of `tests/multiband/test_sampling_interpolation_mb.py`,
    1.009 % RMS and 2.549 % at worst (isoster 1.7.0 with the multi-band read set
    back to bilinear). With the cubic read on both sides the two agree to
    0.00008 % RMS (0.05 % when the cubic multi-band read was added). Cost of the
    cubic read on that 300 px fixture, bilinear → cubic (isoster 1.7.0, medians
    of 15 alternating rounds on a shared machine): single-band 26.1 → 31.0 ms
    (1.19 times), B=2 33.6 → 39.4 ms (1.17), B=5 47.6 → 58.9 ms (1.26). The
    share grew because the rest of the fit got faster: in 1.1.1 the same
    comparison gave 5 % (B=2 115 → 121 ms). The numba cubic read of one ring
    costs 2.68 to 4.44 times the bilinear one (1.64 to 26.11 µs; sma 10 to
    120 px, 2 or 5 bands). Script `benchmarks/multiband_speed/cubic_read_cost.py`;
    record `docs/publication/reference/2026-12-05-session-b-quick-items-1-7-0.md`. Variance maps are
    still read bilinearly; masked pixels are `NaN` in the image stack since
    1.6.0, so a sample whose 2 x 2 footprint touches one is dropped, as in
    single-band; non-finite pixels are excluded exactly as under bilinear reads, and the two self-contained
    outward switch triggers (`sampling_cubic_max_relative_rms`,
    `sampling_cubic_min_snr`) remain single-band only.

15. **No `intens_err_with_geometry_<b>` yet (1.6.0).** Single-band rows carry
    `intens_err_with_geometry`, an error of the ring average that includes the
    samples' shared pixels and the response of the average to the refitted
    geometry (`docs/03-algorithm.md`, "Intensity error with the geometry
    refit"). `intens_err_<b>` keeps the photutils meaning and is too small in
    the same way as single-band `intens_err`. The reviewer reported that multi-band fits
    with correct variance maps read 0.52–0.88 of the actual scatter (no log of
    that run is archived): the joint
    geometry is better constrained than a single band's, so the missing geometry
    term is smaller, but it is still missing. The multi-band form is derived in
    the research note (`outputs/research_intens_err/note-intensity-error.md`,
    section 10) but not implemented. The ring positions, and so the
    interpolation kernel, are shared by all bands. Each band has its own
    surviving samples, weights and noise level, so the fixed-geometry part is
    the single-band one, band by band. The geometry, however, zeroes the shared
    harmonics of the stacked solve. Its linear response therefore runs through
    that solve's map from all bands' samples, with each band's radial gradient
    (`grad_harmonic_<b>`) entering the response. Unlike single-band, the
    gradient does not cancel: a band with a steep profile inherits more of the
    geometry's noise. That needs its own compiled routine per ring next to
    `numba_kernels_mb.joint_ring_iteration`. Rings whose shape is fully fixed
    and forced multi-band rows would need only the per-band fixed-geometry part.
    Recorded as future work.

    The missing term is worst for a quiet band fitted without variance maps
    next to a noisy one, because the shared geometry then follows the noisy
    band. Band g with noise 0.05 and band r with noise 2.0, 40 noise draws, one
    ring at sma 20 (1.6.0, `outputs/benchmark_prepaper_fixes/u7/item9/t04_*.log`):

    | fit | scatter of `intens_g` | median `intens_err_g` |
    |---|---|---|
    | joint, no variance maps | 1.3299e-01 | 4.0990e-03 |
    | joint, geometry fixed at the truth | 4.4959e-03 | 3.7234e-03 |
    | g alone, no variance map | 7.8513e-03 | 3.7123e-03 |
    | joint, each band's variance map | 8.0675e-03 | 4.4721e-03 |
    | g alone, its variance map | 7.8513e-03 | 4.4721e-03 |

    Without maps the joint fit makes band g 17 times noisier than a fit of g
    alone and reports an error 32 times too small. With each band's variance
    map the noisy band's weight falls with its noise, band g scatters as when
    fitted alone, and the error is too small only by the geometry term that
    single-band `intens_err` also leaves out. Give variance maps when the
    bands' noise levels differ widely.

16. **Very flat galaxies: the moment rescue (1.6.0).** Without variance maps
    the joint first ring of a very flat galaxy fails from the default start
    for the same reason as single-band (the gradient error is the scatter of
    the ring's samples, which on a trial ring much rounder than the galaxy is
    the galaxy, not noise; `docs/03-algorithm.md`, "First isophote of very
    flat galaxies"). After the retries and probes have failed, and only when
    `max_retry_first_isophote > 0`, the driver refits the joint first ring
    from the second moments of the **reference band**
    (`config.reference_band`, with its resolved mask) at `sma0` and
    `2 * sma0`. A success sets `result['first_isophote_moment_rescue']`
    and warns `FIRST_ISOPHOTE_MOMENT_RESCUE (multiband)`; attempts are logged
    in `first_isophote_retry_log` with `method="second_moments"`. On a
    two-band version of the synthetic flat suite (288 galaxies, ellipticity
    0.6–0.95, no variance maps) first-ring failures fell from 165 to 0 and good
    fits rose from 120 to 285; the 240 normal galaxies and every flat galaxy
    that already worked are identical ring for ring
    (`outputs/benchmark_prepaper_fixes/u5/suite_summary_flat_mb.log`). The
    moments come from one band; a reference band that is much shallower or
    differently shaped than the others gives a worse start, which the joint
    fit then has to correct.

17. **The higher-harmonic errors are too small on small rings.** They treat the
    samples of a ring as independent. The default `independent` mode uses the
    single-band solver, so what was measured for single-band applies (without a
    variance map, reported error 0.50 to 0.66 of the actual scatter at 5.7 to
    7.6 px, mostly 0.73 to 0.87 at 8.7 to 53 px;
    `docs/publication/reference/2026-12-26-compiled-ring-loop.md`). Multi-band
    fits were not measured separately. The values are not affected.

## What it does

`isoster.multiband.fit_image_multiband` fits elliptical isophotes
simultaneously on multiple aligned, same-pixel-grid images of the same
target (e.g. HSC g/r/i/z/y coadds). It produces a **single shared
geometry per SMA** with **per-band intensities and per-band harmonic
deviations**.

This *complements* the traditional forced-photometry workflow ("fit one
band, apply that geometry to the others") rather than replacing it,
because the two estimate different quantities. Forced photometry
measures each band through the reference band's geometry, which is what
you want when the reference geometry is the definition of the aperture.
The joint fit measures one geometry to which every band contributes,
which is what you want when the geometry itself is the target and no
single band should define it. Where the galaxy's morphology genuinely
differs between bands, neither is "unbiased" in the abstract — they
answer different questions. The demonstrated benefit of the joint fit
is *precision* at low signal-to-noise, not unbiasedness.

The joint design matrix per ellipse, B bands, N kept samples:

```
[ 1_g 0    0    sin(φ) cos(φ) sin(2φ) cos(2φ) ] [I0_g]    [intens_g]
[ 0   1_r  0    sin(φ) cos(φ) sin(2φ) cos(2φ) ] [I0_r]  = [intens_r]
[ 0   0    1_i  sin(φ) cos(φ) sin(2φ) cos(2φ) ] [I0_i]    [intens_i]
                                              [A1   ]
                                              [B1   ]
                                              [A2   ]
                                              [B2   ]
```

Free parameters: `(4 + B)` per ellipse — `B` per-band backgrounds `I0_b`
plus the four shared harmonic coefficients `A1, B1, A2, B2` drawn in the
diagram above. This matches the `(B*N, B + 4)` design-matrix shape used
below and in the solver. Solved once per iteration in
WLS or OLS mode. Per-band weights `w_b` enter the joint normal
equations as a diagonal weight matrix: each band's row block
contributes `Aᵀ W A` with `W = diag(w_b)` in OLS, or
`W = diag(w_b / variance_<b>(pixel))` in WLS.

### Per-band intercept mode

The ``IsosterConfigMB.fit_per_band_intens_jointly`` boolean controls
how each band's per-isophote intercept ``I0_b`` (reported as
``intens_<b>``) is computed. The default ``True`` is the **coupled /
joint** mode described above: ``B`` per-band intercept columns sit in
the ``(B*N, B + 4)`` joint design matrix, so the per-band intercept
and the shared harmonic deformations are co-fit. On full rings the
sin/cos columns are mathematically orthogonal to the constant column
over ``[0, 2π]``, so the joint coefficient is numerically equivalent
to the per-band inverse-variance-weighted ring mean. On partial rings
(masking, loose validity), orthogonality breaks and the joint solve
absorbs the harmonic-shape coupling between bands when reporting each
band's intercept — this is where the joint mode adds information
across bands relative to a per-band ring statistic.

**Single-band differs here (1.6.0).** Single-band now reports the
average of the clipped samples, as photutils does, and keeps the harmonic
intercept only in the debug output (decision 1). Multi-band keeps the
joint intercept as its default on purpose: there the intercept is what
the joint solve shares information through, and the decoupled ring mean
below is one switch away. Each band's ``usable_fraction_<b>`` (1.6.0)
says how much of the ring that band's number describes, so a partial ring
is visible in either mode.

Setting ``fit_per_band_intens_jointly=False`` switches to a
**decoupled / ring-mean** mode: the leading ``B`` per-band intercept
columns are dropped from the design matrix; the solve becomes a
4-column shared ``(A1, B1, A2, B2)`` system. Per-band ``intens_<b>``
is then reported as the band's ring-mean intensity (IVW under WLS,
simple mean under OLS), independent of the harmonic fit, and
``intens_err_<b>`` is the band's own SEM. Use this when you want the
per-band intercept to be a clean ring statistic decoupled from the
harmonic block — for example, when you have already done a high-
quality sky subtraction upstream. Mutually exclusive with
``harmonic_combination='ref'`` (ref-mode bypasses the joint solve).

> **Integrator scope (Stage-3, plan section 7 S1–S2):** the
> ``integrator`` config field affects ``intens_<b>`` reporting at
> converged isophotes only in the **decoupled** intercept mode.
> ``integrator='mean'`` is unconditionally legal — both intercept
> modes give a (weighted) ring mean, numerically identical on full
> rings since ``sin(nφ)``/``cos(nφ)`` are orthogonal to the constant
> column. ``integrator='median'`` requires
> ``fit_per_band_intens_jointly=False``: the matrix-mode joint LS
> solve cannot host a median (non-linear), so the validator hard-
> errors on ``integrator='median'`` ∧
> ``fit_per_band_intens_jointly=True`` with a remediation hint.
> Under ``integrator='median'`` the decoupled path replaces the
> per-band ring mean with a per-band ``np.median`` of the surviving
> ring samples (sample sigma-clipping has already been applied
> upstream by the sclip/nclip pipeline). Use this when partial-ring
> contaminants would pull a ring mean (e.g. faint companion sectors,
> diffraction spikes that the mask did not catch). The integrator
> field still also drives (a) per-band gradient computation and
> (b) the forced-photometry fallback for the central pixel.

Renamed in Section 6 cleanup from the deprecated
``fix_per_band_background_to_zero`` (with inverted polarity:
``fix_per_band_background_to_zero=True`` ↔
``fit_per_band_intens_jointly=False``). The old field name is
rejected at config construction with a clear error pointing at the
new name; FITS files written by the new code carry only the new
name. The multi-band path is pre-production so we take a clean
break with no auto-translation.

## Performance

> **Historical measurement (2026-05-03).** The asteris five-band cutouts are
> not in the repository (they are on the development machine, see Status), and
> the figures in this section were not re-measured after May 2026 nor covered by
> any committed archive; they describe the code of that date. They are retained
> because they are the only real-data B=5 timings taken, and are dated so a
> reader can weigh them accordingly.

On the asteris denoised dataset (768×768 cutouts, 74 isophotes, all five
HSC bands), the joint multi-band fit runs in **~2× single-band wall
time end-to-end** (0.49 s for B=5 vs 0.25 s for single-band on i-band,
including FITS I/O). This is well within the Stage-1 quality bar of
≤2.5× and reflects two key optimizations: (1) the
``(B·N × (B + 4))`` joint design matrix builder is numba-accelerated
with a NumPy fallback (``isoster/multiband/numba_kernels_mb.py``);
(2) the driver pre-resolves image / mask / variance arrays once per
fit and threads them through every per-iteration sampler call instead
of re-allocating per call. See decision D19 in the plan doc.

### Cost of the 1.6.0 mask and first-iteration changes

Median of five alternating runs of frozen copies on one machine
(`outputs/benchmark_prepaper_fixes/u7/timing_fix6c_fix7_summary.out`):

| set | before (ms) | masked values blanked (ms) | + first-iteration gradient (ms) |
|---|---|---|---|
| planted g + r, 57 rings, no mask, no maps | 31.7 | 31.4 | 32.2 (+1.6 %) |
| the same with variance maps | 32.3 | 32.2 | 35.6 (+10.2 %) |
| 12 SGA-2020 galaxies, g + r, masks and maps | 503.8 | 639.7 | 678.3 (+34.6 %) |

Blanking the masked pixels costs nothing without a mask; with one, most of
it is the nearest-pixel fill under the mask before the cubic prefilter (one
distance transform per fit when the bands share their invalid pixels). The
gradient on the starting ellipse replaces the first iteration's own without
variance maps and is one extra measurement per ring with them.

### Joint fit against separate single-band fits (2026-12-05, 1.7.0)

Measured with `benchmarks/multiband_harmonics/timing_joint_vs_separate.py` on
40 SGA-2020 cutouts (median side 297 px), variance maps on, default
settings, fastest of three runs per galaxy. Each version up to 1.5.2 was timed
next to its predecessor, so the separate-fit column varies by a few per cent
between those rows:

| Bands | Version | Joint fit, median | Separate single-band fits, median | Joint / separate |
|---|---|---:|---:|---:|
| g, r | 1.5.0 | 115.4 ms | 61.7 ms | 1.89 |
| g, r | 1.5.1 | 46.7 ms | 63.0 ms | 0.76 |
| g, r | 1.5.2 | 37.0 ms | 62.8 ms | 0.59 |
| g, r | 1.7.0 | 46.0 ms | 78.9 ms | 0.59 |
| g, r, z | 1.5.0 | 137.4 ms | 88.5 ms | 1.56 |
| g, r, z | 1.5.1 | 57.3 ms | 87.5 ms | 0.65 |
| g, r, z | 1.5.2 | 42.2 ms | 89.2 ms | 0.49 |
| g, r, z | 1.7.0 | 52.8 ms | 117.2 ms | 0.45 |

The 1.5.0 and 1.5.1 rows come from the first multi-band speed record
(`docs/publication/reference/2026-12-03-multiband-speed.md`), timed before
1.5.1's review-fix commits; the released 1.5.1, timed next to 1.5.2, gave
46.8 / 61.2 ms (0.78) for g, r and 57.0 / 89.4 ms (0.64) for g, r, z (part 2
record; pre-drafting review item N7). The 1.5.2 rows are from part 2. The
1.7.0 rows (2026-12-05, record
`docs/publication/reference/2026-12-05-session-b-quick-items-1-7-0.md`) time the
default joint fit, which divides each band by its noise scale; with
`band_noise_normalization=False` (the 1.6.0 path) it took 44.2 ms (0.58) for
g, r and 54.5 ms (0.45) for g, r, z. Both kinds of fit take about a quarter
longer than in 1.5.2, and that is the code, not the machine: the released 1.5.2
timed next to 1.7.0 gave 37.1 / 65.0 ms for g, r (1.7.0: 46.4 / 78.8 ms) and
44.3 / 92.7 ms for g, r, z (1.7.0: 54.9 / 114.7 ms). The ratio did not change.

From 1.5.1 to 1.7.0 a joint fit was faster than fitting its bands one after the
other. It needs fewer iterations (on 1.7.0, 17,087 for g + r against 46,903
for the two separate fits), and each one is one compiled call
(`numba_kernels_mb.joint_ring_iteration`), as in single-band since 1.4.1.
Since 1.5.2 the rings of the two gradients and the harmonics of all bands
are compiled calls as well. Since 1.8.0 the whole loop of a default ring is
one compiled call (`ring_loop_mb.joint_ring_loop`): in a rough measurement on
12 SGA-2020 galaxies a fit took 0.34 to 0.42 of the time before that change.
The timings above have not been repeated with it. Single-band fits gained more in
1.8.0 (0.24 to 0.28 of the 1.7.0 time, on other galaxies), so the joint / separate
ratio is higher in 1.8.0: roughly 0.9 (two bands) and 0.7 (three) without variance maps,
0.7 and 0.6 with them (`docs/publication/reference/2026-12-27-relative-costs-1-8-0.md`).

**When the compiled paths are used.** numba can be imported and is not
disabled with `NUMBA_DISABLE_JIT=1`. The compiled iteration needs
`harmonic_combination="joint"`, `fit_per_band_intens_jointly=True` and a
`multiband_higher_harmonics` mode other than `simultaneous_in_loop` (all
defaults); the compiled gradient rings need the mean integrator; the compiled loop
needs both, shared validity, and no regularization that acts on the ring (it hands a
few rings back to the Python loop, for example those that end with stop code 1 or 3);
the compiled harmonics need the `independent` mode. Per-band masks are as fast
as one shared mask since 1.5.2, and give the fit of the union of the masks
bit for bit (the 40 g + r fits: 4.77 s in 1.5.1, 1.67 s
in 1.5.2, the time of a shared mask). Since 1.5.3 `loose_validity=True`
has its own compiled iteration, gradient rings and harmonics (the 40 g + r
fits: 4.810 s in 1.5.2, 1.936 s in 1.5.3, against 1.630 s with the default
setting); in its other solve modes the read and each band's clipping are
compiled. Since 1.6.0 the error step of every joint mode is one compiled
call as well (`numba_kernels_mb.joint_error_covariance`; see "Error model
(1.6.0)"). Everything else, and a fit without numba, runs the separate
functions, which are the reference the compiled calls are tested against
(they gave the 1.5.0 results bit for bit; 1.6.0 changed both paths alike).

**Results.** Reads, clipping, gradient rings, per-band masks and the
loose-validity read are exact: they return what the separate code
returns, bit for bit (the loose-validity solve agrees to rounding; see
below). The compiled iteration (1.5.1) solves the same normal equations with
the sums in another order, so results agree with 1.5.0 to rounding: on 96
SGA galaxies in g, r, z no stop code or sample count changes and the
largest shift is 3.9e-4 of an error, less than what 1.5.0 itself does when
the images are changed in their 13th digit. The compiled harmonics (1.5.2)
move the stored harmonics by at most 3.4e-13 of their error on those fits.
Under loose validity (1.5.3) the read, clipping and gradient rings are
exact; the compiled solve moves no stop code or sample count on the same 96
galaxies, changes the iteration count of the one ring that 1.5.2 itself
changes when the images are perturbed, and shifts values by at most 1.71e-3
of an error (controls: 5.26e-4 to 1.90e-3). See
`docs/publication/reference/2026-12-03-multiband-speed-part-3.md`.
A fit therefore depends at that level on whether numba is installed.
Evidence: `docs/publication/reference/2026-12-03-multiband-speed.md` and
`2026-12-03-multiband-speed-part-2.md`; design:
`docs/04-architecture.md`, "Compiled multi-band iteration" and
"Compiled multi-band loop".

**`fix_pa` since 1.8.0.** As in single-band, a ring with `fix_pa=True` whose
galaxy is elongated at right angles to the fixed PA, or is nearly round, now
reports `eps = 0` at the fixed PA. Up to 1.7.0 its PA was turned by 90°.

## Public API

```python
from isoster.multiband import fit_image_multiband, IsosterConfigMB

config = IsosterConfigMB(
    bands=["g", "r", "i", "z", "y"],
    reference_band="i",
    band_weights={"g": 1.0, "r": 1.0, "i": 1.0, "z": 1.0, "y": 1.0},
    harmonic_combination="joint",  # or "ref" for reference-band fallback
    sma0=10.0, maxsma=384.0, astep=0.1,
    debug=True, compute_deviations=True,
)
result = fit_image_multiband(
    images=[g_image, r_image, i_image, z_image, y_image],
    masks=object_mask,                    # single ndarray broadcast or list per band
    variance_maps=[g_var, r_var, i_var, z_var, y_var],  # all or none
    config=config,
)
```

`IsosterConfigMB` takes the options of the single-band fit (see the
[configuration reference](02-configuration-reference.md)), except
`simultaneous_harmonics`, `isofit_mode`, `lsb_sma_threshold`,
`sampling_cubic_min_snr` and `sampling_cubic_max_relative_rms`, and has these
of its own:

| Option | Default | Meaning |
|---|---|---|
| `bands` | required | Band names, in the order of the images. |
| `reference_band` | required | The band used for the starting intensity and other single-number decisions. |
| `band_weights` | `None` (all 1) | Weight of each band in the joint fit. |
| `harmonic_combination` | `'joint'` | `'joint'` fits the geometry to all bands; `'ref'` to the reference band only. |
| `geometry_parameterized_solve` | `True` | The bands share the geometry step, not the harmonic amplitude. |
| `band_noise_normalization` | `True` | Divide each band by its own noise before the joint fit (1.7.0). |
| `fit_per_band_intens_jointly` | `True` | Fit each band's intensity together with the shared harmonics. |
| `multiband_higher_harmonics` | `'independent'` | How orders 3 and up are fitted: `'independent'`, `'shared'`, or the experimental `'simultaneous_in_loop'` and `'simultaneous_original'`. |
| `loose_validity` | `False` | Let each band keep its own valid samples. |
| `loose_validity_min_per_band_count` | `6` | Fewest samples a band needs on a ring (loose validity). |
| `loose_validity_min_per_band_frac` | `0.2` | Smallest fraction of samples a band needs on a ring (loose validity). |
| `loose_validity_band_normalization` | `'none'` | `'per_band_count'` gives each band its weight whatever its number of samples. |

`variance_mode` is set by the fit (`'wls'` with variance maps, `'ols'` without); do not set it.

### Command-line interface (Stage-J, ``isoster-mb``)

The multi-band path ships a **separate** console script ``isoster-mb``
(entry point ``isoster.multiband.cli_mb:main``). This is intentionally a
parallel CLI to the single-band ``isoster`` script: while the multi-band
CLI arguments and Schema-1 layout are still unstable the two CLIs do
**not** share implementation, so multi-band-specific fixes cannot regress
the single-band entry point. Argument layout mirrors single-band for user
familiarity (``--config``, ``--output``, ``--x0``, ``--y0``, ``--sma0``,
``--fix-center``, ``--fix-eps``, ``--fix-pa``, ``--template``) but
takes one positional FITS path per band plus a ``--bands`` flag.

The CLI prints an ``UNSTABLE INTERFACE`` banner per invocation. The banner
states that the default configuration *is* supported and that what may still
change is the argument layout and the Schema-1 output; it also names the
``simultaneous_*`` harmonics as the experimental part. Suppress with
``--quiet``.

```bash
# Joint multi-band fit (FITS output uses Schema-1 multi-HDU writer).
isoster-mb image_g.fits image_r.fits image_i.fits \
    --bands g r i --reference-band i \
    --config config.yaml \
    --output isophotes_mb.fits

# Forced-photometry workflow: fit a deep band first, reuse its geometry
# across every band in one call (more efficient than running single-band
# B times — see Stage-H above).
isoster image_i.fits --output template_i.fits --config single_band.yaml
isoster-mb image_g.fits image_r.fits image_i.fits image_z.fits image_y.fits \
    --bands g r i z y --reference-band i \
    --template template_i.fits \
    --output isophotes_mb_forced.fits

# Per-band masks / variance maps + WLS:
isoster-mb image_g.fits image_r.fits \
    --bands g r --reference-band g \
    --masks mask_g.fits mask_r.fits \
    --variance-maps var_g.fits var_r.fits \
    --output isophotes_mb.fits
```

The ``--config`` YAML accepts any field of
:class:`isoster.multiband.IsosterConfigMB`; CLI flags layer on top.
``bands`` and ``reference_band`` may be set in YAML in lieu of
``--bands`` / ``--reference-band``. Output extension drives the writer:
``.fits`` (Schema-1 multi-HDU), ``.asdf`` (Stage-I native tree), or
anything else (astropy ``Table.write`` of the per-isophote table).

## Input contract

- `images`: `list[ndarray]` of length B, all of shape `(H, W)`.
- `masks`: `None`, single `(H, W)` boolean ndarray (broadcast to all
  bands), or `list[ndarray | None]` of length B. `None` per band means
  "no bad pixels in that band."
- `variance_maps`: all-or-nothing. Either `None` (full OLS), a single
  `(H, W)` ndarray (broadcast), or a `list[ndarray]` of length B.
  Entries that are non-finite (NaN or infinite) or non-positive (zero or
  negative) carry no usable information about the noise, so they are
  marked `NaN` with a `RuntimeWarning` and the affected samples are
  dropped during sampling — the same policy single-band `fit_image`
  applies (see `docs/04-architecture.md`, section "Invalid-variance
  policy"). Under the default shared validity a dropped sample is
  dropped from every band, exactly as a masked pixel already is; set
  `loose_validity=True` for per-band treatment.

    This retires the earlier sentinel scheme, in which non-finite entries
    became `1e30` and non-positive entries were clamped to `1e-30`.
    Neither did what its comment claimed: `1e30` is finite and strictly
    positive, so the sampler's validity rule *kept* it, and `1e-30` gave
    one pixel near-infinite weight, collapsing every
    inverse-variance-weighted error by fourteen orders of magnitude.
- `bands`: list of strings, regex `^[A-Za-z][A-Za-z0-9_]*$`, no
  duplicates. Strings appear verbatim as column suffixes (`intens_g`,
  `intens_r`, ...).
- `reference_band`: string in `bands`. Under the default
  `harmonic_combination='joint'` it does not affect the joint geometry or
  the per-band intensities; it supplies the `sma0` fallback, the
  intensity the first-isophote retries interpret, the image and mask of
  the first-isophote moment rescue (1.6.0), and the band drawn in the QA
  figure. Under `harmonic_combination='ref'` it drives the geometry: the
  geometry is fitted from that band alone, and the gradient, its error
  and the `maxgerr` test are that band's.
- `x0`, `y0` (config): the starting centre. `None` means the middle of
  the pixel grid, `((W - 1) / 2, (H - 1) / 2)` (1.6.0; `(W / 2, H / 2)`
  before, half a pixel off), as in single-band. The `sma = 0` row reads
  each band's pixel nearest the centre of the innermost accepted ring
  (stop code 0, 1 or 2; any ring under `permissive_geometry`; with
  `fix_center=True`, or without a usable ring, the starting centre), as
  single-band does since 1.6.0.
- `band_weights`: dict (every band as key) or list (length B) of
  positive finite floats. Default uniform 1.0. A relative preference:
  under `band_noise_normalization` (1.7.0) the effective weight in raw
  units is `w_b / s_b²`, so weights of `1/σ_b²` set by hand would count
  the noise twice.
- `band_noise_normalization` (default `True`, 1.7.0) and `band_noise`
  (optional, same forms as `band_weights`, each value in its band's flux
  units): see "Fits independent of each band's flux units" above.
- `sigma_bg`: `None`, one positive number (the same raw value in every
  band, as in 1.6.0) or, since 1.7.0, one value per band in the forms of
  `band_weights`, each in its band's units.

## Output schema (Schema 1)

`fit_image_multiband` returns a dict with `'isophotes'` (list of dicts,
one per SMA) and the multi-band-specific top-level keys:

```
result['bands']                       : list[str]
result['multiband']                   : True
result['harmonic_combination']        : 'joint' | 'ref'
result['reference_band']              : str
result['band_weights']                : dict[str, float]
result['variance_mode']               : 'wls' | 'ols'
result['fit_per_band_intens_jointly'] : bool
result['loose_validity']              : bool
result['multiband_higher_harmonics']  : 'independent' | 'shared' |
                                        'simultaneous_in_loop' |
                                        'simultaneous_original'
result['harmonic_orders']             : list[int]    # default [3, 4]
result['harmonics_shared']            : bool          # True iff non-'independent'; always False in forced mode.
                                                      # Saved with the result (FITS META, ASDF) since 1.6.0 and
                                                      # read back in preference to the config.
result['band_noise_scales']           : dict[str, float]  # 1.7.0, with band_noise_normalization: each band's
                                                          # noise scale s_b in its flux units
result['band_noise_sources']          : dict[str, str]    # 'given' | 'variance_map' | 'image' | 'fallback'
```

The two `band_noise_*` keys are written to the FITS META HDU and to ASDF and read back
(free and forced fits alike); a fit with `band_noise_normalization=False` has neither.

Optional, present only when the caller post-processed with
``subtract_outermost_sky_offset``:

```
result['sky_offsets']  : dict[str, float]   # per-band offset that was subtracted
```

Each isophote row carries shared columns and per-band-suffixed columns:

- Shared: `sma, x0, y0, eps, pa, x0_err, y0_err, eps_err, pa_err,
  stop_code, niter, rms, valid, use_eccentric_anomaly, ndata, nflag,
  tflux_e, tflux_c, npix_e, npix_c, minor_axis_below_one_pixel`
  (`rms`, and the debug `grad` and `grad_error`, pool the bands; under
  `band_noise_normalization`, 1.7.0, they are in units of each band's
  noise, dimensionless; with the switch off, in mixed raw units)
  (the last, 1.6.0: `sma * (1 - eps) < 1` px, a ring too thin to resolve
  the light across its minor axis, whose eps is biased low; one column,
  since the geometry is shared; on every row, forced photometry and the
  central pixel included). Under shared validity `ndata` is
  the per-ring kept-sample count and `nflag` the sigma-clipped count.
  Under loose validity the per-band kept sets differ, so both are sums
  over bands: `ndata` is the total kept samples used by the joint solve
  and `nflag` the total sigma-clipped samples (never negative). The
  shared `tflux_e, tflux_c, npix_e, npix_c` are placeholders (NaN / 0):
  with `full_photometry=True` the aperture sums are written per band as
  `tflux_e_<b>, tflux_c_<b>, npix_e_<b>, npix_c_<b>`.
- Per band `<b>`: `intens_<b>, intens_err_<b>, rms_<b>,
  n_valid_<b>, usable_fraction_<b>` (`n_valid_<b>` is the per-band
  surviving-sample count after sigma clipping; under shared validity it
  equals the shared `ndata`. `usable_fraction_<b>`, 1.6.0, is
  `n_valid_<b>` over the `max(64, int(2π·sma))` sample positions of the
  full ring, single-band's `usable_fraction` per band: clipped samples
  count as unusable; 1.0 or 0.0 for the central pixel).
  Since 1.5.0 it is the count of the best iteration, like every other
  number on the row; up to 1.4.1 it was the count of the last iteration,
  which differed from `ndata` on 17 % of the rings of 96 SGA-2020 galaxies.
- Per band per order `<n>`: `a<n>_<b>, b<n>_<b>, a<n>_err_<b>,
  b<n>_err_<b>` for each `n` in ``harmonic_orders`` (default `[3, 4]`,
  extensible to `[3, 4, 5, 6]` etc.). **The stored units differ by
  mode**, and ``result['harmonics_shared']`` is the flag that says
  which convention applies:
  - ``'independent'`` (``harmonics_shared=False``): per-band fits,
    stored **already Bender-normalised** (the single-band
    ``compute_deviations`` solver normalises at fit time). Do **not**
    normalise these a second time.
  - ``'shared'`` (``harmonics_shared=True``): stored **raw**, and
    **band-distinct** — one shared dimensionless shape reconstructed
    into each band's own raw units via ``-sma·grad_b``. The invariant
    to check is that they all *normalise* to one value (exactly so only
    with ``debug=True``, which stores ``grad_harmonic_<b>``). See "Shared
    higher harmonics mean a shared *shape*" above.
  - ``'simultaneous_in_loop'`` / ``'simultaneous_original'``
    (``harmonics_shared=True``): stored **raw**. One amplitude is fitted
    for every band in the units the solve reads: each band's noise units
    under ``band_noise_normalization`` (1.7.0), so band ``b`` stores it
    times its noise scale ``s_b`` and the columns differ between bands;
    raw flux units with the switch off, where every band stores the
    identical number (1.6.0). Either way they represent a shared
    intensity residual rather than a shared shape. This is why they do
    not agree with ``'shared'`` column-by-column, and one more reason
    they keep their experimental warning.

  Per-band Bender normalisation at plotting time scales the raw value
  by ``-1/(sma·grad_b)`` — the **signed** per-band gradient, per
  ``_normalize_harmonic_for_plot`` in ``isoster/_shared.py`` — and is
  applied only when ``harmonics_shared`` is true. Note this differs from
  the single-band storage convention, which divides by the *absolute*
  gradient; the two agree wherever the gradient is negative.

  **Which rings carry harmonics (1.5.0).** As in single-band, harmonics are
  stored only on rings that stopped with code 0 or 2 and whose pooled
  gradient passes the fit's own test (relative error defined and at most
  `maxgerr`). Inward rings, the one tolerated exceedance and
  `permissive_geometry` let a ring converge without passing it; such a ring,
  and any ring with another stop code, stores 0.0 with zero errors. In
  `independent` mode each band is divided by its own gradient, so the
  band's own one-sided gradient must pass the same test, and a band that
  fails it stores zeros while the other bands keep their values. A band
  whose centred gradient is not a finite negative number stores zeros in
  every mode. NaN keeps its meaning: the band was dropped at that ring
  (in the best iteration; up to 1.4.1 a band dropped in the best iteration
  but present in the last one stored harmonics next to a NaN intensity, and
  forced photometry under loose validity stored zeros for an empty band).
  The harmonics are measured on the samples of the best iteration, the one
  whose geometry and intensities the ring reports. Up to 1.4.1 there was no
  such rule and the samples were those of the last iteration.
- Debug-only per band in a free fit: `grad_<b>, grad_error_<b>, grad_r_error_<b>`
  (the fit's one-sided gradient) and `grad_harmonic_<b>` (the centred
  gradient that normalizes the harmonics; NaN where they are not measured)
  when `debug=True`, plus the shared joint-gradient columns `grad` and
  `grad_error`. Forced rows always carry `grad_<b>`, and there it is the
  centred gradient that normalizes the harmonics, not a one-sided one (see
  "Forced-photometry mode" below); with `debug=True` `grad_harmonic_<b>` repeats
  it.

The FITS writer (`isophote_results_mb_to_fits`) uses a 4-HDU layout
(`PrimaryHDU`, `ISOPHOTES`, `CONFIG`, `META`). The primary header
carries the multi-band identifiers (`MULTIBND`, `BANDS`, `REFBAND`,
`HARMCMB`, `VARMODE`). The CONFIG HDU mirrors the single-band layout:
the full `IsosterConfigMB` dump as JSON PARAM/VALUE rows keyed by
pydantic field name. The META HDU stores the remaining top-level
result keys (`forced_photometry_mode`, `template_n_isophotes`,
`sky_offsets`, `lsb_auto_lock*`, `first_isophote_*`) as JSON
PARAM/VALUE rows so they survive the round trip;
`isophote_results_mb_from_fits` merges them back into the result dict.

**Table in memory:** `isophote_results_mb_to_astropy_table(result)` returns the per-isophote
columns as an astropy `Table`, one row per ring. It holds neither the configuration nor the
other top-level keys; use the FITS or ASDF files to keep those.

**ASDF I/O symmetry:** `isophote_results_mb_to_asdf(result, filename)` and
`isophote_results_mb_from_asdf(filename)` mirror the single-band ASDF
helpers and are the recommended interchange format for downstream
Python pipelines that already consume ASDF. The on-disk tree stores the
full result dict natively (no JSON workaround), preserving per-band
suffix columns (`intens_<b>`, `a3_<b>`, `cog_<b>`, …), the
`IsosterConfigMB` model dump, multi-band top-level keys, and optional
`lsb_auto_lock` / `lsb_locked` lock-state metadata. The reader
reconstructs an `IsosterConfigMB` (or returns `None` if the schema has
moved on, mirroring the FITS forward-compatibility contract). The
`asdf` package is an optional dependency; both helpers raise an
`ImportError` with install hint if it is unavailable.

**B=1 fallback:** when `len(bands) == 1`, `fit_image_multiband`
delegates to `fit_image` and returns the legacy single-band schema
unmodified, with an informational warning.

## Worked example

See `examples/example_asteris_denoised/run_isoster_multiband.py` for the
end-to-end Stage-1 demo: joint multi-band fit on the asteris denoised
HSC coadds of object 37484563299062823. The script loads all five HSC
bands of denoised cutouts, the existing object mask (built by
`build_object_mask.py` on the noisy cutout), and per-band uniform-
variance maps from the sigma-clipped sky RMS. It runs the joint
multi-band fit, writes a Schema-1 FITS result and the composite QA
PNG to `outputs/example_asteris_denoised/<id>/`, and prints a geometry
sanity check against the existing i-band single-band reference fit
(loaded from the same outputs directory).

Typical sanity-check output on object 37484563299062823:

```
geometry sanity vs i-band reference (median over valid rings):
  eps:  multi-band=0.123   i-band=0.118
  pa:   multi-band=139.65 deg   i-band=144.96 deg
```

The small offset between multi-band and i-band-only geometries is
expected: the joint fit pools harmonic-coefficient information across
all five bands, so the recovered `pa` is a band-weighted compromise
rather than the i-band-specific solution. The two are in family — a
real bias would manifest as a shift of several degrees or a larger
ellipticity discrepancy.

## Algorithm notes

### Joint design matrix (decision D2)

For one isophote with B bands and N kept samples, the joint solver
fits a single ``(B + 4)``-parameter least-squares system per iteration:

```
[ 1_g 0   0   sin(φ) cos(φ) sin(2φ) cos(2φ) ] [I0_g]    [intens_g]
[ 0   1_r 0   sin(φ) cos(φ) sin(2φ) cos(2φ) ] [I0_r]  = [intens_r]
[ 0   0   1_i sin(φ) cos(φ) sin(2φ) cos(2φ) ] [I0_i]    [intens_i]
                                            [A1   ]
                                            [B1   ]
                                            [A2   ]
                                            [B2   ]
```

Per-band weights `w_b` enter the joint normal equations as a diagonal
weight matrix `W` (each band's row block contributes `Aᵀ W A` with
`W = diag(w_b)` in OLS, or `W = diag(w_b / variance_<b>(pixel))` in
WLS). With B=1 and `w_b = 1` the joint solver reduces to the existing
single-band 5-parameter system: the coefficients agree to rounding
(`test_joint_solver_b1_matches_single_band_solver` checks them to an absolute
1e-12; bit-for-bit identity is not tested).

### Geometry-parameterised solve (default since 2026-08-15)

The system above shares a harmonic **amplitude** across bands, and an
amplitude is not a geometric quantity. A common geometry step `delta` —
the same ellipse misplaced the same way in every band — produces a ring
harmonic of amplitude `delta * grad_b` in band `b`, proportional to *that
band's* radial gradient. Forcing one amplitude on bands with different
gradients is therefore a misspecified model: what it fits is `delta` times
a weight-averaged gradient, which then has to be divided back out by a
separately pooled gradient.

With `geometry_parameterized_solve=True` (the default) each band's four
**shared** columns are scaled by that band's gradient, so the shared free
parameters are the geometry steps themselves:

```
intens_b(φ) = I0_b + grad_b · (D1·sin φ + E1·cos φ + D2·sin 2φ + E2·cos 2φ)
```

The per-band intercept columns are never scaled — `I0_b` stays an
intensity. Consequences:

- The effective per-band weight becomes `w_b · grad_b² / var_b`
  (minimum-variance) instead of `w_b / var_b`. On HSC g/r/i the amplitude
  weighting was measured close to *inverted* against the bands'
  information content (band g: 65 % of the weight, 10 % of the
  information). Against synthetic common-geometry truth the geometry form
  leaves the bias unchanged and cuts the geometry scatter by ~25–30 %
  wherever the two weightings disagree.
- The shared coefficients and the residual scatter end up in the same
  units, so the convergence comparison stops depending on a band's flux
  units.
- A band whose gradient is zero or non-finite contributes zero columns and
  therefore no geometry information — correct, not a special case.

The scaling uses the **previous iteration's** per-band gradients (slowly
varying nuisance scale factors). Since 1.6.0 the first iteration of each
isophote uses gradients measured on its own starting ellipse before the
iteration loop starts, so every iteration of a ring solves for geometry
steps and the best iteration is chosen among estimates of the same kind.
Until then the first iteration fell back to the amplitude form, with the
consequence described in the next paragraph whenever it was the reported
one: with bands at flux 10⁻³, 1 and 10³ (one Sersic galaxy, the same S/N
in each band), 16 of the rings of 50 fits (five flux ratios, ten noise
draws) were reported from such an iteration, and the faintest band's
intensity reached 394 times the truth at sma 74; since, no ring is, and
that band reads 0.931 of the truth there
(`outputs/benchmark_prepaper_fixes/u7/fix7_*.log`). Without a variance map
and with every band in the solve, this first gradient is bit for bit the one
the first iteration measured after its solve, and replaces it; with
variance maps or loose validity it is one extra gradient measurement per
ring (the cost is in "Performance"). The parameterisation is threaded into
every solve path — shared and loose validity, joint and decoupled intercepts, plain and simultaneous higher
harmonics — so it does not depend on which other options are set. Set
`False` to reproduce pre-2026-08-15 results or to compare the two forms.

**Bands of very different flux (1.6.0).** In the amplitude form the
shared amplitude is in raw flux units, set by the brightest band. On a
complete ring the sin/cos columns are orthogonal to the intercepts and no
harm follows; on a partial ring (masked or clipped samples) they are not,
and a faint band's intercept absorbs the bright band's harmonics. On a
two-band Sersic mock with a quarter of the image masked, the faint band's
median intensity error is +7 % over the default solve's at a flux ratio of
30, +21 % at 100, ×2.3 at 10³ and ×19 at 10⁴
(`outputs/benchmark_prepaper_fixes/u3/d_flux_ratio.py`). The fit warns
(`UserWarning`) when `geometry_parameterized_solve=False` meets bands whose
intensities at the first accepted ring differ by more than 30
(`driver_mb.AMPLITUDE_SOLVE_FLUX_RATIO_WARNING`). Since 1.7.0, under
`band_noise_normalization`, the solve reads every band in its noise units, so
the shared amplitude is set by the band with the highest signal-to-noise and
the warning compares the intensities in noise units, a ratio of
signal-to-noise: bands that differ only in their flux units neither warn nor
leak. With the switch off it compares raw intensities, as in 1.6.0.

### Rings whose shape is fully fixed (1.6.0, decision 4)

With `fix_center`, `fix_eps` and `fix_pa` all set — by the user, or by the
LSB auto-lock on the rings it freezes — the bands share nothing but the
ellipse, so each band reports what a single-band fit of that band reports
on it (`fitting_mb._fixed_shape_band_averages`): its own sigma clipping
(no AND across bands), the average of its clipped samples (the
single-band `_ring_average`: weighted mean with a variance map, median
under the median integrator), its scatter about its own five-term fit,
and `n_valid_<b>` / `usable_fraction_<b>` from its own clipping. The
samples are those the ring read for the band: under shared validity a
sample masked in any band is missing from every band, as in the joint
fit. Until 1.6.0 these rings reported the joint intercept of the first
iteration, which every fixed-shape ring keeps as its best and which is
solved in the amplitude form: with flux scales 10⁻³ / 1 / 10³ the faint
band read 599.57 (in units of its scale) where a single-band fit reads
1.6545 at sma 55.60 (`u3/d_probe_mb_fixall.log`; the pre-drafting review
had 1671 against 3.71 at sma 45.95 on 1.5.3). The equality is tested in
`tests/multiband/test_fixed_shape_mb.py`, also for LSB-locked rings.

**The `band_scale` invariant.** After the solve, the shared block is
multiplied by the pooled gradient `grad_joint` so that every downstream
consumer (`max_amp`, the convergence test, the covariance-based geometry
errors, the harmonic attachers) keeps working in the units it already
expected; the geometry update divides by the same `grad_joint`, so the
round trip is exact. But band `b`'s *fitted* amplitude is `delta·grad_b`,
not `delta·grad_joint`. Anything that **reconstructs the model** for band
`b` must therefore apply `band_scale[b] = grad_b / grad_joint`: the
per-band residuals, the convergence RMS built from them, the OLS error
rescaling, and the harmonic subtraction in the shared / simultaneous
modes. Omitting the factor leaves the geometry step itself exact while
making every residual-derived quantity wrong — a failure mode that
survives tests aimed only at the fitted parameters.

### Combined gradient (decision D10, reweighted 2026-08-15)

The geometry-update math (Jedrzejewski 1987) requires a single radial
gradient. The driver computes per-band gradients separately and pools
them:

```
gradient_joint = Σ_b W_b · grad_b / Σ_b W_b
σ²_joint       = Σ_b W_b² · σ_b² / (Σ_b W_b)²    (independent measurements)
```

`W_b` is the weight the band actually carried **in the harmonic solve**,
not the bare `band_weights` value:

```
W_b = w_b · Σ_i (1 / var_{b,i})     (WLS)
W_b = w_b                            (OLS — no variance map)
```

`gradient_joint` is plugged into the standard geometry-update formulas;
the gradient-error gate (`maxgerr`) reads `σ_joint / |gradient_joint|`.
Bands whose gradient is non-finite are skipped rather than allowed to
poison the sum, and so is a band that loose validity dropped from the solve
at this ring (`W_b = 0`, since 1.6.0). When no band is left the ring is
treated like an empty one.

As in photutils, each band's gradient is a one-sided (outward) difference
between `sma` and the next radius step. It drives the geometry steps, the
`maxgerr` test, the geometry errors and the LSB lock. It does not normalize
the harmonics (next section).

### Gradient of the harmonic normalization (1.5.0)

On a profile that flattens outward the one-sided difference underestimates
`|dI/da|`, so harmonics divided by it are too large. Since 1.5.0 each band's
harmonics are divided by a gradient measured for that purpose,
`compute_harmonic_gradient_mb`: a centred difference between the rings at
`sma / (1 + r)` and `sma * (1 + r)` on the reported ellipse (`r = astep`, or
`astep / sma` for linear steps), read for all bands at once in the validity
mode of the fit, clipped like the fitted ring and reduced with a plain mean
or median. It is the single-band definition
(`docs/03-algorithm.md`, "Gradient of the harmonic normalization") applied
per band, and it is stored as `grad_harmonic_<b>` with `debug=True`.

Measured with `benchmarks/multiband_harmonics/` (record:
`docs/publication/reference/2026-12-03-multiband-harmonics.md`):

- Two-band Sersic mocks with a planted harmonic, noiseless: with the
  one-sided gradient the stored value was 4 to 19 % too large where the
  logarithmic slope is below 3 and 17 to 29 % for slopes 3 to 5. With the
  centred gradient it is within 0.9 % below slope 3 and within 2.4 % for
  slopes 3 to 5, in `independent` and `shared` mode, also when the two bands
  have different effective radii. These are the single-band numbers. Re-run on
  1.7.0 every case gives the same numbers except `shared` mode with two
  effective radii: within 1.0 % below slope 3 and 3.1 % for slopes 3 to 5,
  because the noise normalization reweights the bands in the shared shape (a
  noise-free mock's noise scale is read from its profile's curvature); with
  `band_noise_normalization=False` it gives the 1.5.0 numbers exactly (record
  `docs/publication/reference/2026-12-05-session-b-quick-items-1-7-0.md`).
- 96 SGA-2020 galaxies fitted jointly in g, r, z: the amplitude `|(a4, b4)|`
  of rings that keep their harmonics is unchanged inside 0.1 reference radii
  (median ratio 1.00 to 1.01) and smaller by a median factor 0.89 to 0.90
  between 0.1 and 0.5, and 0.83 to 0.84 between 0.5 and 1 reference radii.
- Geometry, intensities, errors, stop codes, iteration counts and
  gradients are identical to 1.4.1 on all 5,875 rings. One column besides
  the harmonics changed with the review fixes of 1.5.0: `n_valid_<b>` now
  counts the reported (best) iteration, as the rest of the row does, not
  the last one; it had differed from `ndata` on 988 of 5,779 rings under
  shared validity.
- Cost: two extra ring reads on each ring that keeps harmonics; a joint
  g + r fit goes from 103.9 to 113.5 ms at the median (9 %).

`shared` scales its columns with the same gradient, and the plot-time
normalization of `shared` and `simultaneous_*` reads `grad_harmonic_<b>`,
so the invariant "all bands normalize to one value" is unchanged. That column is
stored only with `debug=True`; without it the plot falls back to a finite difference
of `intens_<b>`, and a planted 0.02 then plots as 0.0172 and 0.0162 in the two bands
on the last ring, against 0.0200 to 0.0201 with it (isoster 1.6.0,
`outputs/benchmark_prepaper_fixes/u6/shared_plot_norm.log`).

See "Joint gradient weighting" below for why the bare `w_b` is wrong and
where `W_b` is itself an approximation.

### Joint gradient weighting

Under the amplitude parameterisation the shared fitted amplitude is
`delta · Σ W_b grad_b / Σ W_b`. Dividing that by a gradient pooled with
the **same** `W_b` returns `delta` exactly; pooling with the bare `w_b`
does not, and the error is not even one-signed — against a planted truth
of 0.100, two band configurations recovered **0.180** and **0.045**.

Two implementation requirements follow:

- The variances fed to `joint_gradient_pooling_weights` must be the
  **post-clipping** arrays handed to the solve. Taking them from the
  sampler's unfiltered ring would put the pooled gradient and the fitted
  amplitude back on different sample sets.
- The per-band ring means of the gradient are measured on clipped rings
  (1.6.0): the fitted ring and the ring one step out are both sigma-clipped
  by the rule of the solve (per band and kept only if every band keeps a
  sample under shared validity; each band on its own under loose validity).
  Until 1.6.0 neither was clipped, while single-band clipped only the fitted
  ring; the two paths now agree (B = 1 joint gradient equals single-band to
  rounding, `tests/unit/test_two_ring_clipping.py`).
- Under loose validity with dropped bands, `band_indices` maps jagged
  entries back to their position in the full band list, and a band that is
  not in it gets `W_b = 0`: it enters neither the pooled gradient nor its
  error. Until 1.6.0 such a band kept its bare weight and still entered the
  pooled gradient (review C12), and through it the geometry step, `maxgerr`
  and the LSB lock. Three bands, the third ten times steeper and masked except
  a 30-degree wedge: at sma 32.15 the pooled gradient was -7160.51 with the
  wedge and -5373.27 with that band fully masked; it is now -5373.28 against
  -5373.27 (`outputs/benchmark_prepaper_fixes/u2/after/t07_dropped_band_in_gradient.log`).

Under `harmonic_combination='ref'` the geometry is driven by one band, so
the pooling collapses to a one-hot weight on the reference band and
`gradient_joint` is that band's own gradient.

**Exactness.** The exactly correct weight is
`Σ_i w_b · sin²(φ_i) / var_{b,i}`, which differs per harmonic once the
variance varies *azimuthally within* a band — no single scalar can then be
right for `A1, B1, A2, B2` at once. `W_b` as defined above is exact for
shared angular coverage with azimuthally uniform variance inside each band
(the common case: bands differ in sky level, each band's own ring is
uniform) and an approximation otherwise.

### Sample-validity rule (decision D9)

Under the default shared validity, a sample on the ellipse is dropped from
the joint solve if **any** band's mask flags it, **any** band has NaN at
that location, or **any** band's variance is invalid after sanitization.
This guarantees that every band's row block in the joint design matrix has
the same `N` samples, which the rectangular joint solve requires. The cost
is real: on the HSC demo the AND routinely discards 18–27 % of otherwise
usable samples, and 100 % at one radius. Set `loose_validity=True` (next
section but one) to keep each band's own surviving samples instead.

### Sigma clipping (decision D9)

Each band is clipped independently against its own intensity
statistics; the surviving sample masks are AND-ed across bands and
applied uniformly. Reduces to single-band exactly when B=1.

### Loose validity (D9 backport)

When ``IsosterConfigMB.loose_validity=True`` (default ``False``), the
shared-validity AND is relaxed: each band keeps its own surviving
samples and the joint design matrix becomes block-diagonal in the
per-band intercept columns. The shared geometric coefficients
``(A1, B1, A2, B2)`` are still constrained jointly. A band that falls
below ``loose_validity_min_per_band_count`` (absolute count, default 6)
or ``loose_validity_min_per_band_frac`` (fraction of attempted samples,
default 0.2) at a given isophote is dropped from the joint solve at
that isophote — its ``intens_<b>``, ``intens_err_<b>``, and harmonic
columns are set to NaN, and the surviving bands still constrain the
shared geometry. The whole isophote is marked ``stop_code=3`` only
when fewer than 2 bands survive.

A new per-isophote column ``n_valid_<b>`` reports each band's actual
surviving-sample count (after the per-band sigma clip). The QA figure
auto-adds a small panel showing ``n_valid_<b> / n_attempted`` per band
when ``loose_validity=True``.

The optional knob ``loose_validity_band_normalization`` controls how
per-band sample counts feed the joint solve and the combined gradient:

- ``"none"`` (default): each band's row block contributes
  proportionally to its own ``N_b``; ``w_b`` multiplies every row.
  Bands with more kept samples dominate.
- ``"per_band_count"``: each band's row block is renormalized by
  ``√(1/N_b)`` so its total contribution equals ``w_b`` regardless of
  ``N_b``. Restores
  the user's "this band matters this much" mental model when
  per-band masks differ. Requires ``loose_validity=True``.

The knob acts on the solve only. The combined gradient is pooled with the
same ``W_b`` in both settings (``w_b`` without variance maps,
``w_b · Σ 1/var`` over the band's kept samples with them; see "Combined
gradient" above); it does not use ``N_b`` or the normalization setting.
It does not set the error bars either: since 1.6.0 they come from each
band's own noise (see "Error model" below), so on rings where every band
keeps the same number of samples ``per_band_count`` gives the same fit and
the same errors as ``none``. Before 1.6.0 the factor ``1/N_b`` went straight
into the reported errors and inflated them by about ``√N_b``.

Loose validity composes cleanly with both ``harmonic_combination='ref'``
and ``fit_per_band_intens_jointly=False``.

With numba, the read and each band's clipping run in one compiled call in
every loose-validity setting, and so do the ring means of both gradients;
these return the samples and means of the separate code bit for bit. For the
default solve (joint, co-fitted intercepts, not ``simultaneous_in_loop``) the
band-drop test, the joint solve and the two scatters join them
(``numba_kernels_mb.joint_ring_iteration_loose``, 1.5.3). That solve takes its
sums in another order than the separate function, so results agree with it to
rounding, as the shared-validity fit has since 1.5.1. The harmonics of each
band are fitted by the compiled call as well, one band at a time.

### Higher-order harmonics modes (Section 6, locked 2026-05-02)

The ``IsosterConfigMB.multiband_higher_harmonics`` enum controls how
higher-order (n ≥ 3) harmonic deviations ``(A_n, B_n)`` are fit. The
default ``'independent'`` fits each band's higher orders on its own after
the geometry has converged, as Stage 1 did (its normalization changed in
1.5.0, see "Gradient of the harmonic normalization (1.5.0)"); the other three values share higher-order coefficients across bands in
different ways. ``IsosterConfigMB.harmonic_orders`` (default ``[3, 4]``,
extensible to ``[3, 4, 5, 6]`` etc.) selects which orders are included
in any of the three non-``'independent'`` modes.

| Value | Where higher orders are solved | Cross-band coupling | Refits |
|-------|-------------------------------|---------------------|--------|
| ``independent`` (default) | Post-hoc, per band, per order via the single-band ``compute_deviations`` solver | None — each band independent | a3_b, b3_b, a4_b, b4_b ... |
| ``shared`` | Post-hoc joint solve over residuals | Shared dimensionless *shape* for n ≥ 3; raw per-band columns differ | (A_n, B_n) for n ≥ 3 only |
| ``simultaneous_in_loop`` | In every iteration's joint solve | Shared *raw* amplitude for ALL n (identical columns) | (A1, B1, A2, B2, A_n, B_n) every iteration |
| ``simultaneous_original`` | 5-param in loop; one wider post-hoc joint solve over all orders | Shared *raw* amplitude for ALL n (identical columns) | One post-hoc solve refits all orders |

#### `independent` (default)

Stage-1 behavior: at convergence, the fitter calls
``_attach_per_band_harmonics`` which runs an independent
``compute_deviations`` per band per order, once, after the loop. Each
band's a_n / b_n reflects its own ring's intensity, centred gradient, and noise. Per-band
``a_n_<b>`` and ``b_n_<b>`` typically differ across bands.

#### `shared`

Replaces the per-band post-hoc step with **one joint refit** of a
higher-order coefficient shared across bands. The geometry-loop values
for ``(A1, B1, A2, B2)`` and per-band ``I0_b`` are frozen, and the
residuals subtract that frozen geometric model band by band (with the
``band_scale`` factor, since the geometry solve fitted
``delta·grad_b`` in band ``b``). Design matrix is the smallest
possible: ``(B·N, 2·L)`` where ``L = len(harmonic_orders)``.

**What is shared is the dimensionless shape, not the raw amplitude.**
Each band's higher-order columns are scaled by ``-sma·grad_b`` (the
centred ``grad_harmonic_<b>`` since 1.5.0), so the
fitted coefficient *is* the Bender-normalised amplitude; Schema 1 then
stores each band's own raw value ``shared_norm · (-sma·grad_b)``. The
per-band ``a_n_<b>`` columns therefore **differ** across bands, and
the invariant to check is that they all normalise to one number. See
"Shared higher harmonics mean a shared *shape*" at the top of this
document for the unit-rescaling table that motivated the change.
Errors come from the joint covariance, scaled back by ``|scale|`` per
band, so ``a_n_err_<b>`` is band-distinct too.

Astrophysical motivation: a multi-band joint fit is meant to produce
a single 1-D profile of the galaxy across bands; if the higher-order
geometric deviation genuinely differed band-to-band you should be
running ``harmonic_combination='ref'`` plus forced photometry instead.

#### `simultaneous_in_loop` and `simultaneous_original` (experimental)

Multi-band lifts of the single-band ``IsosterConfig.simultaneous_harmonics``
/ ``isofit_mode`` features. Both extend the joint design matrix to
``(B·N, B + 4 + 2·L)`` with shared higher-order columns; the
difference is when the wider solve fires:

- ``simultaneous_in_loop``: every iteration's joint solve uses the
  wider matrix. Geometry update reads ``coeffs[B..B+3]`` exactly as
  before — coefficient layout is unchanged at those indices.
- ``simultaneous_original``: standard 5-param iteration loop, then ONE
  wider joint solve over all orders runs after convergence (Ciambur
  2015 original variant).

Both modes emit a ``UserWarning`` at config construction, for **two
independent reasons**:

1. *Inherited.* The single-band equivalent has shown benchmark
   regressions; the joint constraint may or may not rescue it.
   Validate on PGC006669 and asteris before trusting the output.
2. *Multi-band specific.* Unlike ``shared``, these two modes still
   stamp **one identical raw amplitude** into every band, so what they
   share is a raw intensity residual rather than a shape: their raw
   coefficients do not normalise to a common value once the per-band
   gradients differ. Repairing this entangles with the geometry
   rescale (``band_scale``) and has been deferred. ``shared`` is the
   lower-risk choice for anyone who wants cross-band coupling of the
   higher orders.

#### Validators

- ``shared`` / ``simultaneous_*`` × ``harmonic_combination='ref'``:
  hard-error. Ref-mode bypasses the joint solver entirely.
- ``shared`` / ``simultaneous_*`` × ``fit_per_band_intens_jointly=False``:
  silently allowed. Compose cleanly with the ring-mean intercept mode.
- ``shared`` / ``simultaneous_*`` × ``loose_validity=True``: silently
  allowed. The jagged builders ``build_joint_design_matrix_jagged`` and
  ``build_joint_design_matrix_jagged_higher`` carry the higher-order
  columns through the loose-validity path.

#### Performance bar (Stage-1 D17 / Section 6.1 Q11)

All four modes must stay within ≤ 2.5× single-band wall time on the
asteris perf benchmark. Measured on the B=5 768² cutout on 2026-05-03.
**Historical:** as noted under Status, the table below has not been
regenerated since May 2026:

| Configuration | Median (s) | Ratio vs SB |
|---|---:|---:|
| singleband (i-band) | 0.209 | 1.00× |
| multiband independent | 0.293 | 1.41× |
| multiband shared | 0.279 | 1.34× |
| multiband simultaneous_in_loop | 0.317 | 1.52× |
| multiband simultaneous_original | 0.272 | **1.30×** |

All four PASS. ``simultaneous_original`` is the cheapest non-default
mode because one post-hoc joint solve replaces ``B × L`` separate
``compute_deviations`` calls.

### Per-band intercept mode revisited (Section 6.12)

The boolean ``IsosterConfigMB.fit_per_band_intens_jointly`` (default
``True``, renamed from the deprecated
``fix_per_band_background_to_zero=False`` in the Section 6.12 cleanup)
governs how each isophote's per-band intercept ``I0_b`` is computed.
See the [Per-band intercept mode](#per-band-intercept-mode) section
above for the full mechanism description.

The two modes are **numerically equivalent on full rings** because
sin(nφ) and cos(nφ) are orthogonal to the constant column over [0, 2π].
They diverge only on partial rings (loose validity, masked sectors),
where the joint solve absorbs harmonic-shape coupling between bands.
This is when the joint mode adds information across bands relative to
a per-band ring statistic.

Sky correction is **not** part of the fit. The optional post-process
``subtract_outermost_sky_offset(result, n_outer=N)`` lives in
``isoster.multiband.plotting_mb`` and operates only on already-fit
results; it never modifies the fit. The library never invokes it
implicitly. Demo scripts call it explicitly between FITS write and
QA plot generation; raw FITS files always preserve the unmodified
``intens_<b>``.

### Outer regularization (Stage-3 Stage-B; 1.3.0 rule)

Same rule and same fields as single-band. Set
``use_outer_center_regularization=True`` to shrink each geometry step of
an outward ring according to how well the joint fit can measure that
parameter on the ring:

```
sigma_amp = 1-sigma error of a shared geometry harmonic amplitude
            (root mean of the four variances, from the joint fit's covariance)
s_p       = |c_p| * sigma_amp / tolerance_p
step_p    = free step / (1 + outer_reg_strength * s_p^2)
```

``c_p`` is the factor that turns a harmonic amplitude into a step of
parameter ``p`` (it contains 1 / gradient of the joint fit). A ring that
measures a parameter much better than its tolerance moves freely; a ring
lost in the noise stays near the previous ring. ``s_p`` is a ratio of
two numbers in the same units, so the fit does not change when all
images are multiplied by a constant. There is no reference geometry and
no pull. The full description is in ``docs/08-outer-regularization.md``.

Two things to know in multi-band:

- The step damping is not applied under
  ``multiband_higher_harmonics='simultaneous_in_loop'`` (no warning is
  emitted for that combination).
- The centre, the ellipticity and the position angle are all damped by
  default since 1.3.0 (in 1.2.x only the centre was). To leave one
  undamped, set its tolerance to ``float("inf")``.

Five fields:

| Field | Default | Notes |
|---|---|---|
| ``use_outer_center_regularization`` | ``False`` | Master toggle. |
| ``outer_reg_strength`` | ``3.0`` | Strength of the damping; ``10`` is a stronger setting. |
| ``outer_reg_tolerance`` | ``{center: 0.05, eps: 0.05, pa: 0.1}`` | Change the data must be able to detect before a ring moves freely: ``center`` as a fraction of sma, ``eps`` dimensionless, ``pa`` in radians. All three keys required, all positive; a smaller value damps that parameter more and ``float("inf")`` leaves it undamped. |
| ``outer_reg_sma_onset`` | ``None`` | Optional radius (pixels) of a logistic ramp on the strength. ``None``: no ramp; the noise scaling alone keeps bright rings free. |
| ``outer_reg_sma_width`` | ``None`` (auto = ``0.4 * onset``) | Width of that ramp; only used when the onset is set. |

**Removed in 1.3.0.** ``outer_reg_mode``,
``outer_reg_ref_sma_factor`` and ``outer_reg_weights`` no longer exist;
passing any of them raises an error that says "removed in 1.3.0". The
reference geometry built by the driver was removed with the first two.
The weights duplicated the tolerances: a weight ``w`` is the same as
dividing that parameter's tolerance by ``sqrt(w)``, and a weight of 0 is
a tolerance of ``float("inf")``.

**Auto-enable.** With ``use_outer_center_regularization=True`` and
default ``geometry_convergence=False``, the validator emits a
``UserWarning`` and flips ``geometry_convergence=True`` automatically.
Without geometry convergence the fit runs to ``maxit`` on outer
isophotes with no change to recorded geometry — pure cost.
Suppress the warning by setting ``geometry_convergence=True``
explicitly.

**Sanity warning.** The validator also emits a warning for
``outer_reg_sma_onset < sma0`` (the ramp is already past its midpoint
on the first ring).

**Benchmarks.** The Asteris timing table and the PGC006669 strength ×
weights sweep that stood here were measured with the 1.2.x rule and
were deleted: their numbers (and the "eps / pa weight is binary, not
graded" conclusion drawn from them) describe the removed behaviour.
``benchmarks/multiband/bench_outer_reg_damping_asteris.py`` has not
been re-archived under 1.3.0.

### LSB auto-lock (Stage-3 Stage-C)

Backport of the single-band ``lsb_auto_lock`` family. Outward growth
starts in free-geometry mode; once the **joint combined gradient**
(plan section 7 S3) degrades — a relative joint gradient error
above ``lsb_auto_lock_maxgerr`` for ``lsb_auto_lock_debounce``
consecutive isophotes, OR a ``stop_code=-1``, OR a non-negative
joint gradient — the lock commits. Remaining outward isophotes
inherit the **shared geometry** of the anchor (the isophote
immediately *before* the streak) and switch to the configured
``lsb_auto_lock_integrator``. Inward growth and the central pixel
are untouched.

Four fields:

| Field | Default | Notes |
|---|---|---|
| ``lsb_auto_lock`` | ``False`` | Master toggle. |
| ``lsb_auto_lock_maxgerr`` | ``0.3`` | Trigger threshold on \|grad_err / grad\| (joint scalars). Stricter than the free-fit ``maxgerr=0.5`` so the lock fires before a stop_code=-1 would have. |
| ``lsb_auto_lock_debounce`` | ``2`` | Consecutive triggered isophotes before commit. |
| ``lsb_auto_lock_integrator`` | ``'median'`` | Integrator used in the locked region. |

**Hard-error validators** (plan section 7.5 items 2–3):

1. ``lsb_auto_lock=True`` ∧ any of ``fix_center`` / ``fix_pa`` /
   ``fix_eps`` ⇒ ``ValueError``. The lock requires free geometry on
   the outward sweep (mirrors single-band).
2. ``lsb_auto_lock_integrator='median'`` ∧
   ``fit_per_band_intens_jointly=True`` ⇒ ``ValueError``. The lock-
   fire path would clone the cfg with ``integrator='median'`` on a
   matrix-mode joint LS, which Stage-A's S1 rejects. **Default
   ``lsb_auto_lock_integrator='median'`` therefore requires the
   user to also set ``fit_per_band_intens_jointly=False`` when
   enabling the lock.** To use the matrix-mode joint solve with the
   lock, set ``lsb_auto_lock_integrator='mean'``.

**Soft warning + auto-enable.** ``lsb_auto_lock=True`` with
``debug=False`` (the default) emits a ``UserWarning`` and flips
``debug=True`` internally — the lock trigger reads top-level
``grad`` / ``grad_error`` row keys that the fitter only writes
under debug.

**Top-level result keys** (when ``lsb_auto_lock=True``):

- ``result['lsb_auto_lock']`` — ``True``.
- ``result['lsb_auto_lock_sma']`` — SMA of the trigger isophote
  (``None`` if the lock never committed).
- ``result['lsb_auto_lock_anchor_sma']`` — SMA of the true geometry
  anchor (the last clean isophote before the debounce streak, whose
  geometry the lock froze to); ``None`` if the lock never committed.
- ``result['lsb_auto_lock_count']`` — number of isophotes carrying
  ``lsb_locked=True`` in their row dict.

**Per-isophote keys** (present on every isophote when ``lsb_auto_lock=True``;
inward isophotes and the central pixel always carry ``False``, keeping the
schema uniform for FITS round-trips):

- ``iso['lsb_locked']`` — ``True`` for outward isophotes after the
  lock fires (the trigger isophote and all subsequent), ``False``
  for the anchor and earlier isophotes.
- ``iso['lsb_auto_lock_anchor']`` — ``True`` only on the trigger isophote
  itself, marks the SMA at which the lock committed.

**Asteris benchmark (May 2026; times not re-measured since).**
``benchmarks/multiband/bench_lsb_auto_lock_asteris.py`` compares
three configs (no lock, lock-mean, lock-median) on HSC g/r/i/z/y
(n_repeats=3, B=5, 768², 250k masked):

| configuration | median (s) | ratio vs SB | lock fires | lock SMA | n_locked | outer pa MAD |
|---|---:|---:|:---:|---:|---:|---:|
| singleband (i-band) | 0.219 | 1.00× | — | — | — | — |
| baseline (no lock) | 0.299 | 1.37× | no | — | 0 | 9.19e-02 |
| lock-mean | 0.280 | **1.28×** | yes | 238.4 | 9 | 6.31e-02 |
| lock-median | 0.313 | 1.43× | yes | 238.4 | 9 | **1.01e-02** |

All PASS the ≤ 2.5× single-band bar. ``lock-mean`` is actually
*faster* than ``baseline`` in this run. The locked-region isophotes
still pass through the per-isophote loop, with all three fix flags set,
but have no geometry left to update.
Outer-tail PA MAD drops from 9.19e-02 (baseline) → 1.01e-02
(lock-median): the lock pins outer geometry at the clean anchor,
exactly the LSB stabilization the feature is designed for.

> **Galaxy-type caveat (2026-05-04).** The lock is designed for
> **massive ellipticals / cD galaxies with extended LSB envelopes**
> — the regime where the inner geometry is the best estimate of the
> outer envelope's geometry and a hard freeze is the right LSB
> stabilizer. **Do not enable it as a default on arbitrary galaxy
> types.** On systems with genuine outer-disc geometry evolution
> (barred galaxies, S0 / spiral systems with a real bulge → disc
> transition, BCG → ICL transitions where the envelope rounds off),
> a hard lock pins the outer envelope to the inner geometry and
> obscures real structural change — the same failure mode the
> Stage-B outer-reg ``{1, 1, 1}`` caveat documents. For those
> targets, either leave the lock off, or raise
> ``lsb_auto_lock_maxgerr`` (e.g. to ``0.5``, matching the free-fit
> ``maxgerr``) so the lock delays firing until the joint gradient
> is genuinely lost. The aggregate scatter metrics (eps MAD ≈ 0,
> pa MAD ≈ 0) on locked isophotes look great in benchmarks but are
> the geometric signature of "geometry pinned at anchor," not
> "geometry tracked." Use the QA mosaics in
> ``outputs/benchmark_multiband/lsb_auto_lock_{asteris,pgc}/`` to
> read the trajectory, not just the scatter.

### Central-region geometry regularization (Stage-3 Stage-F)

Same rule as the single-band ``central_reg_*`` family. Geometry
is shared in multi-band, so the penalty is band-agnostic — no
per-band design choice. Among the iterations of a ring the fit records
the one with the smallest harmonic amplitude; with
``use_central_regularization=True`` a penalty that fades with radius is
added to that amplitude (``effective_amp``):

```
λ(sma) = central_reg_strength · exp(-(sma / central_reg_sma_threshold)²)

penalty = λ · ( w_eps · Δeps²  +  w_pa · Δpa²  +  w_center · (Δx0² + Δy0²) )

effective_amp = |max_amp| + sigma_amp · penalty
```

``Δpa`` is the smallest turn between the two ellipses: 179° and 1° are 2° apart
(up to 1.7.0 they counted as 178° apart).

where ``Δ*`` are the per-iteration changes from the previous
isophote's geometry. The gate is ``λ < 1e-6`` (penalty becomes exactly
zero past ~3× the threshold SMA). ``sigma_amp`` is the 1-sigma error of
a shared geometry harmonic amplitude from the joint fit. Since 1.3.0
the penalty is multiplied by it, which puts the penalty in the units of
``max_amp``: the fit does not change when all images are multiplied by a
constant.

The penalty only changes which iteration is recorded — it does not
modify the harmonic step. Iterations whose geometry jumped far from the
previous isophote at low SMA rank worse and are
not chosen as the new ``best_geometry``. Mechanically distinct from
the ``outer_reg_*`` damping (which shrinks the step itself)
and from ``lsb_auto_lock`` (which hard-freezes geometry).

Four fields:

| Field | Default | Notes |
|---|---|---|
| ``use_central_regularization`` | ``False`` | Master toggle. |
| ``central_reg_sma_threshold`` | ``5.0`` | Gaussian decay scale (px). Penalty essentially zero beyond ~3× threshold. |
| ``central_reg_strength`` | ``1.0`` | Strength at SMA=0, in units of the amplitude noise per unit squared geometry change. ``ge=0`` (zero is legal — feature on but inert). |
| ``central_reg_weights`` | ``{eps: 1, pa: 1, center: 1}`` | Per-axis weights. Unknown keys are rejected (validated unconditionally, even when the feature is off, to catch typos). |

Use case: stabilize fits in low-S/N central regions where the
harmonic amplitudes are noise-dominated and small geometry jumps
get amplified by ``coeff = (1-ε)/grad`` etc. The single-band
benchmark suite uses this on dim nuclei. Geometry is shared in
multi-band, so the penalty composes cleanly with all other
features (``loose_validity``, ``multiband_higher_harmonics``,
``outer_reg_*``, ``lsb_auto_lock``) without interaction validators.

### Forced-photometry mode (Stage-3 Stage-H)

Pass ``template_isophotes=...`` to ``fit_image_multiband`` to bypass
the iteration loop entirely and run forced multi-band extraction at
each template row's exact ``(sma, x0, y0, eps, pa)`` geometry.
Like a free fit, forced photometry runs on each band in its noise units
under ``band_noise_normalization`` (1.7.0) and scales its flux columns
back; each band is measured on its own, so the values agree with the
switch off to rounding, and the result records ``band_noise_scales``.
Common workflow:

```python
from isoster import IsosterConfig, fit_image
from isoster.multiband import IsosterConfigMB, fit_image_multiband

# 1. Fit single-band on a deep band first.
sb_cfg = IsosterConfig(sma0=10.0, maxsma=384.0, astep=0.1, debug=True)
sb_result = fit_image(i_image, mask=mask, config=sb_cfg)

# 2. Pass the single-band result as a multi-band template.
mb_cfg = IsosterConfigMB(
    bands=["g", "r", "i", "z", "y"], reference_band="i",
    compute_cog=True,
)
mb_result = fit_image_multiband(
    [g_image, r_image, i_image, z_image, y_image],
    masks=mask, config=mb_cfg,
    template_isophotes=sb_result,
    variance_maps=[g_var, r_var, i_var, z_var, y_var],
)
```

**Use case:** the user wants per-band HSC profiles but is not yet
ready to trust the joint multi-band fit, OR specifically wants the
i-band geometry to drive everything. Forced mode runs the per-band
sampler once across the shared geometry and emits the standard
multi-band result-dict shape — more efficient than running
single-band ``B`` times since the geometry pre-resolution and per-
band sampling work happens in one pass.

**Distinct from `harmonic_combination='ref'`.** Ref-mode still runs
the iteration loop and lets the geometry walk under the reference
band's harmonic constraint. Forced mode bypasses the iteration loop
entirely — geometry is bit-identical to the input template. The
distinction matters when users invoke forced mode specifically
because they want guaranteed-pinned geometry from a separate fit.

**Accepted template-input forms:**

- A path to a Schema-1 multi-band FITS file (e.g. an earlier
  ``fit_image_multiband`` run saved via
  ``isophote_results_mb_to_fits``).
- A path to a single-band FITS file (single-band's
  ``isophote_results_to_fits`` output). Single-band templates work
  because Stage-H only needs the geometry columns.
- A multi-band result dict (``fit_image_multiband`` return value).
- A single-band result dict (``fit_image`` return value).
- A list of dicts with ``sma`` / ``x0`` / ``y0`` / ``eps`` / ``pa``
  keys.

The list is sorted by ``sma`` ascending before extraction. ``sma=0``
rows dispatch to ``_fit_central_pixel_mb`` (per-band central
record); other rows dispatch to ``extract_forced_photometry_mb``
(per-band ring extraction).

**Validators (warn-and-ignore).** When ``template_isophotes`` is
provided, the iteration-loop-only features are no-ops and emit a
single ``UserWarning`` listing what was ignored:

- ``lsb_auto_lock=True``
- ``use_outer_center_regularization=True``
- ``use_central_regularization=True``
- ``harmonic_combination='ref'``
- ``multiband_higher_harmonics`` other than ``'independent'``

These features all live inside the iteration loop; forced mode
skips that loop. Forced mode always measures per-band, already-normalized
harmonics, so the result carries ``harmonics_shared=False`` whatever
``multiband_higher_harmonics`` is set to. ``compute_cog=True`` is fully legal — in fact the
primary use case on top of forced extraction (per-band CoG against
fixed geometry).

**Output schema** matches the standard multi-band schema with all
geometry columns carrying the template values exactly. Two extra
top-level keys signal the workflow:

- ``result['forced_photometry_mode']`` — ``True``.
- ``result['template_n_isophotes']`` — count of input rows.

Per-band ``intens_<b>`` / ``intens_err_<b>`` come from
``extract_forced_photometry_mb`` per template SMA.

**Per-band harmonic deviations are computed (Stage-H.1, 2026-05-04).**
When ``compute_deviations=True`` (the default), the orchestrator
runs a second pass after the per-row sampling to fill the per-band
harmonic columns ``a<n>_<b>`` / ``b<n>_<b>`` (and their error
variants) for every order in ``harmonic_orders``. Since 1.5.0 each band is
normalized by ``compute_harmonic_gradient_mb`` on the row's own ellipse,
the gradient a free fit uses, so forced photometry on a free fit's
ellipses reproduces that fit's harmonics. Up to 1.4.1 the gradient was
``np.gradient`` of ``intens_<b>`` against ``sma`` over the template rows,
which mixed rings with different ellipses and set a whole band's harmonics
to zero when one row had a non-finite intensity. Ring data is captured
during the first pass via the helper's ``return_ring_data=True`` flag, so
the fitted ring is not sampled twice. A band whose gradient is not a finite
negative number keeps zero harmonics on that row; ``grad_<b>`` holds the
gradient used (NaN where it could not be measured) and, with
``debug=True``, ``grad_harmonic_<b>`` holds the same value. Forced
photometry does not apply the ``maxgerr`` rule: no gradient error is
measured without a fit. Set ``compute_deviations=False`` to skip the
harmonic-fill pass and keep the columns zero.

### Per-band curve-of-growth (Stage-3 Stage-D)

Set ``compute_cog=True`` to enable per-band cumulative-flux
photometry. The driver runs once over the assembled isophote list
(ascending sma) after the inward + outward sweeps complete and
stamps the following columns onto each row dict — and thereby into
the Schema-1 ``ISOPHOTES`` table, since
``Table(rows=isophotes)`` auto-infers columns from the row dicts:

| Column | Per-band? | Description |
|---|:---:|---|
| ``cog_<b>`` | yes | Cumulative flux through this isophote in band ``b`` (sum of annular fluxes from the central pixel out). |
| ``cog_annulus_<b>`` | yes | Annular flux at this isophote in band ``b`` (``intens_avg_<b> × area_annulus``). |
| ``area_annulus`` | no | Area (px²) each ring adds beyond the largest ellipse inside it; shared because geometry is shared. Never negative: a ring smaller than an inner one adds nothing, and the ring after it is not counted twice. |
| ``flag_cross`` | no | Boolean; True when the previous (inner) isophote is not entirely inside this one (geometric test on centre, ellipticity and position angle). |
| ``flag_negative_area`` | no | Boolean; True where the raw annular area went negative before clamping. |
| ``flag_cog_interpolated_<b>`` | yes | Boolean (1.6.0); True where band ``b`` had no intensity and the curve used the interpolated one. |

The shared columns mirror single-band semantics. Per-band columns
are unique to multi-band and use each band's ``intens_<b>``
trapezoidal-averaged across the inner / outer ring of the annulus
(the first annulus uses the innermost isophote's ``intens_<b>``
alone). Since 1.6.0 a row whose ``intens_<b>`` is NaN (a band dropped
under ``loose_validity=True``, a masked central pixel, a stop-code-3
ring) inside the band's last measured ring takes the intensity
interpolated linearly in ``sma`` between its measured neighbours (the
first measured ring's intensity inside it), and is marked in
``flag_cog_interpolated_<b>``. Before, the NaN ran through the
cumulative sum and turned every later ``cog_<b>`` NaN. Rows beyond the
band's last measured ring stay NaN. A row with no area (``sma = 0``)
adds no flux.

The B=1 multi-band CoG equals the single-band CoG to rounding when
``intens_<b>`` matches the single-band ``intens`` (checked to a relative
1e-12 in
``tests/multiband/test_fitting_mb.py:test_compute_cog_mb_b1_matches_single_band_per_band_column``).

Schema-1 stays additive: when ``compute_cog=False`` (the default)
the new columns do not appear at all, and existing FITS files
round-trip unchanged. The plan-section 7 S7 decision (per-band
columns in the main per-isophote table, NOT a separate HDU) means
``compute_cog=True`` adds ``B × 2 + 3`` extra columns (e.g. 13
columns for B=5 HSC). The Schema-2 motivation if this becomes too
heavy is recorded in the plan doc.

## Error model (1.6.0)

The joint solve combines the bands with weights the user chooses. The error bars
must describe the noise in the data, not that choice. Until 1.6.0 they did not
(review items C1, C2, C3 and C12 of `docs/archive/review-pre-drafting-2026-12-03.md`):

- Without a variance map every band reported the same `intens_err_<b>`, from a
  residual variance pooled over all bands, and the geometry errors used the same
  pooled value. A band forty times quieter than the other reported the noisy
  band's error (C1).
- With `loose_validity=True` and no variance map every `intens_err_<b>` was 0 (C2).
- The errors were the bare `(AᵀWA)⁻¹`, which is a covariance only when the weights
  are the inverse variances. `band_weights={"g": 10, "r": 10}` shrank every error
  by √10, and `loose_validity_band_normalization="per_band_count"` inflated them
  by about √N (C3).
- A band dropped from the solve by loose validity still entered the pooled
  gradient (C12; see "Joint gradient weighting").

**What each sample's noise is.** With a variance map, its pixel variance. Without
one, its band's own noise: the scatter of that band's samples about the band's
own harmonic fit (intercept, first and second harmonics, and the extra orders when
the joint model carries them), floored at `sigma_bg**2`. It is counted as
single-band counts it: divided by `N − p` for the geometry and harmonic errors,
by `N` for the intensity errors (single-band's `rms/√N`). Neither the joint
residual nor a pooled variance will do: the joint residual of a quiet band holds
the misfit of shared terms that a noisy band set, which made the quiet band's
error about 3.7 times its actual scatter in the review's fixed-geometry test (a first
version of this change; its log was not kept).

**How the errors follow from it.** The covariance of the coefficients of the
solve is the sandwich

```
C = (AᵀWA)⁻¹ · AᵀW S WA · (AᵀWA)⁻¹
```

with `A` the design matrix that was solved (shared columns scaled by
`band_scale[b]` under the geometry-parameterised solve), `W` the row weights the
solve used and `S` the noise of each row. `C` is right for any weights, and it
does not change when every weight is multiplied by one factor: **band weights are
relative**. They decide how the bands are combined (and so how large the
combined error is), not the noise scale. When `W` is `S⁻¹` times one factor
(variance maps, equal band weights, no count normalization) `C` is that factor
times `(AᵀWA)⁻¹`, which is what the code returns, bit for bit as before.

- Geometry errors: the shared block of `C`, propagated as in single-band
  (Jedrzejewski 1987).
- `intens_err_<b>` of a co-fitted intercept: `√C[b, b]` with the noise counted
  over `N`. On a complete ring the intercept is uncorrelated with the harmonics
  and this is exactly the band's single-band `intens_err`; on an incomplete ring
  it is larger, because the intercept is then correlated with the harmonic terms.
  With `fit_per_band_intens_jointly=False` each band reports its own ring
  statistic and its error, with the scatter about the band's own fit.
- Higher-order harmonics: `independent` comes from each band's own
  `compute_deviations` (unchanged). `shared` and `simultaneous_*` take `C` of
  their own solve, built the same way.
- Reference mode (`harmonic_combination='ref'`) is unchanged: the reference band
  alone sets the geometry, and its own residual variance scales its covariance.

**Calibration.** Thirty noise draws per case, two bands, one ring at sma 20; the
ratio is the median reported error over the scatter of the value, for the joint
fit and for single-band fits of each band on the same images. The intensity is
measured with the geometry fixed at the truth (both fits read the same ellipse),
`eps` with the geometry free, against the single-band fit of the band that
dominates the joint geometry. A ratio below 1 in both columns is the effect of
neighbouring samples sharing pixels, which neither path models (a later unit adds
a corrected column). Before → after, joint ratio over single-band ratio
(`tests/multiband/test_error_model_mb.py`; logs in
`outputs/benchmark_prepaper_fixes/u2/calibration_{before,after}.log`):

| case | `intens_g` | `intens_r` | `eps` |
|---|---|---|---|
| noise 0.05 against 2.0, OLS | 28.726 → 1.000 | 0.727 → 1.000 | 0.805 → 1.020 |
| flux 2000 against 20, OLS | 1.019 → 1.000 | 1.031 → 1.000 | 1.010 → 1.016 |
| variance maps, weights 1 : 5 | 1.000 → 1.000 | 0.447 → 1.000 | 1.087 → 1.114 |
| loose validity, OLS | 0.000 → 1.000 | 0.000 → 1.000 | 0.805 → 1.020 |
| star masks, loose, `per_band_count` | 0.000 → 1.055 | 0.000 → 1.030 | 8.382 → 1.030 |

**What the change does to fits.** Errors do not feed back into the fit except in
three places:

- The pooled gradient and its error drive the geometry step, `maxgerr`, the
  gradient signal-to-noise checks and the LSB lock. They change only through C12,
  under loose validity on rings where a band is dropped. On the harness's loose
  mocks (`mb_mock_loose`) 154 rings of 50 galaxies changed geometry, all between
  sma 217 and 288 px. With the C12 change undone, every non-error column of both
  loose sets is identical to the code before this change
  (`outputs/benchmark_prepaper_fixes/u2/c12_attribution.log`). Against the
  truth, the 110 changed rings that converged in both versions are neither better
  nor worse (median eps offset 0.0130 → 0.0096, PA 0.0253 → 0.0299 rad, centre
  2.674 → 2.620 px).
- The outer and central regularizations measure steps against `sigma_amp`, the
  noise of a geometry-harmonic amplitude, now taken from `C`. With both on, a
  two-band mock moved by at most 7e-4 px in the centre and 5e-4 rad in PA under
  OLS, not at all with variance maps and equal weights, and by at most 5.81e-10 with
  weights 1 : 5 (`outputs/benchmark_prepaper_fixes/u2/regularization_feedback.log`).
- The renderer's harmonic signal-to-noise cut reads the harmonic errors, which
  change only in `shared` and `simultaneous_*` mode.

Everything else (the convergence test, which reads the ring scatter) is untouched.
On the harness's real galaxies (96 SGA galaxies in default, loose and per-band-mask
settings, all with variance maps and equal weights) every column is identical.

**Cost.** One compiled call per ring, for the reported iteration
(`numba_kernels_mb.joint_error_covariance`; see `docs/04-architecture.md`,
"Compiled multi-band iteration"). With variance maps and equal band weights not
even that: the covariance is then `w (AᵀWA)⁻¹`, returned at once. The call agrees
with the NumPy form to rounding: on the comparison harness only error columns
move, by at most 1.01e-13 of their value on the mocks, and nothing moves on the
SGA sets. Without numba the NumPy form runs: it rebuilds the solve's rows and
fits each band again, which is what made the first version of this change cost
16 %. Three alternating rounds, median of the rounds (each a median of seven
runs for the 57-ring g + r fit), code before the error model → NumPy form →
compiled:

| fit | before 1.6.0 errors | NumPy form | compiled |
|---|---:|---:|---:|
| 57-ring g + r, no variance map | 34.8 ms | 41.4 ms | 33.5 ms |
| 57-ring g + r, variance maps | 34.2 ms | 35.5 ms | 34.6 ms |
| 57-ring g + r, loose validity, no variance map | 40.5 ms | 47.7 ms | 41.6 ms |
| 40 SGA g + r galaxies, total | 1.67 s | 1.75 s | 1.69 s |
| 40 SGA g + r galaxies, loose validity, total | 1.994 s | 2.096 s | 2.047 s |

Logs: `outputs/benchmark_prepaper_fixes/u2b/timing_rounds.log` and
`timing_summary.log`; the SGA galaxies carry variance maps.

## Uncertainty parity with single-band

Multi-band and single-band now follow the same four rules for building an
uncertainty. Each had drifted independently, and every drift reported a number
that belonged to a different estimator than the one printed beside it.

**1. An error belongs to the statistic actually reported.** Multi-band used the
variance of an inverse-variance-weighted mean everywhere, regardless of what was
reported. Under `integrator='median'` the reported value is a plain median, so
its uncertainty needs the median's own variance — the heteroscedastic form
`π·N / (2·(Σ 1/√vᵢ)²)` under WLS, or `(π/2)·σ²/N` under OLS. The mismatch was
not a subtle heteroscedastic effect: with a *uniform* variance map the retired
value was wrong by exactly `√(π/2) = 1.253`, because the median's penalty was
simply absent. This applies both to the per-band intensity error
(`_per_band_intercept_variance`, used by the four decoupled solvers and by
`intens_err_<b>`) and to the per-band gradient error (`compute_joint_gradient`,
which now calls the shared `_ring_statistic_and_variance`).

Measured on a Sérsic ring at `sma=20` with the noted variance map:

| variance map | integrator | quantity | new / retired |
|---|---|---|---|
| smooth ramp | mean | gradient error | 1.012 |
| smooth ramp | median | gradient error | 1.257 |
| azimuthal split | mean | gradient error | 5.007 |
| azimuthal split | median | gradient error | 1.634 |
| uniform | median | `intens_err_<b>` | 1.253 |
| smooth ramp | median | `intens_err_<b>` | 1.257 |
| azimuthal split | median | `intens_err_<b>` | 1.634 |

**2. The OLS scatter term uses residuals, not raw ring scatter.** A ring's real
m=1 / m=2 signal is deterministic structure the model fits, and it averages out
of the intercept, so leaving it in the scatter overstates the error. Single-band
uses `np.std(intens - model)`; the four decoupled solvers now evaluate their
fitted geometric block and score the intercept on the residuals the same way.

**3. A band's noise is measured about the complete fitted model.** Without a
variance map, each band's noise is the scatter of its samples about its own
harmonic fit, and that fit includes every order the joint model carries
(`simultaneous_*` and `shared` add their higher orders). Leaving fitted
structure out charges it to the noise: on a noiseless synthetic built from its
own coefficients the truncated form returned **30.5**, the complete one `0.0`.
This is the multi-band port of the single-band truncated-model fix in
`fit_isophote`.

**4. One noise per band, one floor.** The `sigma_bg**2` floor is applied to
each band's noise where it is measured (`_band_noise_variance`), so every error
built from it shares the floor: the geometry and intensity errors, and the
higher-harmonic errors of `shared` and `simultaneous_*`. The default
`independent` higher-harmonic errors are not built from it (each band and order
is fitted on its own after the ring converges, as in single-band) and are not
floored. A band whose own fit has no degree of freedom
left gets `0.0` rather than `None`: the model passes through every point, so it
carries no information about the noise. `None` once made the harmonic
attachers publish a raw `(AᵀA)⁻¹` diagonal, an arbitrary scale rather than an
error. The error model itself is described in "Error model (1.6.0)" above.

The rule that decides which errors take the floor is the same as in
single-band (1.6.0, review C20), and it is about **where the noise comes
from**, not what kind of quantity the error belongs to:

> Without a variance map, every geometry and intensity error is built from a
> scatter of the ring's own samples, and that scatter is floored at `sigma_bg`.
> With a variance map, the map is the noise and nothing is floored.

Until 1.6.0 the rule was by kind: a fitted intercept took the floor and a plain
ring statistic (decoupled mode, the other bands of reference mode, forced
photometry, single-band's `intens_err`) did not. The two kinds of number are
different, but they share their noise, and an error that ignores the user's
`sigma_bg` understates the error of a ring average: on single-band mocks with
pixel noise 1 and `sigma_bg = 1` (`outputs/benchmark_prepaper_fixes/u3/f_sigma_bg_floor.py`)
the spread of the reported intensity over 150 noise draws was 1.78 times the
median reported error without the floor and 1.39 times with it (cubic reads).

Measured by scaling `sigma_bg` from 5 to 50 (a 10× change in the floor) on two
bands without a variance map (`outputs/benchmark_prepaper_fixes/u3/f_floor_table_mb.py`):

| error | coupled joint | decoupled | reference mode |
|---|---|---|---|
| `eps_err` (and the other geometry errors) | 10.00× | 10.00× | 10.00× |
| `intens_err_g` (the reference band in reference mode) | 10.00× | 10.00× | 10.00× |
| `intens_err_r` | 10.00× | 10.00× | 10.00× |
| `a3_err_<b>` (`independent` mode) | 1.00× | 1.00× | 1.00× |

The intensities themselves still differ by mode: in coupled joint mode every
`intens_<b>` is a co-fitted intercept, in decoupled mode a ring statistic, and in
reference mode the reference band's is the fitted intercept `coeffs_ref[0]` and the
others' a ring statistic. With incomplete angular coverage the fitted intercept
and the plain mean were measured at 100.0 against 101.32.

`independent` higher-order errors come from the shared `compute_deviations`,
which derives its own residual variance; single-band's non-ISOFIT harmonic
errors behave identically, so that row is parity rather than a gap.

**Non-reference bands in reference mode report the same reducer as everywhere
else.** Their `intens_<b>` comes from `_per_band_mean_or_median`, so under WLS it
is the inverse-variance-weighted mean — the estimator whose variance
`intens_err_<b>` reports, and the one every other WLS path in the package uses.
Ref mode previously widened its coefficient vector with a plain `np.mean` while
reporting the weighted mean's error beside it: on a bimodal variance map the
reported error understated the reported value's own error by a factor of ten
(0.0904 against 0.9026). Under OLS both reducers give the plain mean, so nothing
changes there. Ref mode cannot select `integrator='median'` — two config
validators together exclude that combination — so this is always a mean.

**Reference mode takes its scale from the band it actually solved.** The
harmonic coefficients come from `fit_first_and_second_harmonics_ref`, which sees
only the reference band, so scaling their covariance with a residual variance
pooled over every band let a band *outside* the solve set its noise level.
Holding the reference band byte-identical and raising a second band's noise from
0.2 to 20 moved `eps_err` by 18×; at fixed geometry the pooled form spanned a
factor of 99 across a 1000× noise change. `_reference_residual_variance` now
computes the scale from the reference band's own residuals against the exact
five-parameter model it fitted, and it is passed through the
`residual_variance=` keyword — the same mechanism single-band uses in
`compute_parameter_errors`. The reference band's geometry errors and its
`intens_err_<ref>` therefore share one scale, and both are now bit-identical
under changes to any other band.

### The `sigma_bg` floor is the same in both

Until 1.6.0 a multi-band fitted intercept took the `sigma_bg` floor under OLS and
single-band's `intens_err = rms/√N` did not. Since review item C20 every
intensity error without a variance map is floored, so for B = 1 on a complete
ring the two agree to rounding with and without `sigma_bg`
(`test_b1_parity_harness.py`). The convergence floor is `max(scatter, sigma_bg)`
in both (it was `sigma_bg/√N`, which rarely acted).

Since 1.7.0 `sigma_bg` may be one value per band. Each band's errors are then
floored at its own value; the convergence test, which pools the bands, uses
`sqrt(Σ w_b σ_b² / Σ w_b)` (the reference band's value under `ref`). A single
number is the same raw value in every band, as before. Under
`band_noise_normalization` every value is divided by its band's noise scale
with the image, so the floors act as in raw units.

## Testing

Multi-band tests live under `tests/multiband/` (918 collected with isoster 1.8.0).
The per-module counts below are the collected counts of that version. Eleven further
files are not in the table:
`test_b1_parity_harness.py` (50 since 1.6.0; `intens_err` included), `test_geometry_parameterised_solve.py`
(17), `test_joint_gradient_weighting.py` (14),
`test_forced_loose_validity_mb.py` (12),
`test_sampling_interpolation_mb.py` (11),
`test_wls_truth_recovery_mb.py` (11), `test_unit_invariance_mb.py`
(8), three added in 1.6.0: `test_input_hardening_mb.py` (30; inputs and
configuration checked at entry), `test_fixed_shape_mb.py` (4; with the shape
fixed each band equals a single-band fit) and
`test_first_iteration_units_mb.py` (2), and one added in 1.7.0:
`test_band_noise_mb.py` (67; fits independent of each band's flux units).

| Module | Cases | Coverage |
|---|---|---|
| `test_config_mb.py` | 96 | band-name regex, duplicate detection, reference-band membership, band_weights validation, integrator restriction, SMA/iteration consistency, loose-validity field defaults + normalization compatibility, multiband_higher_harmonics enum (4 values + parametrized variants), harmonic_orders validator (empty / <3 / duplicates / unique-sort), simultaneous_* experimental warning, shared-mode no-warn, ring-mean intercept × ref-mode incompatibility, Stage-3 fields (outer_reg / lsb_auto_lock / central_reg / compute_cog / forced-photometry validators). |
| `test_sampling_mb.py` | 20 | B=1 numerical parity with single-band sampler, shared-validity (per-band masks, NaN), invalid-variance marking (non-finite and non-positive → NaN + warning, samples dropped, retired sentinels absent), all-masked degeneracy, mask broadcasting, variance all-or-nothing rejection, joint design matrix kernel parity. |
| `test_gradient_error_mb.py` | 10 | Per-band gradient error matches the reported ring statistic under both integrators; heteroscedastic mean error exceeds the retired inverse-variance form; uniform variance reproduces it; OLS median carries the √(π/2) penalty; B=1 gradient and error equal single-band's exactly. |
| `test_intercept_error_mb.py` | 17 | `_per_band_intercept_variance` against each reported statistic (IVW mean, plain mean, median); WLS median wrong by √(π/2) even for uniform variance under the retired pairing; OLS uses residual not raw scatter; empty band contributes 0.0; all four decoupled solvers write the matching `cov[b, b]`. |
| `test_residual_variance_mb.py` | 27 | Each band's noise is measured about its own complete fit: a noiseless simultaneous model gives a zero covariance (rectangular and jagged input), the truncated form is shown to charge the harmonics to the noise, the noise of a noisy band is recovered; `simultaneous_in_loop` geometry, harmonic and intensity errors share one scale end-to-end; the `sigma_bg**2` floor is applied inside the helper and reaches both geometry and per-band intensity errors; the floor is a lower bound, not a rescale; a band with no degree of freedom left reports `0.0` (not `None`) and still takes the floor; harmonic attachers publish zero rather than an unscaled `(AᵀA)⁻¹` diagonal; reference-mode scale comes from the reference band alone (bit-identical across a 1000× noise change in an excluded band) and its fitted intercept shares that scale; non-reference bands report the inverse-variance-weighted mean matching their error, on a bimodal variance map where it cannot coincide with the plain mean. |
| `test_error_model_mb.py` | 20 | 1.6.0 error model: over 30 noise draws, a joint fit's reported/actual error ratio equals a single-band fit's for each band (intensity at fixed geometry, `eps` free) with fortyfold noise contrast, hundredfold flux contrast, variance maps with weights 1 : 5, loose validity, and star masks with `per_band_count`; multiplying every band weight by 10 changes no fitted value and no error in nine modes (OLS, WLS, loose with masks, `per_band_count` with and without variance maps, decoupled, `shared`, both `simultaneous_*`); loose validity without variance maps reports non-zero errors; two copies of one band give the single-band geometry, its geometry errors over √2 and its intensity error; a band dropped by loose validity leaves the gradient, its error, the geometry and every error exactly as if it had no samples (OLS and WLS). |
| `test_harmonic_gradient_mb.py` | 24 | 1.5.0 harmonics: the per-band centred gradient equals the single-band function, also with linear steps, the median and eccentric-anomaly sampling, and its rings are clipped; a band dropped under loose validity keeps NaN harmonics and a NaN gradient in a free fit and in forced photometry; the gradient column survives a FITS round trip; a ring that fails (stop -1) after a best iteration with a good gradient stores none; a `simultaneous_*` band without a gradient stores zeros; `n_valid_<b>` equals `ndata` on every ring; a planted b4 recovered within 1 %; stored values equal a fresh measurement on the reported ellipse where the last iteration differs; zeros where the pooled gradient fails `maxgerr`; `independent` drops only the band whose own gradient fails, `shared` does not; forced photometry reproduces the free fit's harmonics; `grad_harmonic_<b>` on every debug row. |
| `test_ring_loop_mb.py` | 78 | 1.8.0: the compiled loop of a ring against the Python loop, ring by ring: 27 sets of options with and without variance maps, 2, 5 and 9 bands, noisy galaxies with large masks, rings across the image edge, the pooled gradient on random rings, a singular solve, every digit in two processes. |
| `test_speed_mb.py` | 222 | 1.6.0: the compiled error step agrees with its NumPy form within 1e-10 of the diagonal scale in every setting (shared and loose layout, variance maps or not, band weights, decoupled intercepts, extra orders, geometry factors, count normalization, floor, intercept recount; the variance-map shortcut bit for bit, also without numba); too few samples and a singular own fit match it; whole fits in 10 settings keep geometry and intensities bit for bit and errors within 1e-9; regularized fits agree to rounding; the step runs at most once per ring. 1.5.3: under loose validity the compiled samples and ring means equal the separate calls (per-band masks, a band without samples, heavy-tailed noise, asymmetric clipping, a band constant to rounding); whole fits with them identical in 16 settings, including a dropped band; the compiled loose iteration within 1e-9 of the error ring by ring and within 1e-6 over whole fits in 13 settings, with identical stop codes and counts; other solve modes never call it; a singular fit falls back; compiled harmonics of per-band sample sets within 1e-7 of the error, short arcs and tiny rings handed back. 1.5.2: compiled sums equal NumPy's to the last bit; clipping on a band that is constant to rounding; ring means of the gradients, per-band masks and the loose read by equality; compiled harmonics within 1e-9 of their error and handed back on a short arc. 1.5.1 speed changes: the compiled ring read returns the arrays of the separate calls bit for bit (cubic, bilinear, mask, NaN pixels, unusable variances, image edge) and is used only with one shared mask; the output row is built once per ring; the compiled iteration agrees with the separate functions ring by ring and over whole fits in nine settings; reference mode, loose validity, in-loop harmonics, decoupled intercepts and per-band masks never call it; a singular compiled fit falls back. |
| `test_fitting_mb.py` | 96 | joint solver recovery, B=1 single-band parity, WLS exact covariance, band-weight scaling, per-band sigma clip + AND, planted-galaxy recovery, ref-mode fallback, forced photometry, ring-mean intercept mode, loose-validity (band drop / n_valid columns / normalization), Stage-3 features (median intercept, outer-reg damping, lsb_auto_lock state machine, compute_cog wiring, central-reg penalty, forced-mode end-to-end + warn-list), **review-pass regressions** (B1 OLS rescale, B2 forced warn-list extensions, B3 forced-mode `grad_<b>`, H1 config immutability, H3 central-pixel WLS error, H4 SEM scaling). |
| `test_higher_harmonics.py` | 24 | All four enum values; per-band-equality of shared higher orders; planted-m=4 recovery (shared + simultaneous_*); loose-validity × simultaneous (jagged kernel); simultaneous_original ≈ shared within tolerance; experimental UserWarning; FITS round-trip; harmonic_orders=[3,4,5,6] writes 16 expected per-band columns; D16 normalization separates curves under sharing; direct solver-level fit_simultaneous_joint{,_loose} planted-recovery. |
| `test_driver_mb.py` | 23 | B=1 → single-band delegation, B=2 end-to-end recovery, WLS variance-mode tagging, band_weights passthrough, ref-mode end-to-end, error paths. |
| `test_utils_mb.py` | 17 | FITS Schema-1 round-trip (per-band columns, loose validity, WLS variance mode, compute_cog), PrimaryHDU multi-band keywords, ASDF round-trip (Stage I — per-band columns, IsosterConfigMB recovery, compute_cog, lsb_auto_lock metadata, import guard), `load_bands_from_hdus`. |
| `test_plotting_mb.py` | 8 | Composite QA renders without exception, with SB constants, missing-bands error, image-count mismatch, loose-validity n_valid panel. |
| `test_cli_mb.py` | 10 | Stage-J: smoke runs (FITS / CSV / ASDF), banner output + `--quiet`, YAML-only bands, `--template` forced-photometry geometry parity, error paths (missing `--bands`, mismatched counts, `--reference-band` not in `--bands`, `--mask`/`--masks` mutual exclusion). |

Run with:

```bash
uv run pytest tests/multiband/ -v
```

## Related docs

- `docs/04-architecture.md` — multi-band module tree.
- `docs/02-configuration-reference.md` — single-band config (most
  multi-band fields share the same semantics).
