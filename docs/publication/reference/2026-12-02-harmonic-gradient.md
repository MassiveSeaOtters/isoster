# Harmonic normalization by a centred gradient, and bare-fit speed-ups (isoster 1.4.0, 2026-12-02)

> The factor `|grad_harmonic| / |grad|` on the 200 SGA-2020 galaxies was re-measured on
> isoster 1.7.0 (2026-12-05, [session B quick items](2026-12-05-session-b-quick-items-1-7-0.md), N9): median 1.031 inside
> 0.1 R_ref and 1.139 to 1.214 between 0.1 and 2 R_ref, against 1.031 and 1.148 to 1.256
> in the "SGA-2020" table below (1.6.0 clips both rings of `grad`).

Stored harmonics `a_n`, `b_n` are the raw sine and cosine amplitudes along a ring divided
by `sma * |dI/da|`. Up to 1.3.0 the `dI/da` was the fit's own gradient. isoster 1.4.0
measures a separate gradient for this division. This record holds the measurements behind
that change and behind the speed-ups that came with it. Every number was printed by a
script in `benchmarks/harmonic_gradient/`; the outputs are in
`outputs/benchmark_harmonic_gradient/`.

## What was wrong in 1.3.0

Three things, all in the denominator:

1. **One-sided difference.** The fit's gradient is the difference between the ring at
   `sma` and the next ring outward (`sma * (1 + astep)`), the rule of photutils and IRAF.
   Plotted against radius on linear axes, a galaxy profile flattens outward (its second
   derivative is positive), so the straight line to the next ring is shallower than the
   slope at `sma`. The denominator is too small and the harmonics too large. To first
   order the error of the slope is `(step / 2) * d2I/da2`. It reverses sign where a
   profile steepens outward (inside a flat core, on the inner side of a break).
2. **Starting ellipse.** With `use_lazy_gradient=True` (default) the gradient is measured
   on the first iteration and reused, so it belongs to the ellipse the ring started from,
   not the one it reports.
3. **Unequal clipping.** The ring at `sma` was sigma-clipped and the comparison ring was
   not.

## The change

`compute_harmonic_gradient` (`isoster/fitting.py`) measures, once per ring and after the
iteration has ended, the difference between the rings at `sma / (1 + r)` and
`sma * (1 + r)` on the reported ellipse, divided by their distance (`r = astep`, or
`astep / sma` with `linear_growth`). Both rings are read, clipped and averaged like the
fitted ring. The free fit (post-hoc harmonics, simultaneous harmonics, in-loop ISOFIT) and
forced photometry divide by it. When it cannot be measured (a ring empty or outside the
image, or a slope that is not negative) the harmonics are zero in a free fit and `NaN` in
forced photometry. The debug column `grad_harmonic` stores it; `grad` remains the fit's
own gradient. The gradient used inside the iteration is unchanged.

Multi-band fits are not changed in 1.4.0 and still divide by a one-sided gradient.

## Mocks with a known answer

Script: `mock_truth.py`. Sersic images (R_e = 40 px) with one planted harmonic of
amplitude 0.02; the reference is the analytic raw amplitude divided by the analytic slope.
Rings are judged when their semi-minor axis is at least 12 px. The table gives the largest
deviation of stored / true from 1 over the judged rings, by the logarithmic slope
`-dlnI/dlna` of the ring; the same rings in 1.3.0 are in brackets.

| Sersic n | slope below 3 | slope 3 to 5 | slope above 5 |
|---|---|---|---|
| 1 | 0.3 % (15 %) | 1.2 % (25 %) | 15 % (72 %) |
| 2 | 0.5 % (18 %) | 2.4 % (29 %) | no rings |
| 4 | 0.9 % (19 %) | 1.0 % (20 %) | no rings |

- The four planted modes (a3, b3, a4, b4), both ellipticities (0.3 and 0.6), in-loop
  ISOFIT and `use_lazy_gradient=False` give the same numbers as the default.
- `astep = 0.05`: 0.1 to 0.3 % below slope 3 (1.3.0: 8 to 9 %). `astep = 0.2`: 1.3 to
  2.9 % (1.3.0: 27 to 39 %). Linear steps of 2 px: at most 0.3 % (1.3.0: 4 to 12 %).
- The acceptance fixed before the first run was 1 % below slope 3 and 2 % for slopes 3 to
  5. The n = 2 mock misses the second limit (2.4 %). Which rings are judged was changed
  once after the first run (from sma above 8 px to a semi-minor axis above 12 px, and a
  linear step of at most 10 % of sma), because at ellipticity 0.6 the inner rings are not
  resolved by the pixel grid and the raw amplitude is off by up to 27 % whatever the
  gradient. The thresholds were not changed.
- With noise (sigma = I_e / 50 per pixel, 30 seeds, n = 4) the median of stored / true is
  0.97 to 1.02 out to 3 R_e, where 1.3.0 gave 1.10 to 1.17.

At the effective radius of the n = 4 mock, 1.3.0 stored a harmonic 13.5 % too large and
1.4.0 stores one 0.2 % too small.

## The 2-D model

Script: `cross_checks.py render`. The renderer applies a harmonic as a radius shift on
the profile, so a harmonic that is too large is drawn too large. Ratio of the cos(4 phi)
amplitude of the model to that of the image on the true ellipse:

| sma / R_e | n = 1, 1.3.0 | n = 1, 1.4.0 | n = 4, 1.3.0 | n = 4, 1.4.0 |
|---|---|---|---|---|
| 0.5 | 1.04 | 1.00 | 1.12 | 1.00 |
| 1 | 1.09 | 1.00 | 1.12 | 0.98 |
| 2 | 1.18 | 1.00 | 1.16 | 1.00 |
| 4 | 1.38 | 0.97 | 1.20 | 1.02 |

## photutils on the same mocks

Script: `cross_checks.py photutils` (photutils 2.3.0). Stored b4 / true:

| sma / R_e | n = 1 photutils | n = 1 isoster 1.4.0 | n = 4 photutils | n = 4 isoster 1.4.0 |
|---|---|---|---|---|
| 0.97 | 1.05 | 1.00 | 1.10 | 1.00 |
| 2.3 | 1.17 | 1.00 | 1.13 | 1.00 |
| 4.1 | 1.34 | 0.96 | 1.15 | 0.99 |

isoster and photutils no longer store the same `a_n`, `b_n`. They differ by the ratio of
the two gradients, which depends on the profile; there is no fixed conversion factor.

## SGA-2020

Script: `sga_check.py`, 200 galaxies of `bm1r2_batch01` (every tenth), campaign settings,
fitted with 1.3.0 and with 1.4.0.

- 13,012 rings in both. Geometry, intensity, their errors (centre errors included), the
  fit's gradient and its relative error, stop codes and iteration counts are identical on
  every ring.
- 10,805 rings stored harmonics in 1.3.0 and 10,801 in 1.4.0. The four lost rings are in
  four galaxies at a median of 2.9 R_ref, with a median relative gradient error of 0.44.
- Factor by which the 1.3.0 harmonics were larger, on the 7,650 rings with a relative
  gradient error below 0.1:

| sma / R_ref | rings | 16th percentile | median | 84th percentile | fraction above 1.20 |
|---|---|---|---|---|---|
| below 0.1 | 3441 | 0.980 | 1.031 | 1.094 | 0.010 |
| 0.1 to 0.25 | 1752 | 1.076 | 1.148 | 1.229 | 0.236 |
| 0.25 to 0.5 | 1378 | 1.081 | 1.169 | 1.313 | 0.389 |
| 0.5 to 1 | 1007 | 1.097 | 1.217 | 1.419 | 0.558 |
| 1 to 2 | 72 | 1.050 | 1.256 | 1.464 | 0.569 |
| all | 7650 | 1.000 | 1.098 | 1.230 | 0.207 |

- The median change of a stored harmonic is 0.0003 to 0.0004 and the 90th percentile
  0.006 to 0.007; it exceeds the harmonic's own error on 12 to 15 % of rings. The error
  scales with the value, so the significance of a harmonic is unchanged.
- Residual of the 2-D model drawn with harmonics, 1.4.0 against 1.3.0, beyond the Phase-4
  null thresholds: inner zone better on 10.0 % of galaxies and worse on 3.5 %; middle zone
  6.0 % and 2.0 %; outer zone 1.5 % and 2.0 %.
- Before the change, a separate measurement on the same galaxies showed how much of the
  factor is the starting-ellipse problem: the one-sided gradient re-measured on the
  reported ellipse agreed with the stored one within 1 % on 47 % of rings and within 5 %
  on 75 %.

## Geometry errors: measured, not changed

Script: `cross_checks.py errors`. The geometry errors (`eps_err`, `pa_err`, centre) still
divide by the fit's one-sided gradient, which is 10 to 14 % too shallow on the n = 4 mock.
Against the seed-to-seed scatter of the fitted values (100 seeds, sigma = I_e / 50):

- On a mock with no planted harmonic the reported errors are 0.9 to 1.2 times the scatter
  without a variance map and 1.0 to 1.4 times with one.
- On the mock with a planted b4 = 0.02 and no variance map they are 2 to 8 times the
  scatter inside R_e and 1.0 to 1.2 times beyond 1.7 R_e. Without a variance map the
  errors are scaled by the residual of the five-term ring model, which then contains the
  planted harmonic.

The second effect is far larger than the gradient's, so the errors were left as they are.

## Run time

Script: `sga_bare_fit.py` on 40 SGA-2020 cutouts, one process, bare default fit (no debug
columns, aperture photometry or curve of growth), minimum of 7 runs per galaxy, the three
code versions timed in turn, twice.

| | variance map off | variance map on |
|---|---|---|
| 1.3.0, median per galaxy | 85.5 ms | 90.5 ms |
| 1.4.0 (speed-ups and the new gradient) | 64.4 ms | 68.1 ms |
| 1.4.0 / 1.3.0, median of the per-galaxy ratios (largest) | 0.76 (0.87) | 0.77 (0.85) |
| cost of the new gradient alone, median (largest) | +7.9 % (+12.5 %) | +9.1 % (+13.6 %) |

The last row comes from an earlier session of the same harness that also timed the
commit with the speed-ups but without the new gradient (medians 59.3 and 62.5 ms against
83.8 and 88.7 ms for 1.3.0 in that session).

The speed-ups change no result: in 12 configurations (default, variance map, debug with
aperture photometry, eccentric anomaly, both ISOFIT modes, median integrator, no clipping
with the lazy gradient off, bilinear sampling, LSB lock with regularization, no mask, and
a tight clipping limit that stops 187 rings with code 1 after a first good iteration)
every stored value of every ring equals the 1.3.0 value bit for bit, and with the new
gradient every value except the harmonics does. They are: a direct nearest-pixel mask
lookup in place of an interpolated float copy of the mask rebuilt for every ring; the
arithmetic of `np.var` / `np.std` without their wrapper; geometry errors computed once per
ring instead of on every improving iteration.

One further speed-up was tried and not adopted: solving the five-term ring fit through
its normal equations instead of `numpy.linalg.lstsq` saves another 11 %, but the results
are then no longer identical. Rounding differences are amplified by the iteration; in the
eccentric-anomaly configuration 7 of 528 rings changed stop code.

The timings archived for the technical chapter (`benchmarks/draft_timings`,
`benchmarks/performance`) were not re-run; they describe earlier releases and are now
conservative.

## Independent review

A reviewer who had the code and the diff but none of the results fitted 181 further cases
(9,540 rings) under both versions. Two defects of the branch were found and fixed before
this record was closed: a ring stopping with code 1 after a first good iteration returned
without its geometry errors and without the `grad_harmonic` column, and a NaN in a float
mask was read as a good pixel. Both have regression tests, and the first has its own
configuration in `sga_bare_fit.py`. Benchmark code that converts `a_n` back to raw
amplitudes now uses `grad_harmonic`.

## Limits of the new gradient

- Where the profile is steep the harmonics are now slightly too small: 2.4 % at most up to
  a logarithmic slope of 5, about 5 % at 6, 15 % at 12 (`astep = 0.1`).
- With linear steps that are large against the radius the two rings are far apart (a
  4 px step at sma = 2 px reads rings at 0.67 and 6 px).
- Forced photometry tests only that the harmonic gradient is negative, not that it is
  significant. On a ring of pure noise it stores `NaN` or a large meaningless value. A
  free fit withholds such rings through the `maxgerr` rule.
- A comparison ring is rejected only when it is empty, not when few of its samples survive.
- The errors of `a_n`, `b_n` do not include the uncertainty of the gradient.
- A free fit stores 0.0 for a harmonic it could not measure, forced photometry `NaN`
  (unchanged; the `a_n_err` columns tell a zero from a measurement).
- A multi-band call with a single band is handed to the single-band fitter and uses the
  centred gradient; with two or more bands the one-sided gradient is used. On a de
  Vaucouleurs mock one band gives b4 within 1 % of the planted value and two identical
  bands give it 11 to 16 % high.

## Not done

- Multi-band fits keep the one-sided gradient.
- The three-tool harmonic comparison (`benchmarks/harmonic_scale`) was built on the fact
  that isoster and photutils divided by the same one-sided gradient, and its second part
  rebuilt AutoProf's coefficients with that gradient. Its archives describe isoster before
  1.4.0 and were not re-run. Its raw-amplitude comparison is unaffected: the adapter now
  converts isoster's coefficients back with `grad_harmonic`.
- Published `a4` values from IRAF `ellipse` or photutils carry the one-sided gradient. A
  comparison with them needs either the raw amplitudes or the ratio `grad / grad_harmonic`
  from a `debug=True` fit.
