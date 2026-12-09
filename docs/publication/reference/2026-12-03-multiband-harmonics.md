# Multi-band harmonics (2026-12-03, isoster 1.5.0)

> Mock numbers re-run on isoster 1.7.0 (2026-12-05, [session B quick items](2026-12-05-session-b-quick-items-1-7-0.md), N9):
> with noise, 10 to 47 judged ring-bands per mock store zeros (8 to 47 below); on the
> noiseless grid only `shared` mode with two effective radii moved (up to 1.0 % below
> slope 3 and 3.1 % for slopes 3 to 5), through the 1.7.0 noise normalization.

Branch `fix/multiband-harmonic-gradient`, from main at `dce5a17` (1.4.1). Scripts are in
`benchmarks/multiband_harmonics/`; every number below was printed by one of them, or by the
measurement described under "Before", and the printed files are in
`outputs/benchmark_multiband_harmonics/`. Machine: Apple M1 Ultra. numba was available in
every run (each output file starts with the path of the isoster it used and the numba flag).

Data: two-band Sersic mocks with one planted harmonic of 0.02 (band r = 0.5 x band g, or a
second effective radius), and the 96 SGA-2020 demo galaxies that have g, r and z cutouts,
fitted jointly with variance maps and default settings (5,875 rings). The 2,001-galaxy
benchmark sample has r-band cutouts only.

## Three problems, measured on 1.4.1

Measured by wrapping the released fitter from outside (file names start with `before_`):
each time the fitter stored harmonics, the wrapper also measured them on the reported
ellipse, with the one-sided and with a centred gradient.

1. **One-sided gradient.** The harmonics of each band were divided by the slope between
   `sma` and the next ring outward.
   - Noiseless mocks: stored b4 / truth is 1.04 to 1.19 where the logarithmic slope is below
     3, 1.17 to 1.29 for slopes 3 to 5 and 1.28 to 1.72 above 5.
   - SGA: the ratio of the centred to the one-sided gradient, which is the factor by which
     the stored harmonics were too large, has a median of 0.98 to 0.99 inside 0.1 reference
     radii, 1.12 to 1.13 between 0.1 and 0.5, 1.19 to 1.21 between 0.5 and 1 and 1.20 to
     1.23 beyond, the same in g, r and z.
2. **Harmonics of the last iteration.** The reported geometry and intensities are those of
   the best iteration; the harmonics were measured on the samples of the last one.
   - Never different on noiseless mocks. On SGA the two ellipses differ on 721 of the 5,272
     rings with harmonics (13.7 %), among them 20 of the 23 rings that reached the
     iteration limit. The centres differ by 0.06 px at the median and 2.5 px at the 90th
     percentile.
   - On those rings the stored harmonic differs from the one measured on the reported
     ellipse by 0.21 to 0.30 of its error at the median, by more than one error on 19 to
     23 % of them and by more than three on 2 to 3 %.
   - Where the two ellipses are the same, the wrapper reproduces the stored value exactly on
     100 % of the rings.
3. **No rule for unmeasured gradients.**
   - 282 of the 5,272 rings (5.3 %, in 47 galaxies) carry harmonics although the pooled
     gradient fails the fit's own test. 271 of them are below 5 px: inward rings, which skip
     the test. 18.1 % of them have `|(a4, b4)|` above 0.1, against 4.6 % of the others.
   - On a further 540 (g), 337 (r) and 287 (z) rings the pooled gradient passes and the
     band's own gradient fails the same test. The z cases sit in the outskirts (median
     1.24 reference radii) and have a median `|(a4, b4)|` of 0.114, with 59 % above 0.1,
     against 0.013 and 3 % where both pass.

## The change

- `compute_harmonic_gradient_mb`: per band, the centred difference between the rings at
  `sma / (1 + r)` and `sma * (1 + r)` on the reported ellipse, read in the validity mode of
  the fit and clipped like the fitted ring. It normalizes the harmonics and nothing else.
  Debug column `grad_harmonic_<b>`.
- The loop keeps the samples, coefficients and covariance of the best iteration; the
  harmonics are measured once, after the loop. Six near-identical call blocks became one.
- Harmonics are stored only for stop codes 0 and 2 with the pooled gradient within
  `maxgerr`. In `independent` mode a band whose own gradient fails the test stores zeros.
  A band without a usable centred gradient stores zeros in every mode.
- Multi-band forced photometry uses the same function instead of `np.gradient` over the
  template rows.
- `shared` scales its columns with the centred gradient, and the plot-time normalization of
  `shared` and `simultaneous_*` reads `grad_harmonic_<b>`.

Rejected: the single-band function called once per band (ignores the shared and loose
validity rules); the centred gradient for the geometry steps as well (changes the fit);
the slope from neighbouring rings (other ellipses, and the outer ring does not exist yet
during the fit); a fresh ring read after the loop (an extra read, and a new solve for the
shared modes); reporting the last iteration's geometry; NaN instead of zero (single-band
uses zero, and NaN already means a dropped band); a switch back to the old behaviour.

## Mocks with a known answer

Script: `mock_truth_mb.py` (file `mock_truth_branch.txt`). Acceptance fixed beforehand, the
single-band limits: within 1 % below a logarithmic slope of 3 and 2 % for slopes 3 to 5, on
rings with stop code 0, semi-minor axis at least 12 px and a step of at most 10 % of sma.

| Sersic n | slope below 3 | slope 3 to 5 |
|---|---|---|
| 1 | 0.34 % | 1.16 % |
| 2 | 0.51 % | 2.39 % |
| 4 | 0.87 % | 0.99 % |

Largest deviation over both bands, the four planted modes and both ellipticities, default
settings. `shared` mode, two effective radii and the lazy gradient switched off give the
same numbers to 0.03 %. Smaller steps do better (`astep = 0.05`: 0.22 % and 0.65 % at
most), a linear 2 px step stays within 0.27 %, and `astep = 0.2` (reported, not judged) is
within 2.9 % below slope 3. The n = 2 mocks miss the 2 % limit at slopes 3 to 5 by 0.4 %:
16 of the 66 mock settings. Single-band 1.4.0 misses it by the same amount on the same
profile. No judged ring lost its harmonics on the noiseless grid.

With noise (`mock_truth_branch_noise.txt`, 20 seeds, sigma = I_e / 50 per pixel), the
median of stored b4 / truth below slope 3 is 0.986 to 1.014 over the six mocks and both
bands; with 1.4.1 it was 1.08 to 1.13 (`before_mocks_noisy.txt`, same noise level). Between
8 and 47 judged ring-bands per mock (20 fits each) store zeros through the rule (9 to 47
when re-run on 1.5.3 for the pre-drafting review of 2026-12-03).

## SGA-2020, 96 galaxies in g, r, z

Script: `sga_check_mb.py` (`sga_compare.txt`).

- **Nothing else moved.** The 46 other stored columns (geometry, intensities, errors, stop
  codes, iteration counts, gradients) are identical on all 5,875 rings.
- **The new values are the predicted ones.** Every stored harmonic of the branch equals,
  bit for bit, the value the wrapper computed on 1.4.1 from the reported ellipse and a
  centred gradient (`sga_arithmetic_check.txt`).
- **Rings that lost their harmonics.** g: 823 of 5,272 (282 by the pooled rule, 540 by the
  band's own gradient, 1 without a usable centred gradient); r: 619 (282, 337, 0); z: 571
  (282, 287, 2). None gained harmonics.
- **Rings that keep them.** `|(a4, b4)|` after / before, median: 1.00 to 1.01 inside 0.1
  reference radii, 0.89 to 0.90 between 0.1 and 0.5, 0.83 to 0.84 between 0.5 and 1, and
  0.85 to 0.95 beyond.
- **Independent cross-check.** Single-band forced photometry of each band on the
  multi-band ellipses measures the same harmonics with the single-band code. The
  multi-band value differed from it by more than one error on 8.8 to 8.9 % of the
  measurements with 1.4.1 and on 1.6 to 1.8 % with the branch; the median difference went
  from 0.06 to 0.09 of an error to 0.000. What remains is the sample selection: a
  multi-band ring drops a sample that is invalid in any band.
- **2-D model drawn with harmonics.** Median `|residual| / sigma` per zone and band
  changes by 2 % at most. Counting galaxies beyond the null thresholds (4.3, 3.2,
  0.8 %): in the middle zone 8, 3 and 16 galaxies (g, r, z) improve and 0, 3 and 1 get
  worse; in the outer zone 5, 6, 9 improve and 1, 5, 0 get worse; in the inner zone 0, 1,
  0 improve and 2, 6, 3 get worse. The inner losses are rings below 2 px that no longer
  carry harmonics.

## Run time

Superseded for 1.5.1 by [the speed record](2026-12-03-multiband-speed.md): a joint fit is
now faster than separate fits (0.76 for two bands, 0.65 for three).

Script: `timing_joint_vs_separate.py`, 40 SGA galaxies (median side 297 px), variance maps
on, default settings, fastest of three runs, one process.

| | joint fit, median | separate single-band fits, median | joint / separate |
|---|---:|---:|---:|
| g + r, 1.4.1 | 103.9 ms | 62.3 ms | 1.69 |
| g + r, 1.5.0 | 113.5 ms | 62.9 ms | 1.82 |
| g + r + z, 1.5.0 | 136.3 ms | 85.6 ms | 1.55 |

The change costs 9 % of a two-band joint fit (two more ring reads on each ring that keeps
harmonics). A joint fit is slower than fitting its bands one after the other: it needs
17,422 iterations for g + r against 47,232 for the two separate fits, but one multi-band
iteration costs 278 µs and one single-band iteration 57 µs, because only the single-band
iteration was compiled in 1.4.1.

## Tests

`tests/multiband/test_harmonic_gradient_mb.py`, 22 tests (11 before the review, 11 added for
its findings). Each of sixteen ways of breaking the change makes at least one of them fail
(`tests_fail_when_broken.txt`). The first eight: each of eight ways of breaking
the change (one-sided gradient, a non-negative gradient accepted, samples of the last
iteration, no pooled rule, no per-band rule, per-band rule in every mode, another gradient
in forced photometry, the debug column missing from the common list). The five added after
the review: a gradient written for a dropped band, an empty band not marked in forced
photometry, linear steps ignored, the median ignored, gradient rings not clipped, the stop code left
out of the rule, a band without a gradient not set to zero, the sample count taken from
the last iteration. Three existing tests were updated: two normalized
`shared` harmonics by `grad_<b>` and now use `grad_harmonic_<b>`; one counted four call
sites of the harmonic step and there is now one. Full suite: 1,392 passed.

## Independent review

A reviewer that had not seen the development ran about 190 fits over the non-default
settings (all four harmonic modes, loose validity, reference mode, decoupled intercepts,
median, linear steps, eccentric anomaly, both regularizations, the LSB lock, forced
photometry, FITS and ASDF round trips), compared 84 configurations column by column with
1.4.1, and tried 24 one-line breakages against the tests. It found no wrong harmonic. In
3,684 fitted rings the samples, coefficients and covariance handed to the harmonic step were
those of the best iteration, and every non-harmonic column was identical to 1.4.1 in all 84
configurations. Handled:

- `grad_harmonic_<b>` was finite on a band dropped at that ring (loose validity). Now NaN.
- Forced photometry under loose validity wrote zeros over the NaN marker of a band without
  samples (already so in 1.4.1). Now NaN.
- Eleven tests added for branches the first eleven did not reach.

Two side effects of measuring on the best iteration, both under loose validity: a band
dropped in the best iteration but present in the last one used to store harmonics next to a
NaN intensity and now stores NaN. The SGA results are identical before and after these
fixes.

**Sample count (user decision, 2026-12-03).** `n_valid_<b>` was written from the last
iteration while the rest of the row is the best iteration's. On the 96 SGA galaxies, under
the default shared validity where it should equal `ndata`, it differed on 988 of 5,779
rings (493 with stop code 0, 480 with -1, 15 with 2; median difference 3 samples, largest
214). It is now the count of the best iteration: 0 rings differ, and no other column
changed (`sga_n_valid_check.txt`).

## Limits and what was not done

- The error of `a_n`, `b_n` still does not include the uncertainty of the gradient.
- Forced photometry tests only that the gradient is negative, as in single-band.
- `shared` mode does not apply the per-band test: one coefficient is fitted for all bands,
  and a band with a weak gradient gets little weight in it.
- `simultaneous_*` still store one raw amplitude for all bands (experimental, unchanged).
- SGA was run in `independent` mode only; `shared` is covered by the mocks and unit tests.
- The multi-band iteration was not compiled in 1.5.0; see the run-time table. Done in 1.5.1.
