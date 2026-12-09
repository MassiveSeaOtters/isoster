# Speed of the multi-band fit (2026-12-03, isoster 1.5.1)

> The joint / separate ratios below are history of the speed-up steps. The current figure is
> the isoster 1.7.0 re-timing (2026-12-05, [session B quick items](2026-12-05-session-b-quick-items-1-7-0.md), N7):
> 0.59 for g + r and 0.45 for g + r + z.

Branch `multiband-speed`, from main at `c43be26` (1.5.0). Scripts are in
`benchmarks/multiband_speed/` and `benchmarks/multiband_harmonics/`; every number below was
printed by one of them and the printed files are in `outputs/benchmark_multiband_speed/`.
Machine: Apple M1 Ultra, one process for the timings. Each output file starts with the path
of the isoster it used and the numba flag; numba was available in every run. "1.5.0" is an
untouched export of `c43be26`.

This record supersedes the "Run time" section of
[the multi-band harmonics record](2026-12-03-multiband-harmonics.md). Its own open items
(gradients, harmonics, per-band masks, the loose read, the ring that is constant in one
band) were taken up in 1.5.2: [part 2](2026-12-03-multiband-speed-part-2.md).

## Where 1.5.0 spent its time

Script: `step_times.py 40 g,r` (40 SGA-2020 demo cutouts, median side 297 px, variance
maps, default settings, fastest of three passes). File: `step_times_1_5_0_gr.txt`.

A joint g + r fit of the 40 galaxies took 5.00 s: 2,395 rings, 17,422 iterations, 24,513
ring reads. With timers (5.22 s):

| Step | Seconds | Share | Calls | Per call |
|---|---:|---:|---:|---:|
| Ring reads, all callers | 1.48 | 28.4 % | 24,513 | 60 µs |
| of which the three compiled reads and the coordinates | 0.32 | 6.1 % | | |
| of which the mask read (a SciPy call) | 0.25 | 4.7 % | | 10 µs |
| Sigma clipping | 0.62 | 11.9 % | 21,492 | 29 µs |
| Joint fit of the five-term model | 0.76 | 14.5 % | 17,434 | 43 µs |
| Model of the joint fit | 0.23 | 4.4 % | 17,221 | 13 µs |
| Pooled gradient, with its ring reads | 0.35 | 6.7 % | 2,878 | 122 µs |
| Geometry errors | 0.11 | 2.1 % | 15,254 | 7 µs |
| Harmonic gradient, with its reads and clipping | 0.42 | 7.9 % | 2,029 | 204 µs |
| Harmonics | 0.21 | 4.1 % | 2,003 | 106 µs |
| Cubic-spline coefficients, once per galaxy | 0.24 | 4.6 % | 40 | 6.0 ms |

The arithmetic was not the cost. A ring has a few hundred samples, and each step paid the
fixed price of several NumPy or SciPy calls: a ring read cost 60 µs of which 13 µs were the
compiled reads. The output row of a ring (per-band scatter, errors, about thirty dictionary
entries) and its geometry errors were rebuilt at each of the 15,254 iterations that
improved on the previous ones, although only the last one of each of the 2,395 rings is
reported. The single-band fit has done its read, clipping, fit and scatter in one compiled
call since 1.4.1, which is why a joint fit of two bands took 1.9 times as long as two
single-band fits while needing 37 % of their iterations.

## The change

Three changes, in two commits.

**Commit `2ac3075`, results unchanged bit for bit.**

- `numba_kernels_mb.read_ring_stack`: the read of all bands, the variance read, the mask
  lookup and the bad-sample rule in one compiled call. It uses the arithmetic of the
  separate kernels term for term and returns the same arrays. `_sample_along_ellipse` uses
  it under shared validity when all bands have the same mask (or none), so the gradient
  rings, the harmonic-gradient rings and forced photometry use it too. Per-band masks,
  loose validity and a missing numba keep the separate calls.
- `_best_iteration_row`: `fit_isophote_mb` keeps the inputs of the best iteration and
  builds its output row and geometry errors once, when the ring ends.

**Commit `25fc41c`, results equal to rounding.**

- `numba_kernels_mb.joint_ring_iteration`: one compiled call per iteration that reads the
  ring (through `read_ring_stack`, so the samples are the same), clips each band and keeps
  the common samples, solves the joint fit of `B` intercepts and four shared terms, and
  returns the residual scatter and the weighted scatter of the convergence test. It is used
  for the joint solve with co-fitted intercepts under shared validity and one mask for all
  bands, in amplitude or geometry-step form, with polar-angle or eccentric-anomaly
  sampling, with or without variance maps. Reference mode, loose validity, harmonics fitted
  in the loop (`simultaneous_in_loop`), decoupled intercepts, per-band masks, a singular or
  non-finite fit and a missing numba keep the separate functions.
- 1.5.0 already solved the normal equations of this fit (`numpy.linalg.solve` on
  `A^T W A`), so the compiled call changes the order of the sums and not the method. No
  conditioning guard of the single-band kind is needed.

Details: `docs/04-architecture.md`, "Compiled multi-band iteration".

Rejected: compiling the whole ring loop (a second implementation of 1,300 lines of rules);
faster NumPy for the clipping and the fit (each step still pays the call overhead);
fewer iterations (changes results); threads over bands (rings are too small); compiling the
harmonics step (4 % of 1.5.0, left for later).

## Run time

Script: `timing_joint_vs_separate.py`, 40 SGA galaxies, variance maps on, default settings,
fastest of three runs per galaxy, one process. The two versions were timed back to back.
Files: `timing_1_5_0_*.txt`, `timing_commit1_*.txt`, `timing_commit2_*.txt`.

| | joint fit, median | separate single-band fits, median | joint / separate |
|---|---:|---:|---:|
| g + r, 1.5.0 | 115.4 ms | 61.7 ms | 1.89 |
| g + r, first commit | 81.7 ms | 61.7 ms | 1.34 |
| g + r, 1.5.1 | 46.7 ms | 63.0 ms | 0.76 |
| g + r + z, 1.5.0 | 137.4 ms | 88.5 ms | 1.56 |
| g + r + z, first commit | 99.0 ms | 89.0 ms | 1.12 |
| g + r + z, 1.5.1 | 57.3 ms | 87.5 ms | 0.65 |

(The 1.5.0 rows are the run next to 1.5.1; the run next to the first commit gave 116.7 and
136.5 ms. The record of 1.5.0 has 113.5 and 136.3 ms.) Iteration counts are unchanged:
17,422 for g + r, 17,338 for g + r + z. One joint iteration, everything included, costs
117 µs for g + r (283 µs in 1.5.0) against 57 µs for one single-band iteration.

Where 1.5.1 spends its 2.07 s (`step_times_1_5_1_gr.txt`): compiled iterations 0.42 s
(24 µs each), cubic-spline coefficients 0.24 s, harmonic gradient 0.26 s, pooled gradient
0.26 s, harmonics 0.21 s, output rows 0.14 s (2,401 of them), other ring reads 0.23 s.

## Results: the first commit

`sga_check_mb.py fit`, then `compare_rings.py` against the 1.5.0 table
(`outputs/benchmark_multiband_harmonics/sga_branch_nvalid_rings.csv`): the 96 SGA galaxies
with g, r and z cutouts, joint fit, 5,875 rings. All 84 scalar columns are identical on
every ring (`sga_commit1_exact.txt`). The mock tables of `mock_truth_mb.py`, with and
without noise, are identical to those printed with 1.5.0.

## Results: the compiled iteration against a control

A change that reorders sums moves results at the level of rounding, and the fit amplifies
rounding on rings that have not settled. The yardstick is a control: 1.5.0 itself on images
multiplied pixel by pixel by `1 + 1e-13 u`, `u` uniform in [-1, 1] (`sga_control.py`,
`mock_rings.py`), compared with 1.5.0 on the original images. Four realizations for the
three-band SGA sample, one for g + r, three for the mocks. `compare_rings.py` prints, for
every value that has an error column, the shift in units of that error.

**SGA, g + r + z, 96 galaxies, 5,875 rings, 95,953 values with an error.**
Files: `sga_commit2_against_control.txt`, `sga_control_1_5_0_seed*_compare.txt`.

| | 1.5.1 against 1.5.0 | four controls |
|---|---:|---:|
| rings whose stop code changes | 0 | 0, 0, 0, 0 |
| rings whose sample count changes | 0 | 0, 0, 0, 0 |
| rings whose iteration count changes | 1 | 0, 0, 1, 0 |
| median shift, in errors | 4.6e-14 | 1.6e-12 each |
| 99th percentile | 1.1e-10 | 2.1e-10 to 4.5e-10 |
| largest | 3.9e-4 | 1.4e-4 to 2.3e-3 |
| shifts above 1e-6 errors | 33 | 41 to 43 |
| shifts above 1e-3 errors | 0 | 0, 0, 2, 2 |

The ring whose iteration count changes is the same ring in 1.5.1 and in the control that
has one (PGC1657430, sma 27.6 px: 13 iterations become 17 and 19). It cycles between
states and converges on a later pass; its results move by 7e-11 of an error in 1.5.1.

**SGA, g + r, 96 galaxies, 5,807 rings.** File: `sga_gr_commit2_against_control.txt`.
No stop code or sample count changes; 3 rings change their iteration count in 1.5.1 and 3
in the control; largest shift 4.1e-5 of an error (control 1.1e-4).

**Mocks with noise: 120 two-band Sersic mocks, 5,760 rings, no variance map.**
(`n` = 1, 2, 4, ellipticity 0.3 and 0.6, planted `b4` = 0.02, 20 noise seeds each.)
Files: `mock_commit2_compare.txt`, `mock_control_1_5_0_seed*_compare.txt`.

| | 1.5.1 against 1.5.0 | three controls |
|---|---:|---:|
| rings whose stop code or iteration count changes | 0 | 0, 0, 0 |
| rings whose sample count changes | 2 | 2, 3, 3 |
| shifts above 1e-6 errors | 355 | 454, 387, 411 |
| shifts above 1e-3 errors | 34 | 57, 51, 44 |
| shifts above 0.1 errors | 13 | 16, 16, 15 |
| shifts above 1 error | 5 | 8, 8, 5 |
| largest shift, in errors | 4.7 | 5.8, 5.6, 3.7 |

These mocks are far more sensitive to rounding than the SGA fits: without a variance map a
sample that sits on the clipping limit is kept or dropped by the last digit, and the ring
then moves by up to a few errors. 1.5.1 moves fewer values than each control. One line of
the printed noisy table of `mock_truth_mb.py` changes for this reason (`n` = 4,
ellipticity 0.3, slopes 3 to 5: 36 rings become 35 in band g and one more ring-band stores
no harmonics); the noiseless table is identical as printed, and all mocks stay inside the
acceptance of the 1.5.0 record (`mock_truth_commit2.txt`, `mock_truth_commit2_noise.txt`).

## Tests

`tests/multiband/test_speed_mb.py`, 64 tests.

- The compiled read returns the arrays of the separate calls, bit for bit: cubic and
  bilinear, with and without a mask and variance maps, polar angle and eccentric anomaly,
  rings that cross a mask, NaN pixels, unusable variances and the image edge. It is used
  only with one shared mask.
- A fit is identical with and without the compiled read; the output row is built once
  per ring and carries the geometry of the iteration with the smallest harmonic (on a noisy
  mock where that is not the last iteration on several rings).
- The compiled iteration against the separate functions on single rings: the same samples
  before and after clipping, coefficients within 1e-8 of their error, both scatters within
  1e-10, for three weightings (equal, geometry steps, unequal weights with a band that has
  no gradient); clipping on heavy-tailed noise, where asymmetric limits, later passes and
  the every-band rule each change the kept set; a ring with 7 samples is not fitted.
- A whole fit with and without the compiled iteration in nine settings: same stop codes,
  iteration and sample counts, values within 1e-6 of their error.
- Reference mode, loose validity, harmonics fitted in the loop, decoupled intercepts and
  per-band masks never call it; a singular compiled fit gives the result of the separate
  functions; two corners of a failed gradient.

Each of 40 deliberate one-line breakages was applied in turn (37 of mine, 3 taken from the
review); 39 make a test fail (`tests_fail_when_broken.txt`). The remaining one has no effect
on any result: a NaN band factor makes the compiled call raise and the separate functions
take over.

Full suite: 1,456 passed. With `NUMBA_DISABLE_JIT=1`: 1,352 passed and 104 skipped (the
tests that need a compiled path).

## Independent review

A reviewer that had not seen the development compared 1.5.0 and the branch on its own
synthetic two-, three- and five-band images (masks, NaN and infinite pixels, bad variances,
bands of very different flux, a galaxy at the image corner, a saturated core) and found no
wrong result.

- Without numba: 131 settings, 6,381 rings, 435,074 values, none differs from 1.5.0.
- First commit alone, with numba: 155 settings, 7,605 rings, 505,047 values, none differs.
- Branch, with numba, the 59 settings that do not use the compiled iteration (per-band
  masks, float32 and big-endian masks, loose validity, reference mode, in-loop harmonics,
  decoupled intercepts, forced photometry, one band, the LSB lock): identical.
- Branch, with numba, 96 settings that use it: 92 move by at most 1.3e-9 of a column's error
  (its controls: 2e-9 to 7e-8) with no change of stop code or of the iteration and sample
  counts. The others are scenes where 1.5.0 itself is not stable under a 1e-13 change of
  the image and moves as much or more: a galaxy at the corner of the image without variance
  maps (25 changed counts and up to 51 errors; six controls: 15 to 21 and up to 20 errors),
  and the saturated core below.
- The compiled read against the separate calls on 12,000 random rings: no difference. The
  compiled iteration on the same rings: the same samples everywhere.
- Both early returns of a ring (stop codes 1 and 3) were reached, on 77 and 6 rows.
- Of 16 breakages of its own, 15 were caught by the multi-band tests.

Handled after the review:

- Two tests were weaker than their names: the clipping test passed with the two limits
  interchanged or a single pass, and no test of the new file checked that the row built at
  the end of a ring is that of the best iteration. Both were rewritten or added, and an
  infinite variance was added to the read test.
- The comparison helper of the fit tests looked for `a3_g_err` where the column is
  `a3_err_g`, so harmonics were compared with the relative tolerance. Fixed.
- The docstring of `joint_ring_iteration` said "about 1e-12 of the reported errors". That
  holds without variance maps (largest 9e-13 over 1,500 rings); with variance maps and
  bands whose flux scales are 1 : 37 : 0.004 the median is 1.1e-11 and the largest 1.7e-9.
  It also raises `LinAlgError` on a non-finite matrix, not only on a singular one (the fit
  falls back in both cases). Both corrected.

**A ring that is constant in one band.** The compiled clipping sums a band's samples in
order; NumPy sums them pairwise. On a ring whose samples in one band differ only by
rounding (a noise-free plateau such as a saturated core) the two means differ in the last
digit, the clipping limits with them, and different samples are dropped: on the reviewer's
constant images 141 of 1,200 rings keep a different number of samples. In a whole fit with
a flat-topped band, one ring at 2.6 px changes its sample count from 63 to 64 and its
intensity by 11 of its errors, and the control moves that ring by the same 11 errors. So
the statement "equal to rounding" does not hold on a noise-free plateau, in 1.5.0 or in
1.5.1; such a ring carries no usable scatter in either. Not changed.

Not covered by the review: real data (it is covered above), and a NaN ellipse centre.

## Limits and what was not done

- The harmonics step, the two gradients and the output row are still separate NumPy code;
  together they are about half of a 1.5.1 joint fit.
- Per-band masks and loose validity do not use the compiled paths.
- The cubic-spline coefficients (11 % of a 1.5.1 joint fit) are computed once per band, as
  in single-band.
- SGA was run in `independent` harmonic mode only; the other modes are covered by the unit
  tests and the review.
- A ring that is constant to rounding in one band can keep different samples than in
  1.5.0 (see the review).
- Without numba, results are those of 1.5.0 bit for bit; the run time without numba was
  not measured.
