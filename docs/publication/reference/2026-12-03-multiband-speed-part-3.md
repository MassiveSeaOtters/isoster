# Speed of the multi-band fit, part 3: loose validity (2026-12-03, isoster 1.5.3)

Branch `multiband-loose-speed`, from main at `0c3066d` (1.5.2). It takes up the one item
the [second speed record](2026-12-03-multiband-speed-part-2.md) left open: the iteration
under `loose_validity=True`, where each band keeps its own good samples. Scripts are in
`benchmarks/multiband_speed/` and `benchmarks/multiband_harmonics/`; every number below
was printed by one of them, and the printed files are in
`outputs/benchmark_multiband_loose/`. Machine: Apple M1 Ultra, one process for the
timings. "1.5.2" is an untouched export of `0c3066d`; each output file starts with the
path and version of the isoster it used (the branch exports were labelled
`1.5.3.dev1` to `.dev3`, one per commit, so that no two runs could be mixed up). numba was
available in every run.

This record supersedes the loose-validity items of the second record's "Limits".

## Where the time went (1.5.2)

The 40 g + r SGA fits took 4.80 s with loose validity against 1.67 s with the default
setting (second record). Wall-clock checkpoints in the loose branch of
`fit_isophote_mb` (`block_timing_1_5_2_gr.txt`; 5.09 s with the checkpoints, 17,370
iterations):

| Block of one iteration | Seconds |
|---|---:|
| Ring read (the whole sampler call) | 0.737 |
| Each band's sigma clipping | 0.522 |
| Sample counts and the band-drop test | 0.128 |
| Joint fit function | 0.914 |
| Coefficients widened to all bands | 0.056 |
| Covariance widened to all bands | 0.098 |
| Scatter: setup | 0.019 |
| Scatter: each band's model, residuals and weights | 0.395 |
| Scatter: rms | 0.196 |
| Scatter: weighted scatter of the convergence test | 0.131 |
| Pooled gradient, when it is recomputed | 0.343 |
| After the loop: harmonic gradient and harmonics | 0.580 |

The part that the earlier step timing could not attribute is Python in the loop: above all the residual scatter (each band's model with four sines and cosines, two
concatenations, a standard deviation and a weighted sum), the widening and the band-drop
test. Inside the sampler, 0.337 s went into the samples that are good in every band,
which the fit does not read under loose validity.

A scratch kernel doing a whole iteration in one compiled call, run on the 17,382
recorded iterations of those fits (`prototype_kernel_gr.txt`), kept the clipped samples
of the separate code on every iteration, gave coefficients within 1.59e-12 of their
errors and took 0.525 s with the per-band lists built, for the work of the read, clipping,
count, joint-fit, widening and scatter rows of the table above.

## What changed

**Commit `2eb81bf`, results identical to 1.5.2.**

- `numba_kernels_mb.loose_ring_samples` reads a ring and clips each band on its own
  samples in one call. The clipping is the exact compiled clipping of 1.5.2
  (`_clip_ring`), called with one band at a time, so no band's clipping removes another
  band's sample. The samples are those of the separate calls bit for bit.
  `fit_isophote_mb` uses it under loose validity in every solve mode.
- `ring_statistics_loose` gives each band's mean on its own samples, and the variance of
  that mean, for the pooled gradient and the harmonic gradient; bit for bit the numbers
  of the separate calls.
- `sampling_mb.compiled_loose_read_arguments` builds the arguments of these routines (one
  mask and one flag per band), also used by the sampler's compiled loose read.

**Commit `211b77b`, equal to rounding.**

- `joint_ring_iteration_loose` adds the band-drop test, the joint solve over the kept
  bands (each with its own samples, band weights, the `per_band_count` normalization and
  the geometry-step factors), the coefficients and covariance written back at the places
  of all bands (NaN and zero for a dropped band) and both scatters. The solve has the
  normal equations of `fit_first_and_second_harmonics_joint_loose` with its sums in
  another order.
- It is used where the shared-validity compiled iteration is: joint solve, co-fitted
  intercepts, any harmonic mode except `simultaneous_in_loop`. Stop codes are decided in
  Python from the counts and kept-band flags it returns; a singular fit falls back to the
  separate functions. The output row evaluates each band's model once per ring.

**Commit `f4bcc82`, harmonics equal to rounding.**

- The compiled harmonics of 1.5.2 (`harmonic_deviations`) now also fit per-band sample
  sets, one call per band. Fits it flags (a short arc without a variance map, three
  samples or fewer) and a singular fit go to `compute_deviations` as before.

Rejected: one kernel for both validity settings (it would reorder the default path's
sums and move its results); three compiled pieces with Python between them (the Python
between them was most of the cost); vectorising with NumPy (the cost is the fixed
overhead of each call on small arrays); a solve identical to the last bit (the separate
code multiplies matrices in a numerics library whose summation order depends on its
build); dropping the unused samples from the sampler (it is no longer on this path, and
those samples are a public field).

## Run time

Script: `step_times.py 40 <bands> <setting>`, the 40 SGA galaxies of the earlier
records, variance maps on, fastest of three passes without timers, one process, 1.5.2 and
the final code (`1.5.3.dev3`, the code of the branch head) run back to back. Files:
`step_times_1_5_2_*.txt`, `step_times_final_*.txt`; the shared-validity pairs were run a
second time in the opposite order (`*_repeat.txt`).

| 40 fits | 1.5.2 | 1.5.3 |
|---|---:|---:|
| g + r, `loose_validity=True` | 4.810 s | 1.936 s |
| g + r + z, `loose_validity=True` | 6.038 s | 2.399 s |
| g + r, default | 1.616 s; repeat 1.611 s | 1.630 s; repeat 1.625 s |
| g + r, one mask copy per band | 1.608 s; repeat 1.634 s | 1.679 s; repeat 1.648 s |

The 40 g + r fits with loose validity now take 1.936 s against 1.630 s with the default
setting; in 1.5.2 they took 4.810 s against 1.616 s. The shared-validity
settings run the same code as in 1.5.2 apart from the conversion of the compiled ring
means, which now loops over the bands' own counts; the default fits were 14 ms slower in
both pairs, and the per-band-mask fits moved by as much between two runs of 1.5.2.

Where the 1.936 s of the g + r loose-validity fits go (`step_times_final_gr_loose_validity.txt`,
with 1.5.2 from `step_times_1_5_2_gr_loose_validity.txt`):

| Step | 1.5.2 | 1.5.3 |
|---|---:|---:|
| Iterations: read, clipping, band-drop test, joint fit, scatters | ring reads 1.042 s, clipping 0.582 s, joint fit 0.890 s, and the Python between them | one compiled call, 0.508 s (29.2 us per iteration) |
| Pooled gradient, with its ring reads | 0.296 s | 0.208 s |
| Harmonic gradient, with its ring reads and clipping | 0.340 s | 0.087 s |
| Harmonics | 0.208 s | 0.064 s |
| Output row | 0.100 s | 0.152 s (now evaluates each band's model once per ring) |
| Cubic-spline coefficients, once per galaxy | 0.234 s | 0.238 s |

## Results

`sga_check_mb.py fit` on the 96 SGA galaxies with g, r, z cutouts (5,875 rings), and
`mock_rings.py` with `MOCK_LOOSE=1` (120 three-band Sersic mocks, 5,760 rings: stars
masked at different places in each band, band i masked beyond 150 px except a wedge so
that it is dropped on the outer rings, variance maps on half the mocks,
`per_band_count` on a quarter). The SGA masks are the same in all bands (checked on 10
galaxies), so on SGA loose validity matters through each band's clipping alone: 2,327
of the 5,875 rings keep different counts per band, and no band is dropped. The mocks
drop band i on outer rings and keep different counts per band on about 20 of 48 rings
per mock (two mocks checked).

| Comparison | Result | File |
|---|---|---|
| a fresh run of the 1.5.2 export against the stored 1.5.2 table (`benchmark_multiband_speed2/sga_final_loose`), SGA, loose | identical in every column | `sga_1_5_2_loose_rerun_against_stored.txt` |
| commit 1 against 1.5.2, SGA, loose | identical in every column | `sga_step1_against_1_5_2.txt` |
| commit 1 against 1.5.2, mocks, loose | identical in every column | `mock_step1_against_1_5_2.txt` |
| commit 3 against commit 2, SGA, loose | only the 24 harmonic columns differ, largest shift 3.44e-13 of an error | `sga_step3_against_step2.txt` |
| commit 3 against commit 2, mocks, loose | only the 24 harmonic columns differ, largest shift 1.91e-12 of an error | `mock_step3_against_step2.txt` |
| final against 1.5.2, SGA, default setting | identical in every column | `sga_default_final_against_1_5_2.txt` |
| final against 1.5.2, SGA, one mask copy per band | identical in every column | `sga_per_band_masks_final_against_1_5_2.txt` |
| final against 1.5.2, mocks, default setting | identical in every column | `mock_default_final_against_1_5_2.txt` |

The final code against 1.5.2 under loose validity, judged against four controls (1.5.2
on images multiplied pixel by pixel by 1 + 1e-13 u, seeds 0 to 3;
`final_against_1_5_2_summary.txt`). Shifts are in units of each value's error.

| | stop codes changed | iteration counts changed | sample counts changed | median shift | largest shift | shifts above 1 error |
|---|---:|---:|---:|---:|---:|---:|
| SGA, final | 0 | 1 | 0 | 3.86e-14 | 1.71e-03 | 0 |
| SGA, controls | 0 | 1 in each | 0 | 1.57e-12 to 1.62e-12 | 5.26e-04 to 1.90e-03 | 0 |
| mocks, final | 0 | 0 | 0 | 9.25e-14 | 8.33e-03 | 0 |
| mocks, controls | 1 in two of four | 1 in two of four | 0 | 2.44e-12 to 2.52e-12 | 4.97e-03 to 2.63e+00 | 2 in two of four |

The ring whose iteration count changes on SGA is the same in the final code and in all
four controls (2MASXJ12504800+4231220 at sma 48.9: 16 iterations in 1.5.2, 12 in the
final code and in three controls, 18 in the fourth; `sga_step2_niter_rings.txt`). On
the mocks the final code moves less than two of the controls do.

The control script fitted with loose validity: its tables keep different counts per band
on the same 2,327 rings as the loose reference, against none for the default setting
(`control_script_loose_check.txt`). Its first printed line now states the setting.

## Tests

`tests/multiband/test_speed_mb.py` now has 170 tests (100 in 1.5.2). New:

- The compiled loose samples against the sampler and `_per_band_sigma_clip_loose` by
  equality: cubic and bilinear, with and without variance maps, eccentric anomaly on and
  off, one mask, two different masks, one band without a mask, no mask; no clipping, one
  pass, three asymmetric passes; heavy-tailed noise so that the clipping decides; a ring
  partly off the image and a ring on which one band has no sample. Also on 40 rings whose
  first band is constant to rounding.
- The loose ring means against `_ring_statistic_and_variance` by equality (clipped and
  unclipped, an empty band, an empty ring), and the unclipped means of the pooled
  gradient without variance maps over 3,000 rings, some of them with a square that
  differs in the last bit.
- Whole loose-validity fits with and without the compiled samples and ring means (the
  compiled iteration off in both): identical in 16 settings, among them a band dropped on
  the outer rings while two others still fit them, rings left by all but one band,
  `per_band_count`, reference mode, `simultaneous_in_loop` and decoupled intercepts.
- The compiled loose iteration against the separate functions, ring by ring, with three
  bands, band weights, `per_band_count` on and off and geometry-step factors with a NaN
  entry: kept bands identical, coefficients and covariance within 1e-9 of their errors.
- Whole fits with it against the separate functions in 13 settings: identical stop codes,
  iteration and sample counts, values within 1e-6 of their errors; it is called on every
  iteration; reference mode, `simultaneous_in_loop` and decoupled intercepts never call
  it; a singular fit falls back; a band without a gradient and a pooled gradient that is
  not finite.
- The compiled harmonics of per-band sample sets: whole fits with and without them, with
  and without variance maps, including a band that keeps a third of each ring with
  variances spread over four decades: only the harmonics differ, within 1e-7 of their
  errors; short arcs, tiny rings, dropped and empty bands go to the separate function or
  are skipped.

`benchmarks/multiband_speed/break_tests.py` now applies 87 deliberate one-line
breakages (24 new, of the loose-validity code), run in an export of the branch
(`tests_fail_when_broken.txt`): 86 make a test fail. The remaining one is that of 1.5.2,
with no effect on any result (a NaN band factor makes the compiled call raise and the
separate functions take over).

Full suite: 1,562 passed. With `NUMBA_DISABLE_JIT=1`: 1,359 passed and 203 skipped.

## Independent review

A reviewer that had not seen the development worked on frozen exports of the branch and
of 1.5.2, with its own synthetic scenes (2 to 5 bands, different per-band masks, NaN
pixels, a dead column, zero, negative and infinite variances, heavy-tailed noise, a band
constant to rounding, a masked annulus, rings off the image, flux scales from 1e-6 to
3e4, both reads, eccentric anomaly on and off, 0 to 8 clipping passes with asymmetric
limits).

What held, as its scripts printed:

- Compiled samples and ring means against the separate calls: 1,600 rings, 4,800 band
  rings, 217,242 clipped samples, no difference; edge geometries (sma 0.3 to 200,
  ellipticity up to 0.999, five bands): 4,800 band rings, no difference.
- The compiled iteration against the separate functions on 960 rings (792 solved, 35
  with a dropped band, 11 with fewer than two bands, 157 singular in both): never a
  different set of kept bands, decision to fit or singularity.
- Whole fits against 1.5.2: 39 + 15 loose-validity cases with no change of stop code,
  iteration or sample count, largest shift 1.54e-09 of an error; on 60 random scenes in
  three settings (180 cases, 7,319 rows) a median largest shift of 1.05e-10 of an error
  against 3.15e-09 for the 1e-13 control.
- Shared validity (18 cases), and loose and shared validity without numba (39 and 18
  cases): identical to 1.5.2.
- A read-only mask next to writable ones: the compiled iteration is not used and only the
  harmonics differ, by at most 4.82e-12 of an error. The compiled harmonics of per-band
  sample sets: at most 5.31e-06 of an error, on a 0.02-rad arc of 4 samples with a
  variance map.

Findings, and what was done:

- **Agreement depends on the conditioning of the solve.** With four bands at flux scales
  from 1e-6 to 3e4 and geometry-step factors that do not follow those scales, the two
  solves of the same normal equations differed by up to 0.0158 of an error (condition
  number 2.87e+22), and with random factors spanning e^+-20 by 1.526 of an error
  (condition number 5.196e+28); with factors that follow the flux scales, as real gradients
  do, 1.32e-09. Neither solve is the more accurate one there, and no whole fit came near
  it. Stated in the docstring of `joint_ring_iteration_loose`; not changed.
- **The minimum-sample test counts the samples of dropped bands** (inherited from the
  separate code and reproduced by the kernel). Such a ring reaches the solve, which is
  singular and falls back to the separate functions, as in 1.5.2. Not changed: it would
  change results.
- **Tests.** The whole-fit tests compare the branch's two paths, not the branch with
  1.5.2 (the SGA, mock and no-numba comparisons above do that); a test helper read an
  explicit lower clipping limit of 0 as "not set" (fixed).

## Limits and what was not done

- The compiled loose iteration covers the default solve only; reference mode, decoupled
  intercepts and `simultaneous_in_loop` under loose validity keep the separate solve
  (with the compiled samples and ring means).
- The harmonics of the `shared` and `simultaneous_*` modes keep the separate functions.
- Masks that are read-only, not float64 after conversion, or not contiguous use the
  separate calls, as in 1.5.2.
- The output row, the rescale of geometry steps and the geometry update are Python, as on
  every path.
- A ring whose kept bands together have fewer samples than the fit has parameters reaches
  the solve, because the minimum-sample test counts the samples of dropped bands (as in
  1.5.2); the singular solve falls back to the separate functions.
