# Speed review of the single-band fit (2026-12-02, isoster 1.4.1)

Branch `perf/compiled-ring-iteration`, from main at `8d489a2` (1.4.0). Scripts are in
`benchmarks/speed_review/`; every number below was printed by one of them, or by
`benchmarks/harmonic_gradient/sga_bare_fit.py`, `mock_truth.py` and `sga_check.py`, and the
printed files are in `outputs/benchmark_speed_review/`. Machine: Apple M1 Ultra, one
process unless stated.

## Where 1.4.0 spent its time

Script: `profile_bare_fit.py` on the 40 SGA-2020 cutouts of `sga_bare_fit.py` (median side
440 px), bare default fit, no variance map.

- 2,382 ring fits, 8.27 iterations and 11.59 ring reads per ring; 67 ms per galaxy in that run.
- Rings below 10 px are 1,200 of the 2,382 and take 44 % of the time. Each has 64 samples
  and one ring read costs about 71 µs there; the compiled part of the interpolation is
  about 4 µs of it (`step_costs.py`). Rings beyond 100 px (about 1,000 samples) take 18 %.
- Shares from cProfile, which inflates small calls, so a ranking rather than a budget: ring
  read 31 % (SciPy's interpolation call 16 %, its compiled part 9 %), five-term fit 24 %
  (`numpy.linalg.lstsq` 17 %, a separate 5×5 inverse 6 %), Python body of `fit_isophote`
  9 %, sigma clipping 7 %, post-hoc harmonics 7.5 %, one-time spline prefilter 4 %.

So the time went to the fixed cost of many small NumPy and SciPy calls per iteration, not to
arithmetic.

## The change

`numba_kernels.ring_iteration` does the ring read, masking, sigma clipping, five-term fit
and residual scatter of one iteration in a single compiled call. `fit_isophote` uses it when
numba is available, the ring is sampled in polar angle, the in-loop ISOFIT solve is off, the
array the ring is read from and the variance map are native float64 and the mask is boolean or absent. Everything
else keeps the separate functions; so do rings that the mask reduces to a short arc (the
normal equations lose accuracy there), detected through the variance inflation of the five
terms (`variance_inflation.py`: 1 on a full ring, 108 with half a ring, 7.9e3 with 30 %;
limit 1e4, below which the normal equations agree with the SVD solve to better than 1e-10 of
a coefficient's error). Details: `docs/04-architecture.md`, "Compiled ring iteration".

## Run time

`sga_bare_fit.py time`, minimum of 7 runs per galaxy, the two versions timed in turn, twice;
ratios from `timing_ratio.py`.

| | variance map off | variance map on |
|---|---|---|
| 1.4.0, median per galaxy | 65.4 ms | 69.7 ms |
| 1.4.1 | 33.4 ms | 37.3 ms |
| 1.4.1 / 1.4.0, median of the per-galaxy ratios (smallest, largest) | 0.51 (0.42, 0.82) | 0.54 (0.42, 0.63) |

The second pass gave 0.51 (0.43, 0.90) and 0.54 (0.41, 0.61). One iteration's read, clip,
fit and scatter cost 17.0 + 5.6 + 18.5 + 4.3 µs through the separate functions on a 64-sample
ring and 7.0 µs compiled; on a 358-sample ring 36.5 + 6.5 + 32.3 + 7.1 µs against 20.0 µs.
With the SGA campaign settings (debug columns, variance map, 8 processes; indicative only)
the median fit went from 93 to 56 ms per galaxy.

**Without numba there is no gain.** Through 1.4.0 numba came only with the `dev` extra, so a
plain installation (the SGA campaign environment among them) never used any compiled kernel.
1.4.1 makes it a core dependency (user decision, 2026-12-02); an environment where it cannot
be imported runs the 1.4.0 code path.

## How far results move

Results are not bit-identical to 1.4.0 when numba is installed. Three measurements.

**40 cutouts, 12 configurations, 10,921 rings** (`compare_results.py` against a saved
reference of every stored value from 1.4.0): one ring changed stop code and 7 changed
iteration count. The median shift is about 1e-13 of the reported 1-sigma error in every
configuration the routine touches, and 0 in the two it does not touch (eccentric anomaly,
in-loop ISOFIT). 31 rings moved by more than 1 % of an error; 28 of them are the outer rings
of four galaxies in the median-integrator configuration, where one ring ends in an
oscillation between two centres 1.5 px apart and rounding decides which state is kept
(`trace_divergence.py`), and every ring outward of it inherits the difference.

**Control.** The same comparison with the compiled routine switched off and every image
multiplied by 1 + 1e-13 × (a standard normal number): 16 rings changed stop code, 31 changed
iteration count, 97 moved by more than 1 % of an error. The unchanged 1.4.0 algorithm
responds more strongly to a change in the 13th digit of its input than to the change of
routine. The 7 stop-code changes in the eccentric-anomaly configuration that led to the
rejection of the normal equations on 2026-12-02 (harmonic-gradient record) appear in this
control as well, with the solver unchanged: they were this sensitivity, not a defect of the
normal equations.

**200 SGA-2020 galaxies, campaign settings, 13,012 rings** (`sga_check.py`,
`ring_table_shifts.py`), numba on both sides: 2 rings changed stop code, 5 changed iteration
count, 2 rings in one galaxy lost their harmonics (at 1.63 reference radii, relative
gradient error 0.43). Of 11,591 rings converged in both, 7 in 4 galaxies moved by more than
1 % of an error, all beyond 1.16 reference radii with a median relative gradient error of
0.25; the 99.9th percentile of the shift is 3e-5 of the error. No galaxy's model residual
changed beyond the null thresholds in any zone. For scale, 1.4.0 with numba against 1.4.0
without it (the small kernels alone): 5 such rings in 3 galaxies. Without numba the branch
equals 1.4.0 on every compared value of all 13,012 rings.

**Mocks with a known answer** (`mock_truth.py --noise`): the printed output (78 lines) equals that of
1.4.0.

Pre-set acceptance (2026-12-02): unit agreement of the read to 1e-12 and of the fit to
1e-10 (met); 99th percentile of the shift below 1e-3 of the error (met in 11 of 12
configurations; 0.76 in the median-integrator one, for the reason above); every ring above
1 % listed and explained (the lists are in `compare_branch.txt`; the explanation is the
control).

## Tests

`tests/unit/test_compiled_ring_iteration.py` (43 tests): the compiled read against
`map_coordinates` including image edges and NaN pixels; the whole iteration against the
separate functions for both reads, with and without mask and variance map, on rings inside
and partly outside the image; the short-arc hand-back; whole fits with and without the
routine; inputs that must keep the separate functions. Each guarded line was broken once to
see its test fail. Full suite: 1370 passed; with `NUMBA_DISABLE_JIT=1` 1327 passed, 43
skipped. `test_forced_photometry_harmonics.py` asserted that forced photometry reproduces a
free fit's `b4` bit for bit; it now asserts agreement to 1e-9 relative (measured: 3e-13).

## Independent review

A reviewer who had the code and the diff but none of the results above compared the two
code paths on 14,000 random single iterations and 54 whole-fit configurations, and the
branch with the routine switched off against 1.4.0 (bit-identical in 9 configurations). No
defect on the path `fit_image` takes with float64 data. Four edge-case defects were found
and fixed, each with a test that fails without the fix:

- The short-arc test accepted a matrix that is singular to rounding, whose inverse can come
  back with a negative diagonal (a ring of some 700 px clipping one corner of the image).
  The variance inflation must now also be positive.
- A float32 image read bilinearly agreed to 4e-8 relative, not to rounding, because SciPy
  rounds its samples to float32 and the compiled read does not. The routine is now used
  only when the array it reads is float64 (the cubic coefficients always are).
- Direct calls of `fit_isophote` with an interpolation order other than 1 or 3, with a
  variance map of another shape, or with an ellipticity of exactly 1 behaved differently
  from the separate functions. They now go to those functions.
- `rms` was stored as a Python float instead of a NumPy float64.

One test did less than its fixtures suggested (no ring crossed the masked block, the
variance hole or the bright blob); the features are now placed on the ring and the test
asserts that each rule removes samples. Three sentences of the documents were corrected.
After the fixes the 12-configuration comparison and the timing are unchanged.

## Fewer iterations: measured, not adopted

- `minit=6` forces 7 iterations: the test is `i >= minit` with `i` from zero (photutils
  2.3.0: `i >= minit - 1`). Left as it is and documented.
- The iterations are needed, not forced: `minit=1` still takes 6.68 iterations per ring on
  the 40 cutouts (8.18 by default), because the default update changes one geometry parameter
  per iteration (`iteration_experiments.py`, 1.4.1: run time x0.89, 88 of 2,402 stop codes changed).
- Updating all four parameters per iteration (`geometry_update_mode="simultaneous"`,
  damping 0.5) with `minit=1`: 4.53 iterations per ring, run time x0.80, 99 of 2,337 matched
  rings changed stop code.

Accuracy on the round-2 mocks (`benchmarks/outer_regularization/mock_truth.py` with
`all_parameter_update_arms.json`; error of each noisy fit against the default fit of the
noiseless image; median over galaxies of the arm's rms error divided by the default's):

| sample, depth, zone | arm | centre | eps | PA | intensity |
|---|---|---|---|---|---|
| Huang2013 wide, bright (93) | one parameter, `minit=1` | 0.53 | 1.20 | 1.02 | 1.20 |
| | all four, damping 0.5, `minit=1` | 0.80 | 1.01 | 0.85 | 1.04 |
| Huang2013 deep, bright (93) | one parameter, `minit=1` | 0.53 | 1.21 | 1.32 | 1.05 |
| | all four, damping 0.5, `minit=1` | 0.80 | 1.12 | 1.03 | 1.01 |
| S4G wide, bright (298) | one parameter, `minit=1` | 0.71 | 1.00 | 0.99 | 0.99 |
| | all four, damping 0.5, `minit=1` | 0.75 | 0.99 | 0.99 | 0.93 |
| S4G deep, bright (300) | one parameter, `minit=1` | 0.69 | 1.00 | 1.00 | 0.94 |
| | all four, damping 0.5, `minit=1` | 0.72 | 1.00 | 1.00 | 0.93 |
| S4G wide, faint (113) | one parameter, `minit=1` | 0.78 | 0.69 | 0.83 | 0.96 |
| | all four, damping 0.5, `minit=1` | 0.94 | 0.81 | 1.05 | 1.04 |

Reading: ellipticity, position angle and intensity come out within about 20 % of the
default's error in either direction, with no consistent sign across samples. The centre
improves with every arm that iterates less, but these mocks are concentric, which rewards
any rule that moves the centre less, so that column is not evidence. All four parameters
with damping 0.5 and the default `minit` costs time (x1.07 to 1.09 on noiseless mocks) for
no gain. On the noiseless images (`noiseless_update_modes.py`) the arms differ from the
default fit by a median rms of 3e-4 to 5e-4 in ellipticity and 0.02 to 0.05 degrees in
position angle, a tenth to a quarter of the noisy fit's error on bright rings; the mock fits
ran x0.79 to x0.90 of the default time.

Conclusion: a 10 to 20 % saving for no demonstrated accuracy gain and a visible change of
results. The defaults stay; both settings remain available as options.

## Limits and what was not done

- No gain without numba, and none for eccentric-anomaly sampling, in-loop ISOFIT, integer or
  float masks, or bilinear reads of an image that is not native float64. A mask can be
  converted with `mask.astype(bool)`.
- After the change the rest of the fit is what remains: about 33 ms per galaxy, of which the
  spline prefilter is 3.7 ms, and the gradient rings, the harmonic-gradient rings and the
  post-hoc harmonic fits still go through the separate functions (3.34 ring reads per ring).
  Compiling the whole ring loop was not attempted.
- Rejected without a prototype: fewer samples on large rings (it discards signal in the
  outskirts for at most 18 % of the time) and fitting several rings in one batch (each ring
  starts from the previous one).
- Tried on a throwaway copy and not adopted (user decision): calling the compiled SciPy and
  NumPy routines without their Python wrappers. Bit-identical in all 12 configurations and
  x0.88 of the 1.4.0 time, but through private functions of both libraries.
- The fit's sensitivity on unsettled rings (the control above) is a property of the
  iteration, not of this change, and is not addressed here.
- Multi-band fits are unchanged. The timings archived for the technical chapter
  (`benchmarks/draft_timings`, `benchmarks/performance`) were not re-run and are conservative.
