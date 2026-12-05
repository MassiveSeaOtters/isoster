# Speed of the multi-band fit, part 2 (2026-12-03, isoster 1.5.2)

> The run times of the joint and separate fits were re-measured on isoster 1.7.0
> (2026-12-05, [session B quick items](2026-12-05-session-b-quick-items-1-7-0.md), N7), which supersedes the "Run time"
> table below as the current figure: joint / separate 0.59 for g + r and 0.45 for
> g + r + z; both fits about a quarter slower than in 1.5.2, timed side by side.

Branch `multiband-speed-2`, from main at `a255321` (1.5.1). It takes up the items the
[first speed record](2026-12-03-multiband-speed.md) left open: the gradients and the
harmonics step, per-band masks and loose validity, and the ring that is constant in one
band. Scripts are in `benchmarks/multiband_speed/` and `benchmarks/multiband_harmonics/`;
every number below was printed by one of them and the printed files are in
`outputs/benchmark_multiband_speed2/`. Machine: Apple M1 Ultra, one process for the
timings. "1.5.1" and "1.5.0" are untouched exports of `a255321` and `c43be26`; each output
file starts with the path of the isoster it used. numba was available in every run.

## What changed

**Commit `66b81f8`, results identical to 1.5.1 with one mask for all bands.**

- **Sums in NumPy's order.** `numba_kernels_mb._pairwise_sum` adds numbers the way
  `numpy.add.reduce` does (in turn below 8 numbers, eight running sums combined in pairs up
  to 128, halves beyond). A compiled mean or scatter then equals `np.mean` or `np.std` to
  the last bit, not just to rounding.
- **Exact clipping.** The compiled iteration clips with those sums (`_clip_ring`), so its
  limits and its samples are those of the separate functions on every ring, including a
  ring that is constant to rounding in one band, where 1.5.1 could keep other samples.
- **Gradient rings.** `ring_statistics` reads a ring, optionally clips it, and returns each
  band's mean and the variance of that mean, bit for bit the numbers of the separate calls.
  `compute_joint_gradient` (unclipped rings) and `compute_harmonic_gradient_mb` (clipped
  rings) use it under shared validity with the mean. The median, loose validity and a
  missing numba keep the separate calls.
- **Per-band masks.** Under shared validity a sample is dropped when any band's mask flags
  it, so the compiled routines now receive the distinct mask arrays
  (`sampling_mb.compiled_read_arguments`) and per-band masks use every compiled path.
  A fit with per-band masks therefore goes through the compiled iteration for the first
  time. It gives, bit for bit, the fit of the union of the masks passed as one shared mask,
  and it agrees with the 1.5.1 fit of the same per-band masks to rounding only, exactly as
  shared-mask fits have agreed with 1.5.0 since 1.5.1 (first record, control section).

**Commit `9b6ff20`.**

- **Harmonics, equal to rounding.** `harmonic_deviations` fits the higher-order harmonics
  of all bands and orders of a ring in one compiled call (`independent` mode, one sample
  set for all bands). It solves the three-term normal equations. With a variance map the
  separate function (`compute_deviations`) does the same; without one it uses an SVD-based
  solve, so a fit whose variance inflation is not below `MAX_VARIANCE_INFLATION` (1e4, the
  single-band limit) is left to it. The harmonics do not feed back into the fit, so their
  rounding differences are not amplified.
- **Loose validity, identical.** `read_ring_stack_loose` reads a ring and flags each band's
  usable samples in one compiled call; the per-band clipping and the jagged joint fit are
  unchanged.
- **A last bit.** Without a variance map the variance of a ring mean is `std**2 / n`, and
  NumPy squares a scalar with the C library's `pow`. A compiled `std * std` differed from it
  in the last bit on 5 of 5,760 mock rings (`grad_error`), found by the mock comparison
  below. `ring_statistics` now returns the scatter and the caller squares it.

Rejected or left: a compiled iteration for loose validity (per-band sample sets, band
dropping and the count normalization would need a second kernel of the size of the first;
the read was the cheap, exact part); rewriting the pooling of the per-band gradients in
plain Python (a few per cent, and the order of the sums would change for 8 bands or more);
the output row (dictionary building, 8 % of a 1.5.2 fit).

## Run time

Script: `timing_joint_vs_separate.py`, 40 SGA galaxies, variance maps on, default settings,
fastest of three runs per galaxy, one process, the two versions timed back to back.
Files: `timing_1_5_1_*.txt`, `timing_final_*.txt`.

| | joint fit, median | separate single-band fits, median | joint / separate |
|---|---:|---:|---:|
| g + r, 1.5.1 | 46.8 ms | 61.2 ms | 0.78 |
| g + r, 1.5.2 | 37.0 ms | 62.8 ms | 0.59 |
| g + r + z, 1.5.1 | 57.0 ms | 89.4 ms | 0.64 |
| g + r + z, 1.5.2 | 42.2 ms | 89.2 ms | 0.49 |

After the first commit alone the joint fits took 41.3 and 48.4 ms (`timing_step1_*.txt`).
An earlier version of this record added "1.5.1 in that run: 46.0 and 56.1 ms"; no kept
file prints those two numbers (pre-drafting review, 2026-12-03, item N7), so they are
withdrawn.

Other settings, the 40 g + r fits together (`step_times.py 40 g,r <setting>`, without
timers; files `step_times_1_5_1_gr_*.txt`, `step_times_final_gr_*.txt`):

| | 1.5.1 | 1.5.2 |
|---|---:|---:|
| default | 2.05 s | 1.67 s |
| one mask array per band | 4.77 s | 1.67 s |
| `loose_validity=True` | 5.55 s | 4.80 s |

(The 1.5.1 default was written 2.03 s here before 2026-12-04; the file prints "joint fits
without timers 2.052 s".)

Where 1.5.2 spends the 1.67 s of the default fits (`step_times_final_gr_default.txt`):
compiled iterations 0.43 s, cubic-spline coefficients 0.24 s, pooled gradient 0.19 s (of
which the compiled ring means are about half), output rows 0.13 s, harmonic gradient
0.08 s, harmonics 0.05 s (0.21 s in 1.5.1); the rest is the Python of the ring loop.

## Results

`sga_check_mb.py fit` on the 96 SGA galaxies with g, r, z cutouts (5,875 rings, 84 scalar
columns), compared with `compare_rings.py`.

| Comparison | Result | File |
|---|---|---|
| first commit against 1.5.1 | identical in every column | `sga_step1_against_1_5_1.txt` |
| 1.5.2 against 1.5.1 | the 24 harmonic columns differ, largest shift 3.4e-13 of an error; the other 60 columns identical | `sga_final_against_1_5_1.txt` |
| 1.5.2 with one mask copy per band against 1.5.2 with a shared mask | identical (against 1.5.1 with per-band masks: to rounding, see above) | `sga_per_band_masks_against_shared.txt` |
| 1.5.2 against 1.5.1, both with `loose_validity=True` | identical | `sga_loose_against_1_5_1.txt` |

Mocks with noise (`mock_rings.py`: 120 two-band Sersic mocks, 5,760 rings, no variance
map, so the harmonics take the branch that used the SVD-based solve):

- against 1.5.1 (`mock_final_against_1_5_1.txt`): the 16 harmonic columns differ, largest
  shift 1.1e-12 of an error; every other column identical, including the sample counts.
- against 1.5.0 (`mock_final_against_1_5_0.txt`): the differences are those of 1.5.1
  (2 rings with another sample count, 5 values above one error), which the controls of the
  first record cover.

No control run was needed for this part: the only values that move are harmonics, which no
later step of the fit reads.

## Tests

`tests/multiband/test_speed_mb.py` now has 100 tests (64 in 1.5.1). New or changed:

- The compiled sum equals `numpy.add.reduce` to the last bit for every length from 1 to 299
  and several longer ones, also from a slice; mean and variance equal `np.mean`, `np.var`.
- Clipping on 40 rings whose first band is constant to rounding: the compiled iteration
  keeps the samples of the separate functions.
- `ring_statistics` against `_ring_statistic_and_variance` by equality: cubic and bilinear,
  with and without variance maps, unclipped, one pass and three asymmetric passes, two
  different per-band masks; an empty ring. The gradients call it with the mean and not
  with the median.
- Per-band masks (different masks, one band without a mask) through the compiled read:
  the arrays of the separate calls. A fit with the compiled read and ring means against a
  fit with the separate calls, compiled iteration off in both: identical, with one mask and
  with per-band masks.
- `harmonic_deviations` against `compute_deviations` within 1e-9 of the error, with and
  without variance maps, three orders, a zero gradient; a 3-degree arc and a ring of 3
  samples are handed back. Whole fits with and without it: only harmonics differ.
- The loose read against the separate calls by equality (shared, per-band, partly missing
  and no masks; cubic and bilinear; with and without variance maps), and a loose-validity
  fit with and without it.
- Two tests of `test_harmonic_gradient_mb.py` recorded the iterations through the separate
  read and clipping, which the compiled iteration no longer calls; they now record through
  the compiled call as well.

- After the review: masks the compiled routines cannot take (read-only, float32,
  non-contiguous) fall back and agree; a harmonic fit flagged by the compiled call is redone
  by the separate function; the ring means of the gradient without variance maps by
  equality over 6,000 rings, some of which have a square that differs in the last bit; the
  bit-for-bit fit comparison also without variance maps and with asymmetric clipping.

`benchmarks/multiband_speed/break_tests.py` (now in the repository) applies 63 deliberate
one-line breakages of the 1.5.1 and 1.5.2 code in turn, seven of them taken from the
review; 62 make a test fail (`tests_fail_when_broken.txt`). The remaining one has no
effect on any result (a NaN band factor makes the compiled iteration raise and the separate
functions take over).

Full suite: 1,492 passed. With `NUMBA_DISABLE_JIT=1`: 1,359 passed and 133 skipped.

## Independent review

A reviewer that had not seen the development compared 1.5.1 and the branch on its own
synthetic images (15 scenes of two, three and five bands: noise, stars, per-band masks, NaN
pixels, bad variances, flux scales of 1 : 1e3 : 1e-4, a saturated core, a galaxy at the
image corner, a noise-free plateau) in 51 settings.

What held:

- Compiled sums against NumPy on 3,635 arrays up to a million numbers: identical (apart
  from the sign of a sum of eight or more negative zeros).
- Clipping against the separate function on 60,000 rings, 33,729 of them with dropped
  samples (1 to 5 bands, up to 5 passes, asymmetric limits, constant bands, ties): no
  difference. Ring means: 28,800 cases, none. Per-band-mask read and loose read: 5,760
  rings each, none.
- Whole fits with the compiled iteration switched off in both versions, so that only this
  branch's changes are compared: 765 fits, 34,097 rings, 2.7 million values, no difference
  outside the harmonic columns. Without numba: identical to 1.5.1 and 1.5.0, harmonics
  included.
- Harmonics against 1.5.1 in whole fits, in units of their error: with variance maps median
  4.8e-13, 99th percentile 6.4e-11, largest 8.2e-10 (374,056 values); without, 1.3e-13,
  5.6e-12 and 7.8e-11 (88,628 values).
- In the released configuration (compiled iteration on) 652 of the 765 fits equal 1.5.1
  outside the harmonic columns. The others are the 105 fits with per-band masks (next
  item) and 8 fits on the two scenes with a band that is constant to rounding, where 1.5.1
  could keep other samples.

Findings, and what was done:

- **A crash (fixed).** A read-only float64 mask next to a writable one, or next to a band
  without a mask under loose validity, raised a numba typing error; 1.5.1 fitted these
  inputs. The compiled routines index a tuple of masks, which must be arrays of one numba
  type, and a read-only array is another type. Such masks now use the separate calls
  (`_is_plain_float_mask`), with a test.
- **Per-band masks are not bit-identical to 1.5.1 (the claim was too strong; corrected
  above).** They now use the compiled iteration, which agrees to rounding. On ordinary
  scenes the reviewer measured 1e-13 to 1e-8 relative; on rings that are not settled the
  fit amplifies rounding as it does for shared masks (a galaxy at the image corner: one ring
  with 181 instead of 168 samples and harmonics off by 7 errors). A mask list gave bit for
  bit the fit of the union mask passed as one shared mask (51 fits, 164,090 values), and
  with the compiled iteration off the per-band fits equal 1.5.1.
- **A band that is constant to rounding, without a variance map.** Its harmonics move by
  up to 13 of their (meaningless) errors: both versions fit rounding noise there, with
  another solver. Stated in the docstring of `harmonic_deviations`; not changed.
- **No conditioning guard for the harmonics with a variance map.** As in the separate
  function, which also solves the normal equations there. Against it the reviewer measured
  up to 3e-8 of the error on arcs of 8 samples with variances spread over six decades.
- **Six of its 27 breakages passed all tests.** Tests were added for each (see Tests) and
  the breakages are in the breakage script.
- Two comments and one docstring corrected.

Not covered by the review: real data (covered above), images larger than 200 px, the
timing statements.

## Limits and what was not done

- The iteration under loose validity is still separate NumPy code; only its ring read is
  compiled (5.55 to 4.80 s for the 40 fits). Superseded for 1.5.3 by
  [the third speed record](2026-12-03-multiband-speed-part-3.md): the whole iteration is
  one compiled call, and so are the gradient rings and the harmonics under loose validity.
- The harmonics of the `shared` and `simultaneous_*` modes, and of jagged samples, use the
  separate functions (jagged samples: compiled since 1.5.3, third speed record).
- A mask that is read-only, not float64 after conversion, or not contiguous uses the
  separate calls (boolean and integer masks are converted and are not affected).
- With the median the two gradients use the separate calls.
- The output row and the Python of the ring loop are unchanged; with the cubic-spline
  coefficients they are about half of a 1.5.2 joint fit.
- Bit-for-bit agreement with NumPy's sums was checked on this machine (NumPy 2.3.5, Apple
  silicon). A NumPy build that adds in another order would turn "identical" into "equal to
  rounding"; `test_pairwise_sum_is_numpy_sum_to_the_last_bit` would fail there.
