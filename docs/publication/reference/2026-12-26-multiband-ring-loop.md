# Second review of the compiled ring loop, and the same loop for multi-band (2026-12-26, after isoster 1.7.0)

> Released as isoster 1.8.0 on 2026-12-26. The text below was written before the release and calls
> this code "after 1.7.0" or by its branch.

Branch `perf/tuned-ring-kernels`, on top of the [compiled ring loop](2026-12-26-compiled-ring-loop.md)
("the commit before" below, `f18c147`). The package version is still 1.7.0 and nothing is
released. **No number quoted in the paper has been re-measured with this code.**

Machine: Apple M1 Max. Scripts: `outputs/benchmark_ring_loop/multiband/`.

## What the review of the single-band code found

Three independent reviewers read and tested the commit before: the compiled loop, the compiled
routines, and the science results against 1.7.0. None found a change of accuracy on realistic
data. In fits of the 40 SGA-2020 cutouts and of mocks the differences from 1.7.0, apart from the
two intended corrections, are those that rounding makes in 1.7.0 itself. What they did find, each
confirmed and corrected with a test:

| Defect | When it happens | In 1.7.0? |
|---|---|---|
| A change in one file with compiled code left older compiled code running from numba's cache | in a source checkout, after an edit, a `git pull` or a change of branch; not after installing a release | single-band no; multi-band had the same weakness |
| The fit stopped with `OverflowError` | gradients below about 1e-154 (an image scaled by 1e-160) | no |
| Pixels outside the image were read | a direct call with a position angle that is not a number, or a negative radius | no |
| The intensity error stopped the fit or was not a number | variance maps above about 1e160 or below 1e-150 | no |
| `compute_deviations` stopped with `ZeroDivisionError` | a direct call with a zero variance | no |
| A pixel outside the image was read | images one pixel wide or high | yes |

Only the first can happen in ordinary work, and there it matters: a benchmark or a test run after a
change of the code could have measured the code before it. `isoster/_numba_cache.py` now ties every
compiled routine to all files with compiled code.

With these corrections the single-band results are those of the commit before to the last bit
(26 sets of options, 24,804 rings of the 40 cutouts).

Two statements in the documents were wrong and are corrected: the harmonic errors with a variance map are
0.72 to 0.85 of the actual scatter on rings of 5.7 to 7.6 px (the user guide said 0.87 to 0.94),
and the geometry errors are too small on those rings as well (`hmc.py`, 400 noise draws, three
kinds of noise).

## The multi-band loop

The iteration loop of a default multi-band ring now runs in one compiled call
(`multiband/ring_loop_mb.py`; design and scope in `docs/04-architecture.md`, "Compiled multi-band
loop"). The compiled read, clipping and joint solve were written anew as well: a shorter read for
rings clear of the image edge, sums in one pass, and a direct inverse of the small matrix.
Every other kind of fit keeps the Python loop, and gains from the faster routines only.

Processor time per fit, median over 12 SGA-2020 galaxies (240 to 270 px, 57 or 58 rings), minimum of five
fits, the versions in turn, twice. The laptop was in use (load 5 to 6), so these are **rough
ratios, not a benchmark**:

| Bands | Variance maps | 1.7.0 | the commit before | now | now / before |
|---|---|---|---|---|---|
| g, r | no | 33.3, 35.4 ms | 31.7, 33.0 ms | 12.2, 12.3 ms | 0.39, 0.37 |
| g, r | yes | 35.5, 36.4 ms | 33.4, 34.6 ms | 12.2, 11.8 ms | 0.36, 0.34 |
| g, r, z | no | 38.5, 39.7 ms | 36.5, 37.3 ms | 15.1, 15.0 ms | 0.42, 0.40 |
| g, r, z | yes | 41.8, 41.8 ms | 38.1, 39.3 ms | 14.9, 14.4 ms | 0.39, 0.37 |

## How far the multi-band results move

- **Real galaxies**: 12 galaxies in g, r, z, two update modes, with and without variance maps,
  2757 rings: the same stop code and iteration count on every ring; no value moves by more than 1.1e-3
  of its error. All 2711 rings given to the compiled loop were finished by it (`real.py`).
- **Options**: 35 sets of options on four mock galaxies with masks and bad pixels, with and
  without variance maps, 12,623 rings: the same stop codes and iteration counts; the largest shift is
  1e-10 of an error (`dump.py`).
- **Hard cases**: 150 random mocks with heavy noise, large masks and random options, 4463 rings:
  43 rings in 9 fits end differently. The commit before, given images altered by 1e-13 or 1e-15 of
  their value, differs from itself on 64 and 40 rings in 8 and 9 fits, mostly the same ones (`hard.py`,
  `first.py`). These are rings that never settle.
- **Compiled loop against Python loop**: 500 such fits, 12,871 rings given to the loop (2141 handed back): equal to the last bit,
  except the last digit of a gradient or centre error in 7 fits.

## Tests

`tests/multiband/test_ring_loop_mb.py` compares the two loops ring by ring: 27 sets of options with
and without variance maps, 2, 5 and 9 bands, noisy galaxies with large masks that reach every stop
code, the pooled gradient on 1600 random rings, a singular solve, and every digit in two processes.
Sixteen single lines of the loop were broken in copies (`brk.py`); the tests noticed all sixteen.
`tests/unit/test_numba_cache.py` covers the cache. Suite: 2376 passed and 2 skipped with numba, 1919
passed and 459 skipped without.

## Independent review of the multi-band loop

A fourth reviewer compared the loops on about 275 random mocks of their own (1 to 12 bands, 16,286
rings) and on 21,661 single rings at image edges with every array index checked, and the new code
with the commit before on 120 mocks. They found no error that changes results. Single-precision
stacks passed directly to `prepare_sampling_stack` lost digits (corrected), and rings crossing the image
edge were missing from the tests (added).

## Digits that depended on what ran first

Found in the last check: a routine that may reorder sums is optimized differently when a helper it
uses was compiled earlier. With a helper shared between single-band and multi-band, the last
digits of a single-band fit depended on whether a multi-band fit had run before it, and rings that never
settle made that visible (52 of 5018 rings ended differently). Multi-band now has its own copy, and
helpers used only inside other routines are no longer cached on their own; a test compares the two orders.
What is left, at most 7e-12 of a value on four sets of options: the errors and harmonics can differ in
their last digits when a single-band median or eccentric-anomaly fit, or `warmup_numba`, was the first
thing run after an installation. One installation gives the same digits in every later run.

## Not done

- An accurate timing on a quiet machine, and the paper's timings.
- Loose validity, the median, the reference-band mode and regularized fits keep the Python loop.
- Correcting the harmonic errors, and the geometry errors of the smallest rings.
