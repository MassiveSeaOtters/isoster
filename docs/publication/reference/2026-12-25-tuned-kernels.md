# Tuned compiled routines, and whether C++ would help (2026-12-25, after isoster 1.7.0)

> Released as part of isoster 1.8.0 on 2026-12-26.

Branch `perf/tuned-ring-kernels`, from main at `b96f53b`. The package version is still 1.7.0 and
nothing is released. **No number quoted in the paper has been re-measured with this code**: the
archived timings describe 1.7.0 as released.

Machine: Apple M1 Max, macOS, Python 3.12.7, numba 0.63.1, NumPy 2.3.5; one process, one thread. It is not
the machine of the archived timings (M1 Ultra), so compare ratios, not milliseconds. Data: the 40
SGA-2020 cutouts of `benchmarks/harmonic_gradient/sga_bare_fit.py` (median side 440 px). Printed
files are in `outputs/benchmark_tuned_kernels/`, except those of the exploration in the next two
sections, whose scripts were scratch work and were not kept. Those numbers were taken while
another job used about five cores.

## Where 1.7.0 spent its time

Share of the default fit, exclusive times, no variance map: compiled ring iteration 18 %; Python
body of `fit_isophote` 15 %; harmonic fits of orders 3 and 4 12 %; spline filter of the image
12 %; reading the gradient rings through NumPy and SciPy 23 %; intensity error 7 %. On a mock of
4000 px the spline filter is about 70 % of the fit.

## Would C++ help?

Every ring read and harmonic fit of the 40 fits (20,997 iterations, 8,451 gradient rings, 4,678
harmonic fits) was recorded and replayed as pure arithmetic in both languages:

| | numba | C++ (clang, -O3) |
|---|---|---|
| same algorithm | 417 ms | 375 ms |
| tuned algorithm | 106 ms | 76 ms |

The gain is in the algorithm, not in the language: C++ would save a further 0.75 ms of a 44 ms
fit. Threads do not help inside a fit, because each ring starts from the one before and one ring
is too short to share (four threads: no typical gain up to 1,700 samples). Galaxies in separate
processes already scale (3.1 times faster with four).

## The change

`docs/04-architecture.md`, "Compiled ring iteration" and "Compiled spline filter". In short: angle
tables kept per ring size, no edge handling for rings clear of the edge, small matrices inverted
in place, loops the compiler can vectorize; and compiled routines for the gradient rings, for the
harmonic fit of one order and for the spline filter (the last one also in multi-band fits).

## Run time

`sga_bare_fit.py time` (minimum of 7 runs per galaxy), the versions in turn, twice; ratios from
`timing_ratio.py`:

| | variance map off | variance map on |
|---|---|---|
| 1.7.0, median per galaxy | 39.4, 40.4 ms | 44.7, 46.8 ms |
| branch | 20.0, 21.0 ms | 25.1, 24.7 ms |
| branch / 1.7.0, median of the per-galaxy ratios (smallest, largest) | 0.51 (0.48, 0.59), 0.52 (0.46, 0.62) | 0.55 (0.50, 0.62), 0.55 (0.49, 0.62) |

Mock galaxies (`large_image_times.py`), free fit and five rings of fixed geometry:

| image | free fit, 1.7.0 | branch | fixed rings, 1.7.0 | branch |
|---|---|---|---|---|
| 1000 px | 69.2 ms | 28.2 ms | 17.7 ms | 6.4 ms |
| 2000 px | 149.5 ms | 68.4 ms | 70.6 ms | 31.9 ms |
| 4000 px | 521.8 ms | 214.0 ms | 376.2 ms | 150.8 ms |

## How far results move

**Without numba, not at all**: every stored value of the 11,756 rings of the 12 configurations of
`sga_bare_fit.py` equals 1.7.0's bit for bit (`compare_nojit.txt`).

**With numba, to rounding**, except where the fit itself is unstable. The control is unchanged
1.7.0 on images multiplied by 1 + amplitude x (a standard normal number)
(`compare_results.py ... control`):

| | stop code changed | iteration count changed | rings moved by more than 1 % of an error |
|---|---|---|---|
| branch against 1.7.0 | 25 | 67 | 215 |
| control, 1e-13, seed 1 | 27 | 52 | 247 |
| control, 1e-13, seed 2 | 33 | 62 | 242 |
| control, 1e-15, seed 3 | 30 | 57 | 233 |

(The last column also counts the rings whose stop code changed.) The median shift is at most
2e-13 of the reported error in every configuration. The moved rings are the same
in the branch and in the controls: in the branch, all of them are in one galaxy (the first, from
its ring at 19 to 21 px outward, where the fit runs to 50 iterations), apart from 31 rings of
four galaxies in the median-integrator configuration. Such rings depend on the last digit of the
image in any version; this change does not cure that and does not make it worse.

## Tests

`tests/unit/test_tuned_ring_kernels.py`, 121 tests: each routine against the NumPy and SciPy code,
and whole fits in 14 configurations with all of them on and off. Fifteen guarded lines were
broken one at a time in a copy; each break made a test fail. Suite (`unit`, `integration`,
`validation`, `multiband`): 2125 passed, 2 skipped; with `NUMBA_DISABLE_JIT=1` 1807 passed, 320
skipped.

Two defects of the first draft were found by tests and fixed before the commit:

- The compiler setting that allows sums to be reordered also cancelled `np.isfinite`, which numba
  writes as `x - x == 0`, so a NaN passed for a usable value. The kernels now compare with
  infinity (`_is_finite`), and a test sends NaN and both infinities through every read.
- The harmonic fit took contiguous arrays only, so the same samples gave another last digit when
  they were a row of a multi-band stack. Strided arrays are now copied.

## Limits and what was not done

- Multi-band fits gain only the faster spline filter; their run time was not measured.
- Eccentric-anomaly sampling and in-loop ISOFIT keep the separate ring read; they gain the spline
  filter and, where it applies, the harmonic fit. Their run time was not measured.
- The spline filter runs on one thread. Four C++ threads took 38 ms at 4000 px against 125 ms on one.
- Compiling the whole ring loop was not attempted here; [it was the day after](2026-12-26-compiled-ring-loop.md). Adding up the measured parts gives an upper
  limit of about 5 times the speed of 1.7.0 with numba and 6 with C++, before any bookkeeping.
- No independent review of the code was made. A second reading by its author after the first
  commit (`de8cb15`) found that `warmup_numba()`, which benchmarks call before timing, still used an old argument list and raised a TypeError; no test called it. Fixed,
  with a test. No fit was affected.
- Benchmarks that count ring reads were adapted (`draft_timings`, `lazy_gradient`,
  `profile_bare_fit.py`); the count at 100 px is still 579 (410 iterations, 169 gradient rings).
