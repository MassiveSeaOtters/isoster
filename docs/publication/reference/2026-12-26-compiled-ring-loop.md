# Compiled ring loop, and two errors fixed (2026-12-26, after isoster 1.7.0)

> Released as isoster 1.8.0 on 2026-12-26. The text below was written before the release and calls
> this code "after 1.7.0" or by its branch.

Branch `perf/tuned-ring-kernels`, on top of the [tuned compiled routines](2026-12-25-tuned-kernels.md)
("the branch before" below). The package version is still 1.7.0 and nothing is released. **No
number quoted in the paper has been re-measured with this code.**

Machine: Apple M1 Max. Data: the 40 SGA-2020 cutouts of
`benchmarks/harmonic_gradient/sga_bare_fit.py`. Scripts: `outputs/benchmark_ring_loop/`.

## Two errors fixed

**`fix_pa=True` did not hold the position angle.** A step to a negative ellipticity reflects the
ellipse and turns its PA by 90°, and the code did so without looking at `fix_pa`, in single-band
and multi-band fits. The turned rings had stop code 0 and no warning. With `fix_pa=True` on 12 of
the cutouts, 89 of 715 rings in 5 galaxies were turned (45 rings in one of them); now none is. The
ellipticity stops at 0 instead, which is the best allowed shape there, and the ring converges with
its centre still fitted. Fits with a free PA do not change.

**The central regularization measured the change of the PA over a full turn.** An ellipse is the
same after half a turn, so 179° against 1° is a change of 2°, not 178°. The option is off by
default. At its default strength the error did no measurable harm in full fits; at ten times that
strength and a noise of 1 it raised the PA scatter from 0.0013 to 0.0231 rad.

## One limitation documented

The errors of the higher harmonics (`a3_err` and the like) treat the samples of a ring as
independent, which they are not. Over 220 noise draws without a variance map the reported error
was 0.50 to 0.66 of the actual scatter at 5.7 to 7.6 px and mostly 0.73 to 0.87 at 8.7 to 53 px
(`harm_mc.py`). The values are not affected. The user guide says so now ("The harmonic errors are
too small"); correcting the columns is left for a study of its own.

## Three steps made faster

- **The whole loop of a ring runs in one compiled call** (`isoster/ring_loop.py`). Design,
  scope and pitfalls: `docs/04-architecture.md`, "Compiled ring loop". Of 2573 rings, 26 were
  handed back to the Python loop.
- **Masked holes are filled by a search that visits only the holes.** It picks the same pixels
  as SciPy's search of the whole image, ties included.
- **`intens_err_with_geometry` for the mean** is summed over the pixels a ring touches.

Processor time per galaxy, minimum of five runs, the three versions in turn, twice. The
laptop was in use (load 4 to 7), so these are **rough ratios, not a benchmark**:

| | variance map off | variance map on |
|---|---|---|
| 1.7.0, median | 40.5, 38.5 ms | 45.3, 44.8 ms |
| the branch before | 20.5, 20.4 ms | 24.2, 23.8 ms |
| now | 9.7, 9.7 ms | 11.8, 12.0 ms |
| now / the branch before, median ratio | 0.47, 0.47 | 0.52, 0.52 |
| now / 1.7.0, median ratio | 0.24, 0.25 | 0.28, 0.28 |

## How far results move

Against the branch before, on 25 sets of options and up to 40 galaxies each (`dump.py`,
`cmp.py`), without `fix_pa`: the same stop codes and iteration counts on every ring.
`intens_err_with_geometry` moves by at most 1e-9 of its value (below 1e-10 in all but two of the
sets, `maxit=8` and no clipping), its fixed-geometry debug column by 1e-12, and the errors of
the centre, the ellipticity and the gradient by one unit in the last place in two or three sets.
No other value changes. Multi-band fits do not change at all (`mbcmp.py`: mock galaxies in two
bands, eight sets of options with and without variance maps, 3264 rings), apart from the
`fix_pa` correction, which none of these mocks triggers.

Without numba, nine sets of options on five galaxies equal 1.7.0 bit for bit.

Against 1.7.0 with numba, the earlier record holds: equal to rounding except on rings that do not
settle.

## A trap found on the way

The first version gave slightly different numbers in the process that compiled it and in every
later one, which loads the compiled code from numba's cache. The two used differently optimized
copies of the ring routine, which agree to rounding; on rings that do not converge the iterations
made that visible (10 of 2592 rings ended with another stop code or iteration count). The code of
the branch before and of 1.7.0 does not have the problem. The routine is now always loaded in the
same order, and a test fits one image in two processes and compares every digit.

## Tests

`tests/unit/test_ring_loop.py` compares the two loops ring by ring for 21 sets of options with
and without a variance map, compares the two gradient routines on 1600 random rings, and covers the
fixed PA. Eighteen single lines were broken in copies (`brk.py`): 17 breaks make a test fail. The
eighteenth, `np.isfinite` in `_usable_variance`, changes no result here; the
test does fail when an infinite variance is really used. Suite: 2286
passed and 2 skipped with numba, 1910 passed and 378 skipped without.

## Not done

- Multi-band fits keep their Python loop here; they got a compiled one the same day
  ([record](2026-12-26-multiband-ring-loop.md)).
- The paper's timings are left as they are. The two benchmark scripts that
  could not be used for a new run (the three-way launcher; `lazy_gradient`, which counted numba's
  compilation as fit time) were repaired afterwards, without a new timing.
