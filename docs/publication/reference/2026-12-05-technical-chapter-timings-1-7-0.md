# Technical-chapter timings on isoster 1.7.0 (2026-12-05)

Session B, unit B1 (review items N1c and N6 of `docs/archive/review-pre-drafting-2026-12-03.md`).
isoster 1.7.0, package code at git `7f72433`. This record supersedes the 2026-10-11 archive
(isoster 1.1.0, committed at `a8063d7`) as the source of the timings in the technical chapter
(`docs/technical/1.3-why-fast.md`, `1.4.1-eccentric-anomaly-isofit.md`,
`1.6-limitations-roadmap.md`, and the cost paragraph of `1.4.5-multiband.md`).

## What was run

```
git diff --quiet 7f72433 -- isoster/          # succeeded before each run
uv run --extra dev python benchmarks/draft_timings/run_draft_timings.py \
    --sessions 18 --archive --output-dir outputs/benchmark_draft_timings/session_b/archive_run
uv run python benchmarks/draft_timings/check_draft_numbers.py
```

- Scripts at git `e4cc420`; archive and chapter committed in `3c489b5`; pointers outside the
  chapter in `afec777`. The archive's `provenance` block records isoster 1.7.0 imported from
  `isoster/__init__.py` of this repository, `git_head` `e4cc420`, `package_commit` `7f72433`, no
  uncommitted changes in either tree. Python 3.12.11, NumPy 2.3.5, Numba 0.63.1, macOS 15.7.3.
- Machine: Mac13,2 (Apple M1 Ultra), 20 CPUs, shared. Load average 8.19 / 8.56 / 8.15 at the
  start (08:28:52 CST) and 10.30 / 10.24 / 10.06 at the end (08:53:21). Other heavy processes
  throughout: two other users' Python jobs (one running 6 days 20 h, one 7 h 30 min, about one
  core each), a `node` process (one core), and system services (`WindowServer`,
  `mediaanalysisd`, `mds_stores`, the Dropbox helper). Nothing else of ours ran.
- Duration: 18 sessions in 1468 s (24.5 min); each session took 79 to 81 s. A single session
  run first (validation, uncommitted scripts) took 79.0 s.
- Outputs: `outputs/benchmark_draft_timings/session_b/` — `one_session/` (validation),
  `archive_run/` (`run.log`, `timings.json`, identical to the archive; `load_before.txt`,
  `load_after.txt`), `old_vs_new.py` and its printout `old_vs_new.md`, `self_test.txt`
  (checker coverage map), `sphinx.log`.

## What changed in the script, and why

All changes are in commit `e4cc420` (`benchmarks/draft_timings/run_draft_timings.py` and
`check_draft_numbers.py`); the package was not touched.

1. **Sample count (`maxsma` block).** The block counted ring reads by wrapping
   `fitting.extract_isophote_data`. Since 1.4.1 the default fit reads most rings inside the
   compiled iteration `numba_kernels.ring_iteration`, which never calls that function, so the
   count missed them (169 reads at 100 px on 1.7.0, against 579 actually made). The block
   now also wraps `ring_iteration` and takes the number of samples from the kernel's own
   return value (element 3, the usable samples read before clipping, the same quantity the
   reference read returns). The table's "sampling calls" and "points sampled" are the sums
   of both kinds of read; the archive keeps the two kinds separately.
2. **Band-scaling table.** The old block timed `fit_first_and_second_harmonics_joint`, one
   joint solve on synthetic samples. Since 1.5.1 the default multi-band fit runs a compiled
   iteration (`joint_ring_iteration`) that does not call it. The new block
   (`multiband_bands`) times the whole default `fit_image_multiband` on B = 3, 6, 12 and 24
   copies of the compact fixture with independent noise, in OLS (no variance maps) and WLS
   (each band given the fixture's noise variance), beside the single-band `fit_image` of one
   band. It checks once per session, before timing, that no fit warns (a warning would mean
   a non-default path).
3. **Iteration 0.** The old block's description said the default multi-band fit "falls back
   to the shared-amplitude form on an isophote's first iteration". Since 1.6.0 (`c2c8856`)
   every iteration, the first included, solves in geometry steps; the new description says
   so, and the chapter sentence that repeated the old claim is gone with the old table.
4. **Cubic read and prefilter (`interpolation` block, new).** The chapter's "1 to 3 %" and
   "20 ms per megapixel" came from the round-2 campaign record of isoster 1.1.0 and were not
   produced by this script. The new block times the compact-fixture fit with the cubic and
   the bilinear read, with harmonics and without ("bare"), and the spline prefilter
   (`sampling.prepare_sampling_image`, the step the driver runs) on the compact
   (900 x 900 px) and the wide (2400 x 2400 px) fixture.
5. **Counts in the lazy-gradient block.** It now records the summed iterations of both
   paths (the "424 against 423" of the chapter) and the ring count of the fit.
6. **Provenance.** Every results file carries a `provenance` block: isoster version and
   import path, git HEAD of the scripts, the package commit (last first-parent commit that
   changed `isoster/`), whether either tree had uncommitted changes, date, machine model,
   CPU count, and the load average with the eight busiest processes at the start and the end.
   `--archive` refuses to run with uncommitted changes under `isoster/` or
   `benchmarks/draft_timings/`. Every session, a single one included, runs in its own
   interpreter, and the parent refuses a session that imported another isoster. New option
   `--output-dir`.
7. **Checker.** The archive stamp on each guarded page ("archived with isoster <version> on
   <date> (package code at git `<commit>`)") must match the archive, and no other stamp may
   name another version or date. New checks: the multi-band table and its two summary
   clauses, the cubic-against-bilinear ratios, the prefilter (per image and per megapixel),
   the lazy iteration counts, the ring count on two pages, the maxsma ring counts,
   growth factors, convergence premise and read split, and the everyday cold-start total.
   The comparison verb in the retracted maxsma arithmetic ("exceeds both IQR widths") is now
   derived from the numbers instead of fixed text. `_run` squashes each page once per run.
   One more check, for the "factor of 6.9" (423 / 61 gradient evaluations), was added after
   the run in `3c489b5`; it reads the archive only and changes no timing.

## Old against new

Printed by `outputs/benchmark_draft_timings/session_b/old_vs_new.py
benchmarks/draft_timings/reference_timings.json`, which reads the old archive from git
(`a8063d7`) and the new one from disk. "Session 1" values are what the chapter's tables quote
(the first of the 18 sessions); everything with an IQR is the median over the 18 sessions.

| number | isoster 1.1.0 archive (a8063d7) | isoster 1.7.0 archive |
|---|---|---|
| provenance | isoster 1.1.0 (no stamp; archive committed a8063d7) | isoster 1.7.0, package 7f72433, scripts e4cc420, 2026-12-05 |
| gradient evaluations lazy / classical | 61 / 423 | 61 / 423 |
| iterations lazy / classical | not archived (424 / 423 counted on 1.5.3) | 424 / 423 |
| rings (sma > 0) of the compact fit | 58 | 58 |
| lazy/classical runtime ratio, median (IQR) | 0.790 (0.784–0.800) | 0.757 (0.751–0.767) |
| lazy ratio min | 0.759 | 0.724 |
| lazy ratio max | 0.807 | 0.79 |
| accuracy snr=200 median_abs_delta_sigma (median) | 0.000543 | 0.000607 |
| accuracy snr=200 max_abs_delta_sigma (median) | 0.166 | 0.178 |
| accuracy snr=200 max_abs_dx0_px (median) | 0.00795 | 0.0188 |
| accuracy snr=200 max_abs_dpa_rad (median) | 0.00293 | 0.00293 |
| accuracy snr=50 median_abs_delta_sigma (median) | 0.00158 | 0.00157 |
| accuracy snr=50 max_abs_delta_sigma (median) | 2.04 | 1.57 |
| accuracy snr=50 max_abs_dx0_px (median) | 0.77 | 0.629 |
| accuracy snr=50 max_abs_dpa_rad (median) | 0.0224 | 0.0195 |
| accuracy snr=10 median_abs_delta_sigma (median) | 0.00857 | 0.00929 |
| accuracy snr=10 max_abs_delta_sigma (median) | 2.45 | 2.48 |
| accuracy snr=10 max_abs_dx0_px (median) | 4.21 | 3.44 |
| accuracy snr=10 max_abs_dpa_rad (median) | 0.0872 | 0.107 |
| accuracy S/N=50 max, IQR and range | 1.1–3; 0.72–3.7 | 1.1–2.7; 0.51–3.6 |
| EA table default_phi_posthoc (session 1) | 69.7 ms, 1.00 | 44.4 ms, 1.00 |
| EA table eccentric_anomaly_only (session 1) | 71.4 ms, 1.02 | 72.9 ms, 1.64 |
| EA table isofit_in_loop_only (session 1) | 91.5 ms, 1.31 | 93.2 ms, 2.10 |
| EA table eccentric_anomaly_plus_isofit (session 1) | 93.4 ms, 1.34 | 94.9 ms, 2.14 |
| EA+ISOFIT ratio across sessions | 1.34 (1.32–1.35) | 2.14 (2.11–2.18) |
| EA-only ratio across sessions | not aggregated (1.02 in session 1) | 1.63 (1.61–1.64) |
| ISOFIT-only ratio across sessions | not aggregated (1.31 in session 1) | 2.07 (2.04–2.09) |
| cubic/bilinear whole fit, harmonics | 1 to 3 % of a fit (campaign medians, 1.1.0, not this script) | 1.65 (1.61–1.68) |
| cubic/bilinear whole fit, bare | up to about half (campaign record, 1.1.0) | 2.10 (2.07–2.15) |
| prefilter, compact 900 px [ms] | — | 15.0 (14.9–15.1) |
| prefilter, wide 2400 px [ms] | 110 (estimate from 20 ms/Mpx) | 114.6 (114.2–114.9) |
| prefilter per megapixel [ms] | about 20 (campaign record, 1.1.0) | 19.9 (19.8–19.9) |
| multi-band OLS single-band fit | — | 44.7 ms |
| band table OLS B=3 | 0.188 ms (one joint solve) | 94.6 ms (whole fit; per band 0.71 of single-band) |
| band table OLS B=6 | 0.34 ms, 1.8x (one joint solve) | 162.6 ms, 1.72x (whole fit; per band 0.61 of single-band) |
| band table OLS B=12 | 0.614 ms, 1.8x (one joint solve) | 294.9 ms, 1.81x (whole fit; per band 0.55 of single-band) |
| band table OLS B=24 | 3.05 ms, 5.0x (one joint solve) | 576.4 ms, 1.96x (whole fit; per band 0.54 of single-band) |
| multi-band WLS single-band fit | — | 50.1 ms |
| band table WLS B=3 | 0.142 ms (one joint solve) | 106.5 ms (whole fit; per band 0.71 of single-band) |
| band table WLS B=6 | 0.306 ms, 2.1x (one joint solve) | 186.0 ms, 1.75x (whole fit; per band 0.62 of single-band) |
| band table WLS B=12 | 0.525 ms, 1.7x (one joint solve) | 342.2 ms, 1.84x (whole fit; per band 0.57 of single-band) |
| band table WLS B=24 | 3.01 ms, 5.7x (one joint solve) | 665.9 ms, 1.95x (whole fit; per band 0.55 of single-band) |
| last band doubling across sessions (OLS) | 4.8 (4.6–5.0) (joint solve) | 1.95 (1.93–1.96) (whole fit) |
| last band doubling across sessions (WLS) | — | 1.96 (1.95–1.97) |
| per band / single-band, B=3 and B=24 (OLS) | — | 0.70 (0.69–0.70); 0.54 (0.52–0.54) |
| maxsma maxsma=100: rings, reads, points, ms | 56, 467, 67048, 160.9 | 56, 579 (410 compiled + 169 reference), 83414, 147.0 |
| maxsma maxsma=200: rings, reads, points, ms | 63, 523, 119334, 175.7 | 63, 649 (459 compiled + 190 reference), 148668, 155.0 |
| maxsma maxsma=400: rings, reads, points, ms | 70, 582, 227685, 197.5 | 70, 723 (508 compiled + 215 reference), 284885, 176.8 |
| maxsma_ratio_100_to_200 | 1.09 (1.08–1.09) | 1.07 (1.06–1.08) |
| maxsma_ratio_200_to_400 | 1.12 (1.12–1.13) | 1.13 (1.12–1.15) |
| paired difference: positive / n, median, min | 18/18, +0.031, +0.015 | 18/18, +0.065, +0.022 |
| cold_start_import_s | 0.90 (0.89–0.90) | 1.03 (1.02–1.04) |
| cold_start_compilation_s | 0.37 (0.36–0.38) | 6.73 (6.70–6.75) |
| cold_start_cache_load_s | 0.109 (0.108–0.110) | 0.136 (0.134–0.137) |
| fallback slowdown | 1.22 (1.21–1.23) | 3.58 (3.54–3.63) |
| fallback penalty per fit [s] | 0.0101 (0.0096–0.0105) | 0.0584 (0.0579–0.0585) |
| break-even fits: median (IQR), range | 47.8 (46.1–49.7), 44.0–54.9 | 117.6 (116.9–118.9), 114.9–120.6 |

## Numbers that were outside the checker

| number | where | decision |
|---|---|---|
| 110 ms (prefilter on the 2400 px fixture) | `1.6` §1.6.5 | Brought in: `interpolation` block, now 115 ms, checked. |
| 20 ms per megapixel | `1.3` §1.3.3, `1.6` §1.6.5, `04-architecture.md`, `02-configuration-reference.md` | Brought in (19.9 ms on the 2400 px fixture, checked in both chapter pages). `04` and `02` now point to the chapter instead of restating it. |
| 1 to 3 % (cubic read's share of a fit) | `1.3` §1.3.2, `02` | Brought in as whole-fit ratios (1.65 with harmonics, 2.10 bare, prefilter 15.0 ms; checked). The 1.1.0 figure stays only as a labelled historical value (campaign record of 2026-10-11). |
| 1.25 / 1.32 (wall-time ratios of the bilinear-read archive) | `1.6` §1.6.5 | Dropped. Printed source found: the archive at `d3cada6` (2026-08-20), medians 1.2472 and 1.3237 over 18 sessions; the comparison mixed code versions, so the sentence now states only that the constant prefilter flattens the ratios. |
| 0.11 ms per ring (variance check on a direct call) | `04-architecture.md` | Dropped: measured on 1.0.0 without an archived printout; not a chapter number. |
| "414 against 414" / 424 against 423 iterations | `1.3` §1.3.2, `03-algorithm.md` | Brought in: `lazy_gradient` records summed iterations, 424 against 423, checked; the "414" history is removed. `03` points to the chapter. |
| 1.02 / 1.31 / 1.34 and 1.60 / 2.06 (eccentric anomaly, ISOFIT) | `1.4.1`, `02`, `07-lsb-features.md` | Already checked in the chapter; re-archived (1.64 / 2.10 / 2.14 in session 1; across sessions 1.63 / 2.07 / 2.14). The across-session medians of the two single options are now checked too. The 1.5.3 re-timing (1.60 / 2.06) is no longer quoted. `02` and `07` point to the chapter and keep 1.02 / 1.31 labelled with `a8063d7`. |
| no-Numba penalty 1.22x (review: about 2.5) | `1.6` §1.6.5 | Already checked; re-archived: 3.58x. |
| about 48 fits to break even | `1.6` §1.6.5 | Already checked; re-archived: about 118 (IQR 117-119, sessions 115-121). |
| maxsma table | `1.6` §1.6.5 | Already checked; sampling columns now count compiled reads. Ring counts, growth factors, convergence premise and read split are now checked too. |
| factor of 6.9 (423 / 61 gradient evaluations) | `1.3` §1.3.2 | Brought in (derived from the checked counts). |
| 59 isophotes | `1.3`, `1.4.1` | The fit has 58 rings with non-zero semi-major axis plus the central pixel, in the old archive and the new one; the pages now say "58 isophotes plus the central pixel", checked. |

## Statements whose meaning changed

Each was rewritten in the chapter to match the new numbers.

- **Multi-band cost (1.6.5 and 1.4.5).** Before: "the joint multi-band fit is *not* linear in
  the number of bands", about five times from 12 to 24 bands, "several times, not twice". That
  table timed one call of the separate joint-solve function. The whole default fit is close to
  linear: each doubling of the band count a little less than doubles the time (12 to 24 bands:
  median 1.95, IQR 1.93-1.96, OLS; 1.96 WLS), and per band a joint fit costs 0.70 of a
  single-band fit at 3 bands and 0.54 at 24. The advice to split large band sets into subsets
  for speed, and the remark that loose validity does not help, were removed with the claim they
  answered; the chapter now says the non-default paths that still use the dense solve were not
  timed. The sentence "after an isophote's first iteration the default takes the geometry path"
  (wrong since 1.6.0) went with the old table.
- **Eccentric anomaly and ISOFIT (1.4.1.4).** Before: eccentric anomaly nearly free (1.02),
  ISOFIT about 30 % (1.31), and "for most science use cases the overhead is dwarfed by the cost
  of the image-level outward loop". Now 1.64 and 2.10 of a whole fit, because both forgo the
  compiled ring iteration; the chapter says either option multiplies the fit time and should be
  budgeted on large samples.
- **Cubic read (1.3.2).** Before: "1 to 3 % of a whole fit when harmonics are fitted and up to
  about half of a bare fit". On the 900 px timing fixture a cubic fit takes 1.65 times a
  bilinear one with harmonics and 2.10 times without (across-session medians), and the prefilter
  alone is 15.0 ms of the 44.9 ms cubic fit (session 1). The cost is mostly the one-time prefilter, which did not get faster while the rest
  of the fit did.
- **Compilation (1.3.2, 1.6.5).** Compiling the kernels into an empty cache now costs 6.73 s
  (was 0.37 s); the sentence that the earliest version "understated the cost by about a factor
  of four" now says by much more on the current code. The everyday start-up (import plus cache
  load) is about 1.2 s, no longer "a little under a second".
- **NumPy fallback (1.6.5).** Before: 1.22 times slower, break-even about 48 fits, "a user
  fitting one galaxy in a fresh process is genuinely better off with the fallback". Now 3.58
  times slower and about 118 fits, and the chapter says this crossing point holds for an empty
  cache only; with a populated cache the compiled path's start-up excess is the cache load
  (0.136 s), which the fallback's penalty (0.058 s per fit) outweighs within a few fits. The
  sessions' spread is now small (115-121), so "the upper tail is not tight" was removed.
- **Lazy gradient (1.3.2).** Saving 24 % (IQR 23.3-24.9 %; was 21 %), surcharge of the exact
  path 32 % (was 27 %). The accuracy table's tail at S/N = 50 fell from 2.0 to 1.6 sigma and the
  S/N = 200 centre shift rose from 0.0080 to 0.019 px; the prose (median below 1 % of sigma, a
  fifth of sigma at S/N = 200, more than 2 sigma and a few pixels at S/N = 10) still holds.
- **maxsma (1.6.5).** Step ratios 1.07 and 1.13 (were 1.09 and 1.12), paired difference
  positive in 18 of 18 sessions, median +0.06 (was +0.03); the conclusions (mild acceleration
  on this fixture, not a general law) are unchanged. The prefilter is now most of the wall
  time at 100 px (prefilter 114.6 ms, across-session median; 100 px fit 147.0 ms, session 1).

## Not re-measured here

- The photutils speedup (40x, N1a) and the three-way timing (N1b): units B3 and B7.
- Paths the harness does not time: the multi-band dense solve (decoupled intercepts, no Numba)
  and loose validity against band count.
- `docs/07-lsb-features.md` runtime table (lines about 371-383) and the unlabelled numbers of
  `docs/10-multiband.md`: unit B2. `docs/publication/README.md` row "Technical-chapter timings":
  unit B8.

## Gates

`uv run --extra docs sphinx-build -E -W --keep-going -b html docs _build/html`: succeeded.
`check_draft_numbers.py`: 69/69 (self-test: 902 numeric occurrences perturbed, 186 caught; the
rest are configuration values, cross-references and labelled historical figures).
`benchmarks/performance/check_speedup_claims.py`: 12/12. `check_harmonic_scale.py`: passed. No
test touches the draft-timing scripts.
