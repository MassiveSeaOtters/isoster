# Speed against photutils.isophote on isoster 1.7.0 (2026-12-05)

Session B, unit B3 (review item N1a of `docs/archive/review-pre-drafting-2026-12-03.md`;
decision 2 of `docs/specs/2026-12-05-session-b-evidence.md`). isoster 1.7.0, package code at
git `7f72433`; `git diff --quiet 7f72433 -- isoster/` succeeded before the run
(`outputs/benchmark_session_b/b3/full/frozen_check.txt`). This record supersedes the isoster
1.1.0 sweep of 2026-10-11 (archive committed at `bd3443d`, run at `db0b379`; median 39.5,
quoted as "40x") as the source of the photutils speedup in `README.md`, `docs/index.md`,
`CITATION.cff`, `CLAUDE.md`, `docs/publication/README.md` and the consistency audit. The old
archive stays reachable in git at `bd3443d:benchmarks/performance/reference_speedup.json`; its
headline numbers are also kept in the new archive's `run_to_run_drift` block.

**Result.** isoster is a median 58 times faster than `photutils.isophote` on the synthetic
Sérsic grid (per-configuration ratio: median 58.4, quartiles 45.1–77.2, slowest 31.0,
largest 146.6), over the 237 of 243 configurations photutils could fit. photutils failed the
same 6 configurations as in 1.1.0; isoster fitted all 243. All 237 pass the script's accuracy
criteria.

## What was run

```
git diff --quiet 7f72433 -- isoster/
# pilot: every 25th configuration (10), 7 rounds
uv run python benchmarks/performance/bench_vs_photutils.py --every 25 --repeats 7 \
    --no-failure-plots --output outputs/benchmark_session_b/b3/pilot
uv run python outputs/benchmark_session_b/b3/pilot_analysis.py \
    outputs/benchmark_session_b/b3/pilot/benchmark_results.json
# full grid, controlled protocol (default: 5 rounds)
uv run python benchmarks/performance/bench_vs_photutils.py --no-failure-plots \
    --output outputs/benchmark_session_b/b3/full
uv run python benchmarks/performance/archive_speedup.py \
    --results outputs/benchmark_session_b/b3/full/benchmark_results.json \
    --compare-to outputs/benchmark_session_b/b3/reference_speedup_1_1_0_from_bd3443d.json
uv run python outputs/benchmark_session_b/b3/old_vs_new.py bd3443d
uv run python outputs/benchmark_session_b/b3/apply_doc_edits.py
uv run python benchmarks/performance/check_speedup_claims.py
```

- **Commits.** Run script `dd2c6ab` (`bench_vs_photutils.py`, `benchmarks/utils/run_metadata.py`),
  committed before the full run; archive script, checker and test `8e2ad8c`; archive and
  documents `c98ee43`. The archive's `provenance` block: isoster 1.7.0 imported from
  `isoster/__init__.py` of this repository, `git_head` `dd2c6ab`, `package_commit` `7f72433`, no
  uncommitted changes in the package or the scripts, whole tree clean
  (`environment.git_worktree.dirty` false), date 2026-12-05.
- **Environment.** Python 3.12.11, NumPy 2.3.5, SciPy 1.17.0, Numba 0.63.1, photutils 2.3.0,
  astropy 7.2.0, macOS 15.7.3 (arm64); no thread-count variables set. The same photutils,
  astropy, NumPy, SciPy, Numba and Python as the 1.1.0 run.
- **Machine.** Mac13,2 (Apple M1 Ultra), 20 CPUs, shared. Load average 9.46 / 8.43 / 8.79 at the
  start (09:37:13 CST) and 8.02 / 8.27 / 8.29 at the end (10:28:59 CST). Busiest processes at the
  start and the end (each about one core): two other users' Python jobs (running 6 days 21 h and
  8 h 38 min), a `node` process of ours, `suggestd`, and system services (`WindowServer`,
  `airportd`, `mds_stores`, a `find`), and the benchmark itself (`python3`).
  `outputs/benchmark_session_b/b3/full/load_before.txt`, `load_after.txt`. Nothing heavy of ours
  ran during the sweep: only file edits and checks of a few seconds each (`ruff`, a 0.6 s
  `pytest` of two small test files, JSON reads).
- **Run time.** Pilot 187.44 s (`/usr/bin/time` real; 185.6 s inside the script), load 7.82 → 7.95.
  Full sweep 3107.50 s (51.8 min; 3105.7 s inside the script): photutils fits 3044.44 s, isoster
  fits 46.69 s, image generation 10.5 s. Warm-up (untimed): isoster 0.1929 s (kernels loaded
  from the Numba cache), photutils 3.0901 s.
- **Outputs.** `outputs/benchmark_session_b/b3/`: `pilot/` and `full/` (`run.log`,
  `benchmark_results.json` with every round's times, `benchmark_results.csv`, load files),
  `pilot_analysis.py` / `.txt`, `archive.log`, `archive_contents.txt`, `old_vs_new.py` / `.md`,
  `old_slowest_case.txt`, `reference_speedup_1_1_0_from_bd3443d.json` (copy of the old archive
  for `--compare-to`), `apply_doc_edits.py`, `check_speedup_claims.txt`, `self_test.txt`,
  `self_test_with_proposal.py` / `.txt`, `claude_md_line7_proposed.txt`,
  `claude_md_proposal_check.txt`, `pytest.txt`, `check_draft_numbers.txt`, `sphinx.log`, and two
  smoke runs on the two-configuration quick grid (`smoke_controlled/`, `smoke_single_pass/`).

## The protocol (user decision 2)

- **Warm-up.** One untimed fit of each tool, on the first configuration, before any timing.
- **Repeats.** Each configuration is fitted 5 times by each tool, in 5 rounds of one fit each.
- **Order.** isoster runs first in round 1 of the 1st, 3rd, 5th, ... configuration and photutils
  first in the others; within a configuration the order flips from one round to the next (three
  rounds in one order, two in the other).
- **Statistic.** Per configuration, the median photutils time over the median isoster time; over
  the configurations both tools fit, the median, quartiles (`statistics.quantiles`, as in the
  1.1.0 archive) and minimum of that ratio.
- **Timed region.** Unchanged: `isoster.fit_image` and `Ellipse.fit_image` only; images are made
  outside the timer.

### The pilot and the choice of five rounds

Ten configurations (every 25th of the grid, spread over every parameter), 7 rounds each.
`pilot_analysis.py` compares, per configuration, the ratio of medians over the first k rounds
with the ratio over all 7:

| rounds k | median of the relative difference to k = 7 | largest | median of the 10 ratios |
|---|---|---|---|
| 1 | 0.0331 | 0.0529 | 57.75 |
| 3 | 0.0297 | 0.0508 | 56.41 |
| 5 | 0.0019 | 0.0361 | 56.13 |
| 7 | 0 | 0 | 56.10 |

The scatter is isoster's: relative median absolute deviation of one configuration's times, median
0.0166 (largest 0.0375) for isoster, 0.0021 (0.0086) for photutils. Estimated fitting time of the
full grid: 1894 s with 3 rounds, 3156 s with 5, 4419 s with 7. Five rounds put the
per-configuration ratio within a median 0.2 % of the 7-round value at about 53 min of fitting, so
`DEFAULT_REPEATS = 5`. The pilot ran with the scripts uncommitted (HEAD `ffaf0ee`); the code was
committed unchanged as `dd2c6ab` before the full run.

## Settings, old and new

Both protocols give both tools the same starting ellipse (the configuration's true centre,
ellipticity and position angle, `sma0` = 10 px) and the same radius grid (`minsma` 1 px,
`maxsma` = min(246, 6 R_e) px, geometric step 0.1). Only `isoster.fit_image` and
`Ellipse.fit_image` are timed; photutils' `EllipseGeometry` and `Ellipse` are built outside
the timer (now afresh for every round). The grid is the same 243 configurations: n = 1, 2, 4;
R_e = 20, 50, 100 px; ellipticity 0, 0.3, 0.6; position angle 0, π/4, π/2; noiseless, S/N 100
and S/N 50 at R_e; one image size (512 x 512 px), seed 42.

| setting | 1.1.0 sweep (`--protocol single-pass`) | 1.7.0 sweep (`controlled`, default) | why it changed |
|---|---|---|---|
| isoster errors (`compute_errors`) | off | on (default) | The user's decision: isoster at its default settings as users run them. photutils computes errors and the third and fourth harmonics on every isophote unconditionally (`Isophote.__init__` in photutils 2.3.0), so this is also closer to like for like. |
| isoster harmonics (`compute_deviations`) | off | on (default) | As above. |
| `intens_err_with_geometry` (1.6.0) | not in 1.1.0 | computed | Computed on every ring whatever `compute_errors` says (`isoster/fitting.py:2286`); included either way. |
| `full_photometry` | off | off (default) | No change. |
| clipping, both tools | `nclip` 2, `sclip` 3 | `nclip` 1, `sclip` 3 | isoster's default is one clipping pass; photutils is given the same clipping as isoster, as before (read from `IsosterConfig()`, not restated). photutils' own default is no clipping. |
| photutils integrator | `integrmode` default (`'bilinear'`) | `integrmode='bilinear'`, named | No change in behaviour: the mean of bilinearly interpolated samples, the counterpart of isoster's default `integrator='mean'`. |
| isoster image read | cubic (default since 1.1.0) | cubic (default) | No change. photutils has no cubic read, so the two reads differ in both sweeps. |
| other algorithmic settings | each tool's default | each tool's default | No change (isoster `minit` 6, `fflag` 0.5, `maxgerr` 0.5; photutils `minit` 10, `fflag` 0.7, `maxgerr` 0.5; both `conver` 0.05, `maxit` 50). |

## What changed in the scripts

Commit `dd2c6ab` (`bench_vs_photutils.py`, `benchmarks/utils/run_metadata.py`), before the
full run; archive script, checker and test in `8e2ad8c`. The package was not touched.

1. **Protocol.** `--protocol controlled` (new default) and `--protocol single-pass` (the 1.1.0
   sweep: one timing, isoster first, no warm-up, its settings). Under `controlled`: one
   untimed fit of each tool on the first configuration before any timing; then each
   configuration is fitted `--repeats` times (default 5) by each tool in rounds; isoster runs
   first in round 1 of the 1st, 3rd, 5th ... configuration and photutils in the others, and
   the order flips from one round to the next within a configuration (so each configuration
   has three rounds in one order and two in the other). The per-configuration ratio is the
   median photutils time over the median isoster time. `--every k` runs every k-th
   configuration (the pilot).
2. **Failures per tool.** A raised exception or a fit with no isophote is recorded for the tool
   that failed (`failed_configurations` for photutils as before, `isoster_failed_configurations`
   new); the configuration is excluded and not repeated. Before, an isoster exception stopped
   the script.
3. **Diagnostics.** Each configuration keeps every round's times and which tool ran first.
   The summary adds the median, quartiles, the order effect (per configuration, a tool's median
   time when it ran first over its median time when it ran second), the spread of the ratio
   across rounds ((max - min) / median per configuration), a check that every round returned
   the same number of isophotes, and the time spent on fits and image generation.
4. **Provenance.** A `provenance` block: isoster version and import path, git HEAD of the
   scripts, the package commit (last first-parent commit that changed `isoster/`), whether
   `isoster/` or the benchmark scripts had uncommitted changes, date, machine model, CPU
   count, photutils version, protocol, repeats, warm-up durations, and the load average with
   the eight busiest processes at the start and the end. The environment block is now taken
   before the first fit, so it describes the tree that ran. New shared helpers
   `load_snapshot` and `package_provenance` in `benchmarks/utils/run_metadata.py`.
5. **Archive (`archive_speedup.py`).** Carries the run's provenance; describes each tool's
   failures from the records; counts a configuration either tool could not fit once
   (`excluded_cases`); breaks the ratio down by every configuration parameter
   (`speedup_by_parameter`, replacing `speedup_by_R_e`); keeps the run diagnostics; refuses a
   pilot subset (`every` > 1); warns when the package or the scripts were dirty; protocol text
   per protocol (the single-pass text verbatim, so `--compare-to` still sees a change of
   protocol); new `--output`.
6. **Checker (`check_speedup_claims.py`).** Every quoted clause now includes "measured with
   isoster <version> on <date>" from the archive's provenance (the audit and the status table
   also the package commit, the audit's evidence row version, commit and date), and the repeat
   count where a page states it; a page rule fails any other "measured with isoster X on DATE"
   or "measured with version X" on a guarded page; the publication status table
   (`docs/publication/README.md`) and the audit's evidence-status row are guarded; the coverage
   wording is derived from the archive (it changes if isoster fails a configuration); an
   archive without provenance is refused.
7. **Test.** `tests/unit/test_speedup_claim_labels.py`: a stale label fails even with the right
   number, the pattern reads version and date, a pilot subset is refused, a configuration both
   tools fail is excluded once.

## Old against new

Printed by `outputs/benchmark_session_b/b3/old_vs_new.py bd3443d` (`old_vs_new.md`), which reads
the old archive from git, the old raw run
(`outputs/benchmarks_performance/bench_vs_photutils/benchmark_results.json`, read only; its
`git_sha` matches the old archive's), the new archive and the new raw run. The median is also
recomputed from the raw run: 58.4185 over 237 configurations.

| statistic | isoster 1.1.0, single pass (2026-10-11) | isoster 1.7.0, controlled (2026-12-05) |
|---|---|---|
| median | 39.5 | 58.4 |
| q1 | 30.1 | 45.1 |
| q3 | 49.7 | 77.2 |
| min | 12.9 | 31.0 |
| max | 96.9 | 146.6 |
| attempted | 243 | 243 |
| fitted by both | 237 | 237 |
| photutils failures | 6 | 6 |
| isoster failures | not recorded | 0 |
| all fitted cases pass accuracy | True | True |
| same excluded configurations (fingerprint) | True | |

| summed fit time over the fitted configurations [s] | 1.1.0 single timing | 1.7.0 median of rounds |
|---|---|---|
| isoster | 14.00 | 9.33 |
| photutils | 590.32 | 608.79 |
| mean per fit, isoster [ms] | 59.1 | 39.4 |
| mean per fit, photutils [s] | 2.491 | 2.569 |

The same 237 configurations, new over old (median, quartiles, min, max): speedup 1.506 (1.439–1.629;
0.893, 7.265); isoster time 0.670 (0.651–0.696; 0.188, 0.750); photutils time 1.013
(0.974–1.078; 0.604, 2.029).

**The six excluded configurations** are unchanged: n = 1, ε = 0, PA = π/4, both noisy levels
(S/N 100 and 50), all three R_e; photutils raises `ValueError: cannot convert float NaN to
integer` on each, as in 1.1.0. isoster fits all six.

**The 1.1.0 slowest case was a cold start** (`old_slowest_case.txt`). The 1.1.0 minimum, 12.91,
is the first configuration of that sweep (n = 1, R_e = 20, ε = 0, PA = 0, noiseless), with
isoster's one-time start-up inside the timing: 0.1745 s against a median 0.0327 s for the same
configuration on 1.7.0 after the warm-up (rounds 0.0343, 0.0327, 0.0318, 0.0358, 0.0327 s; ratio
93.81). The 1.1.0 second-slowest ratio was 20.41. On 1.7.0 the slowest configuration is n = 1,
R_e = 20, ε = 0.6, PA = π/4, noiseless (31.01).

**What moved, and what cannot be said.** Per configuration the ratio rose by a median factor
1.506, almost all of it from isoster's time (median 0.670 of the 1.1.0 time) while photutils' time
stayed put (1.013). The two runs differ in the isoster code (1.1.0 against 1.7.0), the protocol
(warm-up, medians of five, alternating order) and the isoster settings (errors and harmonics now
on, one clipping pass instead of two, for photutils too), so the change cannot be divided among
them. The archive's drift block says the same ("NOT ATTRIBUTABLE": code revision, protocol,
isoster failure count not recorded in 1.1.0, and the host-name digest `node_sha256`, which differs
although the model is the same Mac13,2; not investigated).

## The ratio against the configuration parameters

All 243 images are 512 x 512 px; R_e also sets the outer radius (`maxsma` = min(246, 6 R_e) px),
so R_e = 20 px fits fewer isophotes than 50 and 100 px, which share the same outer radius. Median
(quartiles; min, max; number of configurations), from `old_vs_new.md`; the same breakdown is in
the archive's `speedup_by_parameter`.

| parameter | value | 1.1.0 single pass | 1.7.0 controlled |
|---|---|---|---|
| n | 1.0 | 37.2 (28.7-45.4; min 12.9, max 96.9; N=75) | 57.1 (43.2-70.2; min 31.0, max 146.6; N=75) |
| n | 2.0 | 40.0 (30.4-50.0; min 20.5, max 77.7; N=81) | 58.7 (47.5-78.9; min 31.6, max 116.2; N=81) |
| n | 4.0 | 41.8 (33.7-52.7; min 21.9, max 75.1; N=81) | 63.1 (51.4-80.6; min 32.9, max 122.5; N=81) |
| R_e | 20 | 35.9 (27.3-45.6; min 12.9, max 68.7; N=79) | 57.8 (42.1-68.9; min 31.0, max 93.8; N=79) |
| R_e | 50 | 46.6 (38.6-58.8; min 28.7, max 96.9; N=79) | 76.2 (56.2-94.1; min 42.1, max 146.6; N=79) |
| R_e | 100 | 38.0 (29.7-46.3; min 26.5, max 88.3; N=79) | 57.1 (43.4-71.4; min 41.0, max 115.0; N=79) |
| eps | 0.0 | 52.9 (45.7-61.3; min 12.9, max 96.9; N=75) | 79.0 (69.6-94.5; min 51.6, max 146.6; N=75) |
| eps | 0.3 | 39.2 (36.4-44.4; min 26.4, max 69.3; N=81) | 58.1 (55.9-74.2; min 40.2, max 114.4; N=81) |
| eps | 0.6 | 29.6 (27.9-35.9; min 20.4, max 64.8; N=81) | 43.5 (42.1-53.9; min 31.0, max 84.8; N=81) |
| pa | 0.0000 | 40.5 (30.0-52.2; min 12.9, max 73.4; N=81) | 63.0 (48.6-77.8; min 31.2, max 146.6; N=81) |
| pa | 0.7854 | 38.6 (29.8-46.1; min 20.9, max 88.3; N=75) | 57.3 (43.3-71.5; min 31.0, max 103.4; N=75) |
| pa | 1.5708 | 39.3 (30.4-50.0; min 20.5, max 96.9; N=81) | 58.4 (50.2-81.2; min 31.7, max 115.0; N=81) |
| noise_snr | None | 38.8 (28.7-54.5; min 12.9, max 96.9; N=81) | 56.2 (42.9-75.0; min 31.0, max 146.6; N=81) |
| noise_snr | 50 | 43.0 (35.0-49.5; min 21.0, max 69.3; N=78) | 62.2 (54.6-78.7; min 34.7, max 116.2; N=78) |
| noise_snr | 100 | 39.8 (35.6-47.7; min 20.8, max 70.0; N=78) | 64.4 (53.8-77.6; min 41.3, max 122.5; N=78) |

Ellipticity matters most, as in 1.1.0: the ratio falls from 79.0 at ε = 0 to 43.5 at ε = 0.6, and
R_e = 50 px gives the highest ratios at both versions. The grid has one image size, so this sweep
says nothing about how the ratio scales with image size.

## Timing diagnostics of the 1.7.0 run

From the run's summary (`run.log`, archived under `run_diagnostics`):

- **Repeatability.** Every round of a configuration returned the same number of isophotes for
  each tool. Spread of the ratio across the five rounds, (max - min) / median per configuration:
  median 0.092, quartiles 0.062–0.113, largest 0.220.
- **Order effect.** Per configuration, a tool's median time when it ran first over its median
  time when it ran second: isoster median 0.996 (quartiles 0.970–1.026; 0.901 to 1.116), photutils
  1.000 (0.997–1.002; 0.988 to 1.010), over 237 configurations. Running order did not move
  either tool's typical time.

## Documents changed (`c98ee43`)

Every number comes from the archive through `apply_doc_edits.py`, which first checks that the
excluded configurations are the old six (fingerprint) and that isoster failed none.

- `README.md`: headline paragraph (median 58, IQR 45–77, slowest 31, label "measured with isoster
  1.7.0 on 2026-12-05"; isoster fitted all 243; five timings per tool with warm-up and alternating
  order; settings; the sentence on 1.4.1 halving the fit time and "to be re-measured on 1.6.0"
  replaced by a link to this record) and the feature bullet.
- `docs/index.md`, `CITATION.cff`: new numbers and label ("measured with version 1.1.0" became
  "measured with isoster 1.7.0 on 2026-12-05").
- `docs/publication/README.md`: the status row (current; supersedes the 1.1.0 sweep, archive at
  `bd3443d`).
- `docs/publication/method-code-consistency-audit.md`: T1 note (numbers, label, protocol,
  settings, isoster fits all 243, the B5 claim named), evidence-status row (1.7.0, `7f72433`,
  2026-12-05; "Done (B3, controlled protocol)"), open item 1 (the photutils protocol sentence).
- `docs/05-testing.md`, `benchmarks/README.md` (in `8e2ad8c`): the checker also checks labels; the
  commands of the controlled and the single-pass runs.
- The technical chapter does not quote the ratio (`docs/technical/1.5-comparison.md` defers to
  the benchmark chapters); nothing to change there.

**`CLAUDE.md` line 7 (not edited here).** Proposed wording, checked in memory against the new
archive (`claude_md_proposal_check.txt`, 23/23):

> ISOSTER (ISOphote on STERoid) is an accelerated Python library for elliptical isophote fitting
> in galaxy images. It runs tens of times faster than `photutils.isophote` (median 58x over the
> 237 of 243 synthetic Sersic configurations photutils could fit; median of 5 timings per case
> after a warm-up, archived in `benchmarks/performance/reference_speedup.json`; measured with
> isoster 1.7.0 on 2026-12-05). Each iteration of the default ring fit (read, clipping, harmonic
> solve) runs as one compiled Numba call; scipy's `map_coordinates` is the reference read.

Until it is applied, `check_speedup_claims.py` fails its three `CLAUDE.md` checks (20/23).

## Not re-measured here

- The second photutils speed claim, in the round-2 combined record
  (`reference/2026-10-11-round2-combined-summary.md`: isoster 0.065 s per fit, photutils 100 to
  137 times slower, AutoProf 116 to 152 times): unit B5. It is a different measurement (the
  round-2 mock campaign, eight galaxies in parallel), not this sweep.
- The three-way timing (37.3 / 29.9 / 63.0 / 341.2): unit B7.

## Gates

- `uv run python benchmarks/performance/check_speedup_claims.py`: 20/23; the three failures are
  the `CLAUDE.md` checks above. With the proposed line 7 in memory: 23/23.
- Checker self-test with the proposed line 7 (`self_test_with_proposal.txt`): 1930 numeric
  occurrences perturbed one at a time, 85 caught; on every guarded page the median, quartiles,
  slowest case, case counts, repeat count, version, date and (where quoted) package commit are
  among the caught ones. The checker's own `--self-test` reports every occurrence as caught while
  `CLAUDE.md` fails, so it says nothing until line 7 is applied.
- `uv run pytest tests/unit/test_speedup_claim_labels.py tests/unit/test_speedup_archive_comparison.py`:
  39 passed (the five label tests skipped before the new archive existed and run now).
- `uv run python benchmarks/draft_timings/check_draft_numbers.py`: 69/69.
- `uv run --extra docs sphinx-build -E -W --keep-going -b html docs _build/html`: succeeded.

## Left open

- `CLAUDE.md` line 7 (main session; wording above).
- `CITATION.cff` still says `version: 1.6.0` while the package is 1.7.0 (release metadata, not
  this unit's); `docs/publication/README.md` line 5 and the audit's open item 1 still speak of
  1.6.0 as the final code (B8).
- The host-name digest of the machine differs from the 1.1.0 run although the model is the same;
  recorded, not investigated.
- `--protocol single-pass` was run only on the two-configuration quick grid
  (`smoke_single_pass/`: 13.22 and 94.38, the first again a cold start). It reproduces the
  1.1.0 protocol and settings; reproducing the 1.1.0 numbers themselves also needs the 1.1.0
  package (run commit `db0b379`).
