# Session B quick items on isoster 1.7.0 (2026-12-05)

Session B, unit B2: review items N5, N7 and N9 of
`docs/archive/review-pre-drafting-2026-12-03.md`, and the unlabelled numbers of
`docs/10-multiband.md` (cubic ring read, item 14) and `docs/07-lsb-features.md` (section 5.2).
isoster 1.7.0, package code at git `7f72433`; `git diff --quiet 7f72433 -- isoster/` succeeded
before every run. Scripts at git `07a3422`.

## Machine, environment and order

- Mac13,2 (Apple M1 Ultra), 20 CPUs, macOS 15.7.3, shared. Python 3.12.11 in both
  environments. Runs from this repository: NumPy 2.3.5, Numba 0.63.1, SciPy 1.17.0. Runs from
  the `sga_isoster` root (`uv run --frozen --with-editable <this repository> --with numba`):
  NumPy 2.4.2, Numba 0.68.1; each printout names the isoster it imported (this repository's
  `isoster/`, version 1.7.0). `--frozen` left the `sga_isoster` lock file untouched.
- Other heavy processes throughout: two other users' Python jobs (about one core each,
  running 6 days 21 h and 8 h), a `node` process of ours (one core), and system services
  (`WindowServer`, `mediaanalysisd`, `mds_stores`, `suggestd`, the Dropbox helper).
- All runs were made one after another by `outputs/benchmark_session_b/b2/run_all.sh`, which
  wrote `uptime` and the ten busiest processes before and after each step
  (`<step>_load_before.txt`, `<step>_load_after.txt`) and checked the package before each.
  Nothing else of ours ran meanwhile, except a one-second CSV read during the spot check.
  Load averages (one minute) at the start and end of each step:

| step | time (CST) | load before → after |
|---|---|---|
| N7, g + r, default | 09:07:51–09:08:24 | 10.33 → 10.05 |
| N7, g + r, normalization off | 09:08:24–09:08:50 | 10.05 → 9.93 |
| N7, g + r + z, default | 09:08:50–09:09:30 | 9.93 → 10.30 |
| N7, g + r + z, normalization off | 09:09:30–09:10:09 | 10.30 → 10.88 |
| item 14, cubic read cost | 09:10:09–09:10:37 | 10.88 → 12.72 |
| docs/07 sweep | 09:10:37–09:11:10 | 12.72 → 11.99 |
| N5, spot check | 09:11:10–09:11:33 | 11.99 → 12.61 |
| N9, `sga_check.py fit 200` (8 processes, not a timing) | 09:11:33–09:12:32 | 12.61 → 12.42 |
| N9, `mock_truth_mb.py --noise` (not a timing) | 09:12:33–09:13:10 | 12.42 → 11.26 |
| N7 counterpart, 1.5.2 and 1.7.0 back to back | 09:13:51–09:16:10 | 9.86 → 10.42 |

Outputs: `outputs/benchmark_session_b/b2/` (one printout per step, the load files, the two
runner scripts and the small analysis scripts named below with their printouts).

## N7: joint multi-band fit against separate single-band fits

**Command** (from the `sga_isoster` root, `SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020
PYTHONPATH=scripts`; protocol of the part-2 record: 40 demo galaxies, variance maps on,
fastest of three runs per galaxy, one process):

```
uv run --frozen --with-editable <isoster> --with numba python \
    benchmarks/multiband_harmonics/timing_joint_vs_separate.py 40 g,r [band_noise_normalization=False]
```

and the same with `g,r,z`. Since `07a3422` the script passes extra `setting=value` arguments to
the joint fit only, so the separate single-band fits are the same in both runs. Since 1.7.0 the
joint fit divides each band by its noise scale by default (`band_noise_normalization=True`);
switching it off reproduces the 1.6.0 fit. Counterpart: an untouched export of the released
1.5.2 (`git archive 0c3066d`) and 1.7.0 timed back to back
(`outputs/benchmark_session_b/b2/run_counterpart.sh`). Table printed by
`outputs/benchmark_session_b/b2/n7_summary.py` (`n7_summary.txt`):

| run | joint fit, median | separate fits, median | joint / separate (16-84) | iterations joint / separate |
|---|---:|---:|---|---|
| part 2, released 1.5.1, g + r | 46.8 ms | 61.2 ms | 0.78 (0.70-0.83) | 17,422 / 47,232 |
| part 2, 1.5.2, g + r | 37.0 ms | 62.8 ms | 0.59 (0.55-0.67) | 17,422 / 47,232 |
| part 2, released 1.5.1, g + r + z | 57.0 ms | 89.4 ms | 0.64 (0.59-0.71) | 17,338 / 65,707 |
| part 2, 1.5.2, g + r + z | 42.2 ms | 89.2 ms | 0.49 (0.44-0.56) | 17,338 / 65,707 |
| **1.7.0 default, g + r** | **46.0 ms** | **78.9 ms** | **0.59 (0.54-0.64)** | 17,087 / 46,903 |
| 1.7.0 normalization off, g + r | 44.2 ms | 77.8 ms | 0.58 (0.54-0.63) | 16,946 / 46,903 |
| **1.7.0 default, g + r + z** | **52.8 ms** | **117.2 ms** | **0.45 (0.43-0.50)** | 17,080 / 65,366 |
| 1.7.0 normalization off, g + r + z | 54.5 ms | 117.5 ms | 0.45 (0.42-0.49) | 17,047 / 65,366 |
| counterpart, 1.5.2, g + r | 37.1 ms | 65.0 ms | 0.59 (0.53-0.65) | 17,422 / 47,232 |
| counterpart, 1.7.0, g + r | 46.4 ms | 78.8 ms | 0.60 (0.55-0.64) | 17,087 / 46,903 |
| counterpart, 1.5.2, g + r + z | 44.3 ms | 92.7 ms | 0.47 (0.44-0.56) | 17,338 / 65,707 |
| counterpart, 1.7.0, g + r + z | 54.9 ms | 114.7 ms | 0.46 (0.43-0.52) | 17,080 / 65,366 |

- **The ratio holds.** A joint fit takes 0.59 of the separate fits for g + r and 0.45 for
  g + r + z on 1.7.0 (0.59 and 0.49 on 1.5.2). With the normalization off: 0.58 and 0.45.
- **Both fits got slower, and it is the code.** Timed in the same session, 1.7.0 / 1.5.2 is
  1.25 (joint) and 1.21 (separate) for g + r, 1.24 and 1.24 for g + r + z; the 1.5.2 export
  reproduces its own record (37.1 against 37.0 ms). Switching the 1.7.0 normalization off does
  not remove the difference, so it comes from the changes between 1.5.2 and 1.6.0;
  `docs/10-multiband.md`, "Cost of the 1.6.0 mask and first-iteration changes", measured two
  of them together at +34.6 % on 12 SGA-2020 galaxies (g + r, masks and maps). Which change
  costs what in this run was not traced.
- **0.78.** It is the released 1.5.1, timed next to 1.5.2 in part 2 (the first speed record's
  0.76 was timed before 1.5.1's review-fix commits). It is history of the speed-up steps and is
  labelled as such in `docs/10-multiband.md`. No counterpart of it is needed now: the current
  claim is the 1.7.0 ratio, and the one comparison across versions that matters for it (did
  1.7.0 lose speed against 1.5.2, and is that the machine?) is answered by the counterpart runs
  above.

**Sentences changed.** `docs/10-multiband.md`, section renamed "Joint fit against separate
single-band fits (2026-12-05, 1.7.0)": two 1.7.0 rows added; "None is re-timed on 1.6.0"
replaced by the 1.7.0 description, the normalization-off times and the counterpart; the
iteration counts now "on 1.7.0, 17,087 for g + r against 46,903" (were 17,422 / 47,232, 1.5.x).
Part-2 record: note at the top. `docs/01-user-guide.md` ("about half the time for g, r, z
since 1.5.2") still holds (0.45) and is unchanged. Left for B8: the status-table row of
`docs/publication/README.md` and audit item T4.

## N5: SGA-2020 cubic spot check

**Command:** `uv run python benchmarks/sga2020/cubic_spot_check.py --repeats 2 --output
outputs/benchmark_session_b/b2/sga_spot_check` (the record's options: the default twelve
galaxies of `/Volumes/galaxy/isophote/sga2020/data/benchmark_sample1`, r band, best of two
timing repeats). Exactness check: `outputs/benchmark_session_b/b2/nan_masked_check.py`
(`nan_masked_check.txt`).

Data residual, RMS of `(image - model) / sigma`, median over galaxies; bilinear / cubic /
cubic with masked pixels set to NaN by hand (galaxies where cubic beats bilinear):

| region | 1.1.0 record (2026-10-12) | review re-run (1.5.3) | 1.6.0 re-run (`u7/.../live`) | 1.7.0 |
|---|---|---|---|---|
| inner | 1.266 / 1.215 / 1.224 (10 of 12) | 0.894 / 0.844 / 0.844 (9 of 12) | 0.894 / 0.845 / 0.845 (11 of 12) | 0.894 / 0.845 / 0.845 (11 of 12) |
| mid | 1.126 / 1.107 / 1.119 (7 of 12) | 1.084 / 1.078 / 1.078 (8 of 12) | 1.082 / 1.075 / 1.075 (6 of 12) | 1.082 / 1.079 / 1.079 (4 of 12) |
| outer | 0.920 / 0.920 / 0.919 (4 of 12) | 0.905 / 0.905 / 0.905 (4 of 12) | 0.906 / 0.907 / 0.907 (5 of 12) | 0.906 / 0.908 / 0.908 (4 of 12) |
| near mask | 1.628 / 1.616 / 1.607 (5 of 9) | 1.191 / 1.204 / 1.204 (1 of 9) | 1.264 / 1.227 / 1.227 (5 of 9) | 1.264 / 1.222 / 1.222 (5 of 9) |
| away from mask | 1.111 / 1.088 / 1.099 (7 of 12) | 1.072 / 1.061 / 1.061 (10 of 12) | 1.070 / 1.059 / 1.059 (7 of 12) | 1.070 / 1.062 / 1.062 (7 of 12) |

| quantity | 1.1.0 record | review (1.5.3) | 1.6.0 | 1.7.0 |
|---|---|---|---|---|
| non-zero stop codes, bilinear / cubic | 93 / 81 | 93 / 81 | 93 / 82 | 93 / 83 |
| inner zone, cubic - bilinear: median, RMS, median in sigma, beyond 3 sigma | +0.399 %, 1.05 %, 2.63, 48 % | +0.399 %, 1.05 %, 2.63, 48 % | +0.405 %, 1.07 %, 2.63, 48 % | +0.405 %, 1.07 %, 2.63, 48 % |
| NaN-by-hand - cubic, rings touching the mask: RMS, max | 1.96 %, 14.92 % (66 rings) | 1.96 %, 14.92 % (66 rings) | 0.00 %, 0.00 % (69 rings) | 0.00 %, 0.00 % (69 rings) |
| summed wall time bilinear / cubic (ratio) | 2.02 / 2.07 s (1.03) | 0.93 / 0.91 s (0.98) | 0.98 / 1.23 s (1.25) | 0.92 / 1.17 s (1.27) |

**What the `cubic_nan_masked` arm tests now.** The arm hands isoster an image in which every
masked pixel, and every pixel without coverage, is already NaN. Up to 1.5.x isoster read the
values under the mask, so the arm measured how much masked pixels (saturated stars, survey
edges) leak into the cubic spline of their neighbours: 1.96 % RMS on rings touching the mask.
Since 1.6.0 the fit itself sets masked pixels to NaN before every read, so plain cubic gets the
same treatment and the arm only repeats it by hand. The one thing it still adds is NaN on pixels
without coverage that the campaign mask misses: 7,535 pixels in IC2535, none in the other eleven
galaxies. On 1.7.0 the two arms agree to the last bit on all 694 matched rings (intensity,
geometry offsets and iteration counts; on the pre-1.6.0 tree `b0d815f`, 338 of 693), and the
residual columns are equal to three decimals in every region; the only differences anywhere are
in IC2535, at the eighth decimal or beyond (its outer-zone residual RMS 0.4952496156 against
0.4952496192). The arm is now a check that the fit's own blanking does what filling by hand did,
not a test of an alternative.

**Old against new.** The residuals fell between the 1.1.0 record and the review re-run with the
ring values unchanged (review item N5), so that drop comes from the model drawn from the
profile, not the fit. From 1.6.0 to 1.7.0 the inner and near-mask comparisons are unchanged
(cubic wins 11 of 12 and 5 of 9); in the mid zone cubic wins on 4 of 12 galaxies instead of 6,
its median residual 1.079 instead of 1.075 sigma. The 1.6.0 column is the U7 run of the 1.6.0
branch (2026-12-04); single-band fits have no noise normalization, and the small differences
from it (stop codes 82 / 83, the mid zone) were not traced. The cubic-default decision stands.

**Sentences changed.** `docs/04-architecture.md`, "SGA-2020 real-data spot check": a paragraph
on what the arm tests since 1.6.0 and the 1.7.0 numbers. Spot-check record: note at the top.
Left for B8: the status-table row of `docs/publication/README.md`.

## N9: small items

### Harmonic normalization factor on 200 SGA-2020 galaxies

**Command** (from the `sga_isoster` root): `uv run --frozen --with-editable <isoster> --with
numba python benchmarks/harmonic_gradient/sga_check.py fit 200
outputs/benchmark_session_b/b2/sga_check/sga200_1_7_0`, then `uv run python
benchmarks/harmonic_gradient/sga_check.py factor outputs/benchmark_session_b/b2/sga_check/sga200_1_7_0`.
The `factor` subcommand (new in `07a3422`) prints `|grad_harmonic| / |grad|` per zone from one
run, on the rings that store harmonics and have a relative gradient error below 0.1. The 1.4.0
figures came from `compare` of a 1.3.0 and a 1.4.0 run (stored harmonic before / after), equal
to that factor because `grad` was the same in both; `factor` on the archived 1.4.0 run
(`outputs/benchmark_harmonic_gradient/sga200_1_4_0`) reproduces the 1.4.0 table digit for digit.

| sma / R_ref | 1.4.0 rings | 1.4.0 p16 / median / p84 | 1.7.0 rings | 1.7.0 p16 / median / p84 |
|---|---:|---|---:|---|
| below 0.1 | 3441 | 0.980 / 1.031 / 1.094 | 3433 | 0.980 / 1.031 / 1.093 |
| 0.1 to 0.25 | 1752 | 1.076 / 1.148 / 1.229 | 1760 | 1.071 / 1.139 / 1.207 |
| 0.25 to 0.5 | 1378 | 1.081 / 1.169 / 1.313 | 1378 | 1.071 / 1.156 / 1.273 |
| 0.5 to 1 | 1007 | 1.097 / 1.217 / 1.419 | 1011 | 1.091 / 1.208 / 1.401 |
| 1 to 2 | 72 | 1.050 / 1.256 / 1.464 | 79 | 1.035 / 1.214 / 1.492 |
| all | 7650 | 1.000 / 1.098 / 1.230 | 7661 | 0.999 / 1.093 / 1.210 |

200 galaxies, 13,012 rings in both; 10,801 (1.4.0) and 10,781 (1.7.0) store harmonics. Beyond
0.1 R_ref the factor is slightly smaller on 1.7.0. 1.6.0 changed `grad` (both of its rings are
sigma-clipped); the change of the factor was not traced to it.

**Sentences changed.** The paraphrase "10 to 25 % too large" was already replaced by the printed
1.031 / 1.148-1.256 in U6 (`a99ca41`). Now: `docs/03-algorithm.md`, "Consequences", first bullet
(1.7.0 values, 1.4.0 values kept with their label, wording "smaller by the factor
`|grad_harmonic| / |grad|`"); `docs/technical/1.4.6-diagnostics-qa.md` §1.4.6.2 (1.7.0 values,
1.4.0 values labelled); harmonic-gradient record: note at the top.
`docs/publication/README.md` line 115 describes the 1.4.0 record with labelled 1.3.0 / 1.4.0
numbers and is unchanged. Left for B8: audit item HH5 ("1.15 to 1.26 ... session B should
re-measure").

### Zeroed ring-bands in `mock_truth_mb.py`

**Command:** `uv run python benchmarks/multiband_harmonics/mock_truth_mb.py --noise`
(`n9_mock_truth_mb.txt`; it exits 1 because some mocks miss the acceptance, as before).

- Noisy series (20 seeds per mock, sigma = I_e / 50 in g, r = 0.5 g): judged ring-bands stored as
  zero per mock (n = 1, 2, 4 at eps 0.3 and 0.6): **27, 47, 34, 40, 15, 10**, so **10 to 47**
  (1.5.0 record 25, 47, 29, 42, 8, 9, so 8 to 47; 9 to 47 in the review's 1.5.3 re-run). Median
  stored b4 / truth below slope 3: 0.986 to 1.016 over the six mocks and both bands (record:
  0.986 to 1.014).
- Noiseless grid: every row equals the 1.5.0 record except the six `shared, two radii` rows,
  which moved from 0.34-0.88 % to 0.52-0.98 % below slope 3 and from 1.00-2.41 % to 1.09-3.11 %
  for slopes 3 to 5; two more mocks (n = 1, both ellipticities) miss the 3-to-5 limit, so 18
  mocks are outside the acceptance (16 in the record). Re-running those rows with
  `band_noise_normalization=False` (`mock_shared_two_radii_check.py`,
  `mock_shared_two_radii_check.txt`) gives the record's numbers exactly, so the change is the
  1.7.0 normalization: in `shared` mode one shape is fitted for both bands, and on a noise-free
  mock each band's noise scale is read from the curvature of its profile, so the bands' weights
  in that shape change. Not a package defect: `docs/10-multiband.md` already advises passing
  `band_noise` or variance maps for noise-free mocks; this script passes neither. No judged ring
  lost its harmonics on the noiseless grid (0, as before).

**Sentences changed.** `docs/10-multiband.md`, "Gradient of the harmonic normalization": a
sentence on the 1.7.0 re-run (same numbers except `shared` with two radii: within 1.0 % and
3.1 %). Multi-band harmonics record: note at the top.

### `flux_scale_dependence.py` (5.0e-14)

Owned by unit B4 (spec: "mock tables, SGA fractions ... and 5.0e-14 re-measured"). Not run here;
the `docs/08-outer-regularization.md` text is left to B4.

### The 40x of `docs/index.md`

Already covered: commit `ac4c302` (U6) added the check "docs home page: median, IQR, slowest and
coverage" to `benchmarks/performance/check_speedup_claims.py`. Perturbing each number of the
`docs/index.md` sentence one at a time, the checker catches all seven (40, 30, 50, 13, 237, 243
and 6); the version and date label ("measured with isoster 1.1.0 on
2026-10-11, to be re-measured on 1.6.0") is not checked. The value and its label are unit B3's
(spec: "`check_speedup_claims.py` checks the version label"). No change here.

## Cubic ring read in multi-band fits (`docs/10-multiband.md`, item 14)

The numbers had no script. The fixture that reproduces them is the PSF-convolved n = 2 Sersic of
`tests/multiband/test_sampling_interpolation_mb.py` (300 x 300 px, PSF sigma 1.5 px, noise 1,
geometry of that test). New script `benchmarks/multiband_speed/cubic_read_cost.py` (`07a3422`):

```
uv run python benchmarks/multiband_speed/cubic_read_cost.py --rounds 15
```

(output `item14_cubic_read_cost.txt`; whole fits in 15 rounds, each running every case once in
alternating order, after one untimed call of each; prefilter median of 21 calls; ring reads
median of 9 blocks of 2,000 calls).

| number | old (1.1.1, commit `d8e5a19`, no script) | 1.7.0 |
|---|---|---|
| prefilter, 2 bands of 500 px | 10 ms | 9.98 ms |
| prefilter, 5 bands of 500 px | 24 ms | 24.02 ms |
| prefilter, one band of 500 px | — | 4.51 ms |
| stack of one image against single-band, bilinear multi-band read vs cubic single-band | 1.0 % RMS, 2.5 % worst | 1.009 % RMS, 2.549 % worst |
| the same, cubic on both sides | 0.05 % RMS | 0.00008 % RMS, 0.00053 % worst |
| the same, bilinear on both sides | — | 0.00015 % RMS |
| single-band fit, bilinear → cubic | 53 → 59 ms | 26.1 → 31.0 ms (1.190) |
| B = 2 fit, bilinear → cubic | 115 → 121 ms | 33.6 → 39.4 ms (1.172) |
| B = 5 fit, bilinear → cubic | 195 → 204 ms (5 %) | 47.6 → 58.9 ms (1.264) |
| one ring, cubic / bilinear read | 2.6 to 4.4 (1.7–13 µs) | 2.68 to 4.44 (cubic 1.64 to 26.11 µs; sma 10 to 120 px, 2 or 5 bands) |

The fixture reproduces the old prefilter and agreement figures, so it is probably the one they
were measured on; the old fit times (two to four times the 1.7.0 bilinear times) came from code
before the compiled iterations of 1.4.1 and 1.5.1. The comparison still makes sense; what changed
is the share: the prefilter takes what it took in 1.1.1 (9.98 and 24.02 ms against 10 and 24 ms)
while the fits take a half to a quarter of their 1.1.1 time, so the cubic read now adds 17 to
26 % to a fit on this fixture instead of 5 %. The agreement with cubic reads on both sides is now
at the level of rounding.

**Sentences changed.** `docs/10-multiband.md` item 14: every number replaced by the printed 1.7.0
value with its version and script; "measured on an idle machine" replaced by "medians of 15
alternating rounds on a shared machine"; "(5 %)" replaced by the ratios, with the 1.1.1 figure
kept and labelled.

## `docs/07-lsb-features.md`, section 5.2 (drift and runtime tables)

**Command:**

```
uv run python examples/example_hsc_edgecases/run_lsb_mode_sweep.py \
    --arms baseline_std A_std A_ea A_isofit --no-qa --repeats 5 \
    --output-dir outputs/benchmark_session_b/b2/lsb_sweep
```

`--output-dir` and `--repeats` are new in `07a3422` (the old sweep in
`outputs/example_hsc_edgecases/lsb_mode_sweep/` is untouched); with `--repeats 5` each arm fits
the first galaxy once untimed, then every galaxy five times, and the median is kept. The `B` arms
use options removed in 1.3.0 and were not run. Tables printed by
`outputs/benchmark_session_b/b2/lsb_sweep_tables.py` (`lsb_sweep_tables.txt`); the identity of
the locked and free fits inside the lock radius by `lsb_prelock_identity_check.py`
(`lsb_prelock_identity_check.txt`).

Pre-lock combined drift (px), old table (code before 1.3.0) against 1.7.0:

| galaxy | baseline | A_std | A_ea | A_isofit |
|---|---|---|---|---|
| 10140088 | 2.53 → 12.77 | 2.53 → 3.27 | 3.69 → 4.55 | 3.18 → 4.90 |
| 10140002 | 5.52 → 16.62 | 5.52 → 8.82 | 6.72 → 4.36 | 15.23 → 40.55 |
| 10140006 | 7.62 → 39.48 | 7.62 → 7.84 | 6.36 → 16.46 | 4.41 → 6.72 |
| 10140009 | 8.13 → 12.52 | 7.78 → 12.52 | 7.66 → 10.91 | 5.24 → 23.82 |
| 10140056 | 1.71 → 6.82 | 1.71 → 1.63 | 0.88 → 2.88 | 1.49 → 4.97 |
| 10140093 | 4.96 → 8.02 | 2.04 → 1.78 | 1.74 → 1.60 | 4.35 → 0.91 |

Runtime, sum over 6 galaxies: baseline_std 2.0 → 1.260 s, A_std 2.1 → 1.116 s, A_ea 2.2 → 1.526 s,
A_isofit 2.3 → 1.874 s (old: one fit each, version not recorded; new: medians of 5). Ratios on
1.7.0: lock 0.89 of the free fit; eccentric anomaly 1.37 and in-loop ISOFIT 1.68 of `A_std`.

- Inside the lock radius the `A_std` rings equal the free fit's to the last bit on all six
  galaxies, so `A_std` is the free fit's drift up to the lock radius and the baseline column
  (all outward rings, the free fit has no lock) is larger wherever the free fit wanders beyond
  it: on 1.7.0 on five of six galaxies (on the old code on two).
- In-loop ISOFIT remains the regression case: 40.55 against 8.82 px on 10140002 (old 15.23
  against 5.52).

**Sentences changed.** Section 5.2 rewritten: both tables replaced by the 1.7.0 ones (the drift
table gains the lock radius and the definition of the metric; the runtime table gains ratios);
"A alone does not meaningfully reduce pre-lock drift" replaced by "the lock does not change the
fit before it" with the evidence and what the gap between the columns means; "pre-lock drift
triples (5.52 → 15.23 px)" replaced by the 1.7.0 figures with the old ones labelled; "lock adds
~5 %, eccentric anomaly ~5-10 %, ISOFIT ~10-20 %" replaced by 0.89, 1.37 and 1.68, with the old
figures labelled as unarchived and pre-1.3.0. Left for B8: audit item HH2 (quotes
5.52 → 15.23).

## Gates

- `uv run --extra docs sphinx-build -E -W --keep-going -b html docs _build/html`: succeeded.
- `uv run python benchmarks/draft_timings/check_draft_numbers.py`: 69/69.
- `uv run python benchmarks/performance/check_speedup_claims.py`: 12/12.
