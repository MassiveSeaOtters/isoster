# Three-way timing on isoster 1.7.0: isoster, photutils and AutoProf (2026-12-08)

Session B, unit B7 (review item N1b of `docs/archive/review-pre-drafting-2026-12-03.md`;
`docs/specs/2026-12-05-session-b-evidence.md`, including its amendment of 2026-12-08). isoster
1.7.0, package code at git `7f72433`; campaign scripts at git `5484cd5`. This record supersedes
`docs/publication/three-way-timing-benchmark-reference.md` (isoster 1.0.0, August 2026) as the
source of the three-way ratios; the August record stays as the result for isoster 1.0.0 and
for the design of the benchmark (fixtures, what is timed, timing fields, thread controls).

**Result.** On a shared 20-core workstation (1-minute load 3.89-8.31, 5-95 % of the run),
isoster 1.7.0 with its default (cubic) read was faster than photutils and AutoProf in every
matched condition. Median ratio over conditions, full fit: **57.56** for photutils / isoster
(18.21-126.08) and **78.76** for AutoProf / isoster (18.00-175.84); August's isoster 1.0.0 gave
37.33 and 63.01. With isoster's bilinear read, as in 1.0.0: 76.82 and 122.18. In the fixed-ring
test (below) the default read is only **3.66** times faster than photutils (1.67-5.91), against
19.06 with the bilinear read and 29.90 for isoster 1.0.0 in August. With the default read the
medians over conditions agree within 10 % between the three sessions and between the quieter
and busier half of the run; with the bilinear read photutils / isoster spreads more (session
values 77.31-85.94). 58 of the 220 single-condition ratios do not meet the 10 % agreement rule
and are marked. The operating system changed between August and this run (below), so
comparisons with August mix the isoster version, the OS and the load.

**In the paper.** Only the full fit is quoted (`docs/publication/latex/sections/timing-benchmark.tex`;
user decision of 2026-12-09). The fixed-ring test reads five prescribed rings per call, which is
not how isoster is normally used, and a per-call cost of the default read dominates it; its
numbers stay here.

## What the two tests measure

- **Full fit** (`end_to_end`): each tool starts from the same centre, ellipticity, position angle
  and first semi-major axis and fits its own isophotes with its own radial grid, clipping,
  interpolation and stopping rule; writing the output is included. This is what a user runs.
- **Fixed rings** (`fixed_aperture`): forced photometry. All three tools get the same five
  ellipses (centre, ellipticity, position angle, semi-major axis) and only read the image along
  them: the mean intensity per ring and, with H on, the third- and fourth-order harmonics.
  Nothing is fitted. In isoster this is the template (forced) mode. With only five rings per
  call, a cost paid once per call weighs heavily.

The 44 conditions per tool (six synthetic Sérsic fixtures, Gaussian noise or none, harmonics
off or on), the timing field `fit_plus_harness_s` and the AutoProf worker harness are those of
the August record. New in this run: isoster is timed twice, `isoster` (its defaults, cubic read
since 1.1.0) and `isoster_bilinear` (`sampling_interpolation='bilinear'`, the 1.0.0 read).

## What was run

```
benchmarks/timing/launch_stage4_session_b.sh
# = git archive of 5484cd5 into RUN/source, then, detached (nohup caffeinate -i):
/Users/shuang/Dropbox/work/project/otters/isoster/.venv/bin/python RUN/source/benchmarks/timing/run_stage4_campaign.py \
    --output RUN/campaign --autoprof-python ~/.venvs/isoster_autoprof_py310/bin/python \
    --shared-machine-policy RUN/source/benchmarks/timing/shared_machine_policy.json
# RUN = /Users/shuang/.cache/isoster/stage4_session_b_1_7_0
uv run python benchmarks/timing/summarize_stage4_three_way.py RUN/campaign/stage4_timing_summary.json \
    --august /Users/shuang/.cache/isoster/stage4_campaign_20260826/stage4_timing_summary.json \
    --json outputs/benchmark_timing/three_way_1_7_0.json \
    --markdown outputs/benchmark_timing/three_way_1_7_0_tables.md
uv run python benchmarks/timing/summarize_stage4_three_way.py \
    /Users/shuang/.cache/isoster/stage4_campaign_20260826/stage4_timing_summary.json   # August check
uv run python benchmarks/timing/summarize_stage4_wall_time.py RUN/campaign
```

- **Plan.** `benchmarks/timing/frozen_stage3_parameters_v2.json`, fingerprint
  `6147537532ef61fe` (amends August's `aa979185be5dbab4` only by adding `isoster_bilinear`):
  176 arms, 3 sessions x 25 repetitions, 13200 records, 280950 timed calls. Stage 1 contract
  unchanged (fingerprint `9ef0ed6848bab39b`).
- **Machine rules.** `benchmarks/timing/shared_machine_policy.json` (decided by the user on
  2026-12-08, because a quiet machine cannot be had here): start when the median of 30 load
  readings over 5 minutes is at most 12; agent sessions and other users' work allowed; every
  10 s the load and the five busiest processes recorded; only a thermal warning stops a session.
  Our own heavy work was not run during the campaign.
- **Provenance** (the summary's `provenance` block). isoster 1.7.0 imported from
  `RUN/source/isoster/__init__.py`, default `sampling_interpolation` cubic; source commit
  `5484cd5f2eef9758fd3d9f3f3b32fdd89f32d7fc` (`SOURCE_COMMIT` of the `git archive` export);
  Python 3.12.11 (the repository's `.venv`), NumPy 2.3.5, SciPy 1.17.0, Astropy 7.2.0,
  photutils 2.3.0, Numba 0.63.1, llvmlite 0.46.0; thread limits 1 for MKL, OpenBLAS, OMP,
  NumExpr and vecLib. AutoProf 1.3.4 with Python 3.10.22 and NumPy 1.26.4 (`~/.venvs/isoster_autoprof_py310`; August
  had Python 3.10.21). Interpreter
  calibration (AutoProf / project Python on the same CPU workload): 0.747 (August 0.787);
  reported, not applied.
- **Machine.** Mac13,2 (Mac Studio, Apple M1 Ultra: 16 performance and 4 efficiency cores),
  macOS 27.2.1 (Python's `platform.platform()` and `sw_vers` on 2026-12-09; the campaign summary
  does not record the OS), shared with other users. **The OS changed before this run:** August
  ran on macOS 15.7.3 (August record), and so did session B on 2026-12-05 (the environments
  saved by units B1, B2 and B3 record `macOS-15.7.3-arm64-arm-64bit`); the machine was restarted
  on 2026-12-06 at 10:52 CST, presumably for the upgrade. Found by the independent check (B9).
- **Outcome.** First attempt, all three sessions clean; 13200 records retained, all 13200
  timing-eligible (ran, reached the radial-coverage rule, no thermal warning); 0
  accuracy-evaluation exceptions.

## Load and wall time

Times in UTC (the machine's clock reads CST = UTC-6).

| When | 1-minute load | Source |
|---|---|---|
| launch, 10:00:52 | 4.54 / 4.27 / 4.27 (1, 5, 15 min) | `launch.log` |
| start baseline, 30 readings over 5 min | median 4.00, range 3.41-5.07 | `campaign/baseline.json` |
| during the sessions, 3135 readings | median 5.37, middle half 4.74-6.27, 5-95 % 3.89-8.31; none above 15 | the attempt's trace |
| end, 18:55 | 5.46 / 5.08 / 5.19 | `launch.log` |

Busiest processes: at the start the Wi-Fi service (`airportd`), Dropbox's file provider and the
window server; at the end macOS's suggestions service `suggestd` (stuck at about one core
since 2026-12-06), the window server, the terminal, and another user's Antigravity editor.
During the run the five busiest most often included the window server, Python processes (the
campaign's own among them), `suggestd`, the other user's Antigravity editor, the terminal and
macOS's media analysis service.

The sessions were monitored from 10:05:47 to 18:55:27 UTC, 8.828 h:

| Session | Records | Wall s | Timed s | Untimed s |
|---|---:|---:|---:|---:|
| 0 | 4400 | 10632.1 | 7614.5 | 3017.6 |
| 1 | 4400 | 10795.0 | 7721.5 | 3073.5 |
| 2 | 4400 | 10352.7 | 7400.1 | 2952.6 |

| Scope | Tool | Timed calls | Timed h |
|---|---|---:|---:|
| full fit | AutoProf | 1800 | 2.927 |
| full fit | photutils | 1800 | 2.360 |
| full fit | isoster | 3375 | 0.079 |
| full fit | isoster bilinear | 3375 | 0.061 |
| fixed rings | AutoProf | 1800 | 0.318 |
| fixed rings | photutils | 8100 | 0.050 |
| fixed rings | isoster | 130350 | 0.465 |
| fixed rings | isoster bilinear | 130350 | 0.056 |

## Main result

Each ratio is formed within one condition (the median of the numerator tool's 75 records over
the median of the denominator tool's), then summarized over the conditions; this is the August
definition. "Settled": the ratio's three session values and its values from the quieter and the
busier half of the rounds agree within 10 % (largest / smallest - 1).

| Test | Ratio | Conditions | Min | Median | Max | Settled | August (isoster 1.0.0) |
|---|---|---:|---:|---:|---:|---:|---:|
| full fit | photutils / isoster | 24 | 18.21 | **57.56** | 126.08 | 16 | 37.33 |
| full fit | photutils / isoster bilinear | 24 | 21.33 | 76.82 | 217.97 | 12 | |
| full fit | AutoProf / isoster | 24 | 18.00 | **78.76** | 175.84 | 16 | 63.01 |
| full fit | AutoProf / isoster bilinear | 24 | 20.99 | 122.18 | 274.16 | 11 | |
| full fit | AutoProf / photutils | 24 | 0.98 | 1.29 | 2.53 | 23 | 1.31 |
| fixed rings | photutils / isoster | 20 | 1.67 | **3.66** | 5.91 | 19 | 29.90 |
| fixed rings | photutils / isoster bilinear | 20 | 8.07 | 19.06 | 32.10 | 14 | |
| fixed rings | AutoProf / isoster | 20 | 33.52 | **38.69** | 57.70 | 20 | 341.18 |
| fixed rings | AutoProf / isoster bilinear | 20 | 73.14 | 221.91 | 659.15 | 12 | |
| fixed rings | AutoProf / photutils | 20 | 8.88 | 11.46 | 20.84 | 19 | 12.18 |

The same median over conditions, computed from each session alone and from the quieter and the
busier half of the rounds (each condition's 75 rounds split at their median load):

| Test | Ratio | Session 0 | Session 1 | Session 2 | Quieter half | Busier half |
|---|---|---:|---:|---:|---:|---:|
| full fit | photutils / isoster | 57.28 | 62.48 | 58.34 | 57.65 | 57.13 |
| full fit | photutils / isoster bilinear | 77.31 | 85.94 | 80.40 | 82.22 | 76.22 |
| full fit | AutoProf / isoster | 77.93 | 80.88 | 77.30 | 79.18 | 77.96 |
| full fit | AutoProf / isoster bilinear | 118.14 | 129.73 | 128.70 | 121.57 | 125.84 |
| full fit | AutoProf / photutils | 1.30 | 1.27 | 1.28 | 1.26 | 1.30 |
| fixed rings | photutils / isoster | 3.67 | 3.69 | 3.67 | 3.68 | 3.72 |
| fixed rings | photutils / isoster bilinear | 19.42 | 19.89 | 18.90 | 18.80 | 19.09 |
| fixed rings | AutoProf / isoster | 38.73 | 40.41 | 38.56 | 38.83 | 39.91 |
| fixed rings | AutoProf / isoster bilinear | 224.59 | 224.84 | 217.09 | 224.44 | 219.52 |
| fixed rings | AutoProf / photutils | 11.52 | 11.80 | 11.35 | 11.44 | 11.67 |

The script reproduces the August table from the August summary (29.90, 37.33, 63.01, 12.18,
1.31 and the ranges; it prints 341.17 where the August record has 341.18, because the record
averaged the two middle values after rounding them, 268.02 and 414.33; unrounded 341.1745).

## The shared machine: how much it cost, and where the spread comes from

**Slowdown against August.** photutils 2.3.0 and AutoProf 1.3.4 are the same as in August, so
their medians now against August's show what changed around them: the load (August's sessions
ran at a median load of 3.25, at most 8.87) and the operating system (macOS 15.7.3 then, 27.2.1
now), which this run cannot separate (per arm, this run / August):

| Test | Tool | Arms | Min | Median | Max |
|---|---|---:|---:|---:|---:|
| full fit | photutils | 24 | 1.010 | 1.042 | 1.227 |
| full fit | AutoProf | 24 | 0.966 | 1.039 | 1.111 |
| fixed rings | photutils | 20 | 1.009 | 1.068 | 1.108 |
| fixed rings | AutoProf | 20 | 0.995 | 1.014 | 1.028 |

**Spread between sessions.** For each arm, the spread of its three session medians
(largest / smallest - 1), summarized over the tool's arms; the same script on August's data in
the right-hand columns:

| Test | Tool | Median | Max | August median | August max |
|---|---|---:|---:|---:|---:|
| full fit | isoster | 17.8 % | 51.9 % | 1.9 % | 4.6 % |
| full fit | isoster bilinear | 21.5 % | 58.7 % | | |
| full fit | photutils | 7.8 % | 29.6 % | 0.6 % | 1.3 % |
| full fit | AutoProf | 7.4 % | 29.9 % | 2.9 % | 6.6 % |
| fixed rings | isoster | 3.9 % | 14.2 % | 1.3 % | 4.0 % |
| fixed rings | isoster bilinear | 5.7 % | 44.6 % | | |
| fixed rings | photutils | 8.6 % | 14.5 % | 0.8 % | 4.3 % |
| fixed rings | AutoProf | 2.1 % | 4.6 % | 0.4 % | 1.4 % |

(The August record's own session table uses a different width, so its figures differ slightly
from these.) Of the 58 unsettled single-condition ratios, 50 fail only on the session values, 8
on both the session values and the load halves, and none on the load halves alone. A look at the
records in 20-minute stretches (exploratory, not archived) showed the cause: over stretches of
tens of minutes all four tools ran faster or slower together, isoster's short full fits more
than the others, and the 1-minute load average followed this only loosely. Within a condition
the tools run back to back, so the drift largely cancels in the ratio; across sessions it does
not. Hence the headline medians with the default read agree between sessions and load halves
while some single conditions do not; with the bilinear read, photutils / isoster varies 11.2 %
between sessions (77.31-85.94), above the 10 % rule.

## Fixed rings: why the default read is slow there

On the largest image (1921 x 1921 px, Gaussian noise, H off) one fixed-ring call took
71.666 ms with the default (cubic) read, 3.838 ms with the bilinear read, and 0.939 ms for
isoster 1.0.0 in August; photutils took 121.387 ms. The cubic cost grows with the image, not
with the five rings (1.752 ms on the compact fixture, 18.668 ms at 961 px), so it looks like a
per-call preparation of the whole image for cubic reading; this has not been profiled. The
bilinear forced path is also slower than 1.0.0 (3.838 against 0.939 ms on the largest image,
0.600 against 0.493 ms on the compact one), as noted in `docs/agent/future.md` item 9. Both are
package questions for after session B (the package is frozen here). For users the full fit is
the relevant number; a forced-photometry run over a whole profile reads many more than five
rings per call.

## Accuracy (descriptive, as in August)

Accuracy does not enter timing eligibility. Records that passed every applicable frozen accuracy
check (intensity; harmonics with H on; geometry in the full fit), counted with

```
python -c "import json,collections as c; s=json.load(open('RUN/campaign/stage4_timing_summary.json')); \
print(c.Counter((r['scope'],r['tool'],r['headline_eligible']) for r in s['records']))"
```

| Test | isoster | isoster bilinear | photutils | AutoProf |
|---|---:|---:|---:|---:|
| fixed rings (of 1500 each) | 1350 | 600 | 0 | 375 |
| full fit (of 1800 each) | 0 | 0 | 0 | 0 |

In the fixed-ring test the cubic read passes the intensity check on 1350 records and the
bilinear read on 600. In the full fit no record of any tool passes every check, as in August
(the intensity check fails for all four; geometry passes on 1650 of 1800 records for each
isoster read and 900 for photutils, none for AutoProf).

## Per-condition tables

Printed by `summarize_stage4_three_way.py --markdown`. Each time cell: median over the 75
records [lowest, highest session median]. I = isoster (default read), Ib = isoster bilinear,
P = photutils, A = AutoProf. `*`: not settled.

### Fixed rings (times in ms)

| Fixture | Noise | H | isoster | isoster_bilinear | photutils | autoprof | P/I | P/Ib | A/I | A/Ib | A/P |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sersic_n2_compact` | Gaussian | off | 1.752 [1.702, 1.765] | 0.600 [0.582, 0.607] | 10.325 [10.114, 10.385] | 101.088 [99.970, 101.898] | 5.89 | 17.21 | 57.70 | 168.45 | 9.79 |
| `sersic_n2_compact` | Gaussian | on | 2.610 [2.537, 2.636] | 1.389 [1.350, 1.405] | 11.202 [11.035, 11.327] | 102.031 [101.237, 102.649] | 4.29 | 8.07 | 39.09 | 73.46 | 9.11 |
| `sersic_n2_compact` | noiseless | off | 1.742 [1.688, 1.752] | 0.596 [0.579, 0.600] | 10.298 [10.081, 10.429] | 99.700 [99.172, 100.088] | 5.91 | 17.28 | 57.23 | 167.29 | 9.68 |
| `sersic_n2_compact` | noiseless | on | 2.593 [2.523, 2.609] | 1.378 [1.335, 1.400] | 11.186 [11.025, 11.227] | 100.769 [100.522, 101.181] | 4.31 | 8.12 | 38.87 | 73.14 | 9.01 |
| `sersic_n4_extended` | Gaussian | off | 2.685 [2.623, 2.706] | 0.707 [0.695, 0.722] | 15.409 [15.173, 15.467] | 145.728 [144.716, 146.601] | 5.74 | 21.80 | 54.27 | 206.15 | 9.46 |
| `sersic_n4_extended` | Gaussian | on | 3.644 [3.554, 3.679] | 1.571 [1.534, 1.579] | 16.430 [16.220, 16.584] | 146.382 [145.196, 147.874] | 4.51 | 10.46 | 40.17 | 93.16 | 8.91 |
| `sersic_n4_extended` | noiseless | off | 2.665 [2.621, 2.679] | 0.703 [0.691, 0.715] | 15.374 [15.100, 15.451] | 144.394 [143.583, 146.147] | 5.77 | 21.86 | 54.18 | 205.28 | 9.39 |
| `sersic_n4_extended` | noiseless | on | 3.630 [3.568, 3.656] | 1.574 [1.531, 1.584] | 16.449 [16.105, 16.525] | 146.035 [145.123, 147.417] | 4.53 | 10.45 | 40.23 | 92.77 | 8.88 |
| `size_ladder_1921` | Gaussian | off | 71.666 [70.514, 74.285] | 3.838 [3.034, 4.003] | 121.387 [111.606, 127.799] | 2529.728 [2476.449, 2574.054] | 1.69 | 31.63* | 35.30 | 659.15* | 20.84* |
| `size_ladder_1921` | Gaussian | on | 73.851 [73.065, 74.895] | 5.809 [4.768, 6.067] | 123.101 [116.917, 131.087] | 2529.322 [2476.452, 2580.544] | 1.67 | 21.19* | 34.25 | 435.41* | 20.55 |
| `size_ladder_1921` | noiseless | off | 71.457 [71.011, 72.788] | 3.822 [3.665, 4.041] | 122.670 [119.120, 128.972] | 2507.882 [2492.350, 2541.808] | 1.72 | 32.10* | 35.10 | 656.19* | 20.44 |
| `size_ladder_1921` | noiseless | on | 74.286 [73.060, 75.955] | 5.974 [5.283, 6.141] | 124.492 [115.657, 131.771] | 2489.705 [2447.258, 2558.809] | 1.68* | 20.84 | 33.52 | 416.76* | 20.00 |
| `size_ladder_481` | Gaussian | off | 5.140 [4.739, 5.202] | 0.825 [0.798, 0.841] | 20.131 [18.715, 20.461] | 236.544 [231.851, 238.987] | 3.92 | 24.42 | 46.02 | 286.89 | 11.75 |
| `size_ladder_481` | Gaussian | on | 6.258 [5.703, 6.510] | 1.762 [1.603, 1.855] | 21.332 [19.623, 22.198] | 239.785 [232.318, 242.313] | 3.41 | 12.10 | 38.32 | 136.05* | 11.24 |
| `size_ladder_481` | noiseless | off | 5.156 [5.061, 5.208] | 0.812 [0.789, 0.837] | 20.213 [19.807, 20.352] | 236.173 [232.916, 239.272] | 3.92 | 24.88 | 45.81 | 290.71 | 11.68 |
| `size_ladder_481` | noiseless | on | 6.273 [5.675, 6.306] | 1.756 [1.604, 1.795] | 21.296 [19.693, 21.573] | 236.500 [229.925, 238.559] | 3.39 | 12.13 | 37.70 | 134.67 | 11.11 |
| `size_ladder_961` | Gaussian | off | 18.668 [17.431, 19.130] | 1.616 [1.183, 1.710] | 47.799 [43.518, 49.335] | 714.114 [702.687, 725.850] | 2.56 | 29.59* | 38.25 | 442.03* | 14.94 |
| `size_ladder_961` | Gaussian | on | 20.198 [18.986, 20.718] | 3.012 [2.471, 3.081] | 49.248 [44.328, 50.483] | 715.938 [701.422, 729.506] | 2.44 | 16.35* | 35.45 | 237.67* | 14.54 |
| `size_ladder_961` | noiseless | off | 18.298 [17.404, 18.564] | 1.476 [1.365, 1.645] | 46.540 [43.435, 47.340] | 704.600 [697.212, 713.146] | 2.54 | 31.53* | 38.51 | 477.31* | 15.14 |
| `size_ladder_961` | noiseless | on | 19.960 [18.913, 20.201] | 2.899 [2.872, 3.019] | 48.194 [45.026, 49.062] | 701.021 [693.238, 703.696] | 2.41 | 16.62 | 35.12 | 241.80 | 14.55 |

### Full fit (times in s)

| Fixture | Noise | H | isoster | isoster_bilinear | photutils | autoprof | P/I | P/Ib | A/I | A/Ib | A/P |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sersic_n2_compact` | Gaussian | off | 0.019 [0.017, 0.020] | 0.015 [0.013, 0.015] | 2.347 [2.318, 2.492] | 2.969 [2.821, 3.227] | 124.89* | 155.77 | 157.97 | 197.03 | 1.26 |
| `sersic_n2_compact` | Gaussian | on | 0.043 [0.036, 0.046] | 0.039 [0.033, 0.041] | 2.361 [2.343, 2.525] | 3.073 [2.873, 3.278] | 55.09* | 60.50* | 71.71* | 78.75* | 1.30 |
| `sersic_n2_compact` | noiseless | off | 0.018 [0.016, 0.019] | 0.015 [0.013, 0.016] | 1.411 [1.337, 1.441] | 3.237 [3.075, 3.384] | 76.69 | 93.14 | 175.84 | 213.57 | 2.29 |
| `sersic_n2_compact` | noiseless | on | 0.042 [0.037, 0.046] | 0.038 [0.033, 0.041] | 1.407 [1.348, 1.481] | 3.240 [3.091, 3.425] | 33.36* | 37.10* | 76.79* | 85.40* | 2.30 |
| `sersic_n4_extended` | Gaussian | off | 0.032 [0.030, 0.040] | 0.018 [0.017, 0.022] | 2.734 [2.306, 2.989] | 4.753 [4.624, 5.900] | 86.39 | 153.19 | 150.18 | 266.32 | 1.74 |
| `sersic_n4_extended` | Gaussian | on | 0.064 [0.061, 0.073] | 0.050 [0.047, 0.057] | 2.712 [2.302, 2.826] | 4.653 [4.488, 5.401] | 42.22 | 53.86 | 72.43 | 92.40 | 1.72 |
| `sersic_n4_extended` | noiseless | off | 0.030 [0.027, 0.032] | 0.017 [0.015, 0.017] | 1.809 [1.737, 1.877] | 4.573 [4.376, 4.642] | 60.03 | 108.47 | 151.72 | 274.16 | 2.53 |
| `sersic_n4_extended` | noiseless | on | 0.061 [0.054, 0.065] | 0.048 [0.040, 0.051] | 1.822 [1.748, 1.891] | 4.507 [4.348, 4.663] | 30.04* | 38.19* | 74.33* | 94.47* | 2.47 |
| `size_ladder_1921` | Gaussian | off | 0.133 [0.129, 0.138] | 0.050 [0.046, 0.055] | 10.965 [10.852, 11.181] | 11.093 [10.955, 11.293] | 82.56 | 217.97* | 83.52 | 220.50* | 1.01 |
| `size_ladder_1921` | Gaussian | on | 0.605 [0.596, 0.614] | 0.519 [0.502, 0.536] | 11.067 [10.959, 11.169] | 10.891 [10.763, 11.288] | 18.29 | 21.33 | 18.00 | 20.99 | 0.98 |
| `size_ladder_1921` | noiseless | off | 0.137 [0.134, 0.142] | 0.053 [0.050, 0.057] | 11.147 [10.865, 11.358] | 11.243 [10.834, 11.594] | 81.11 | 210.48 | 81.81 | 212.30* | 1.01 |
| `size_ladder_1921` | noiseless | on | 0.607 [0.577, 0.621] | 0.516 [0.486, 0.536] | 11.055 [10.751, 11.260] | 11.147 [11.069, 11.490] | 18.21 | 21.41 | 18.37 | 21.59 | 1.01 |
| `size_ladder_481` | Gaussian | off | 0.030 [0.026, 0.035] | 0.022 [0.019, 0.025] | 3.822 [3.595, 4.457] | 4.312 [3.877, 5.035] | 126.08 | 176.72 | 142.25 | 199.38 | 1.13 |
| `size_ladder_481` | Gaussian | on | 0.079 [0.063, 0.096] | 0.071 [0.053, 0.083] | 3.714 [3.569, 4.100] | 4.169 [3.833, 4.862] | 46.76* | 52.43* | 52.48* | 58.85* | 1.12* |
| `size_ladder_481` | noiseless | off | 0.029 [0.028, 0.030] | 0.021 [0.021, 0.021] | 2.676 [2.593, 2.693] | 4.324 [4.254, 4.396] | 91.51 | 126.17 | 147.87 | 203.88 | 1.62 |
| `size_ladder_481` | noiseless | on | 0.082 [0.077, 0.095] | 0.072 [0.069, 0.083] | 2.688 [2.602, 3.101] | 4.317 [4.121, 4.802] | 32.80 | 37.54 | 52.67 | 60.29 | 1.61 |
| `size_ladder_961` | Gaussian | off | 0.055 [0.050, 0.056] | 0.031 [0.026, 0.032] | 5.458 [5.135, 5.559] | 5.932 [5.706, 5.992] | 98.74 | 177.20* | 107.32 | 192.60* | 1.09 |
| `size_ladder_961` | Gaussian | on | 0.200 [0.183, 0.211] | 0.174 [0.153, 0.185] | 5.480 [5.256, 5.545] | 6.047 [5.808, 6.225] | 27.39 | 31.56* | 30.22 | 34.83* | 1.10 |
| `size_ladder_961` | noiseless | off | 0.055 [0.048, 0.056] | 0.031 [0.026, 0.032] | 5.294 [4.925, 5.335] | 6.356 [6.129, 6.391] | 97.06 | 172.84* | 116.54* | 207.53* | 1.20 |
| `size_ladder_961` | noiseless | on | 0.198 [0.152, 0.209] | 0.177 [0.133, 0.186] | 5.344 [4.930, 5.374] | 6.100 [5.921, 6.368] | 26.95* | 30.15* | 30.77* | 34.42* | 1.14 |
| `wide_canvas_961` | Gaussian | off | 0.051 [0.046, 0.052] | 0.028 [0.024, 0.029] | 3.114 [2.959, 3.158] | 4.135 [3.928, 4.233] | 60.80 | 112.88* | 80.73 | 149.90* | 1.33 |
| `wide_canvas_961` | Gaussian | on | 0.086 [0.076, 0.090] | 0.069 [0.058, 0.074] | 3.111 [2.976, 3.162] | 4.154 [4.024, 4.269] | 36.12* | 44.82* | 48.22* | 59.84* | 1.34 |
| `wide_canvas_961` | noiseless | off | 0.052 [0.050, 0.052] | 0.029 [0.027, 0.030] | 5.448 [5.306, 5.469] | 6.968 [6.865, 7.198] | 105.48 | 190.41 | 134.90 | 243.50 | 1.28 |
| `wide_canvas_961` | noiseless | on | 0.184 [0.142, 0.187] | 0.159 [0.116, 0.162] | 5.495 [5.150, 5.532] | 7.286 [6.695, 7.503] | 29.88* | 34.65* | 39.62* | 45.95* | 1.33 |

## Files

Run folder `/Users/shuang/.cache/isoster/stage4_session_b_1_7_0/`, now 607 MB. The campaign
first held 25 GB, nearly all of it the three per-call work folders
`campaign/attempt_01/session_0*_work/` (8.3 GB and 7652 files each: AutoProf's input FITS
copies, `.prof` profiles and `.aux` logs, and every tool's written `profile.json`). They were
deleted on 2026-12-09 (user decision: not directly useful, and reproducible by re-running), as
the August workspaces were, after two checks:

- the three session files and the consolidated summary hold the same 13200 records and 13200
  profiles: with the five verdicts set only at aggregation left out (`timing_eligible`, the
  three accuracy statuses, `headline_eligible`), both give the canonical SHA-256
  `da36ffa517ddc95ce40bb25753579d9b00f92b35bf4b5f3c071f1c35daeccb69`;
- the six AutoProf logs were copied to `campaign/attempt_01/preserved_logs/` and compared
  byte for byte with their sources.

Kept: the summary, the three session files, `attempt.json` (with the monitoring trace),
`baseline.json`, the preserved logs, `launch.log` and the frozen `source/`. Copied on
2026-12-10 to `/Volumes/galaxy/isophote/isoster/benchmarks/stage4_session_b_1_7_0`, next to the
August campaign: 1016 files on both sides, and a checksum comparison (`rsync --checksum
--dry-run`) found no difference. SHA-256 (same on both copies):

| File | SHA-256 |
|---|---|
| `campaign/stage4_timing_summary.json` | `832a75b033959018b259abc1e5d218d6ec111e2dcb1e9233c4dc4d0bfd8d1666` |
| `campaign/baseline.json` | `b22784bc6011cbd17b1c51121dd4961093437601c40ccc0fe2cfa0bf86fe71ff` |
| `campaign/attempt_01/session_00.json` | `ba13040527ca6ae803ced382ada538c1ebce9fcb33e0927cf6dfa7cdda4f1b74` |
| `campaign/attempt_01/session_01.json` | `8400557f304b7263351409f52f60a5daf0fb17db8f7f1092c872bc41a86aaf56` |
| `campaign/attempt_01/session_02.json` | `f3beae9dec57d803291e2c52a05684bf0606e2f1b221c0a0bae7c703a98c1a83` |
| `launch.log` | `007f6f258fbd96a3122d5f81e264e1f3fc162abdad2013d878f106f1bda39c6b` |
| `campaign/attempt_01/attempt.json` | `e3464397fa6beec855b376539d41e4862a2c7ebeb7f547bb7356b7626c5b4fb2` |
| `preserved_logs/session_00_autoprof.log` | `fdabd09c0dc4f2d210b4c77b0a377069e1ed7229c4f69ce526e6134ac0044f26` |
| `preserved_logs/session_00_worker.stderr.log` | `0ac5b26ee79ffc8ee09f96da7272647f83c6493bf356e60420a06326147799e2` |
| `preserved_logs/session_01_autoprof.log` | `ce40cf92a6f16dc47329182dff23830d1f38a0e5ae5238819fc3a9edea7ae58b` |
| `preserved_logs/session_01_worker.stderr.log` | `46f4f3abccfa5692e2c93deb91f3e0389d79f2fb418e98f1f4dc14635a3d4a5b` |
| `preserved_logs/session_02_autoprof.log` | `2ea3503d955fd0117bc3e86d9d7edc945ad3df9a0a8240a30f0ef751a68f7327` |
| `preserved_logs/session_02_worker.stderr.log` | `e2f7beb0447e02acd7a669fd5dd7988a1468d3bd14ae7958fff145a32c9c168e` |

Report outputs (gitignored): `outputs/benchmark_timing/three_way_1_7_0.txt`, `.json`,
`three_way_1_7_0_tables.md`, and `three_way_august_check.txt` (the script on August's data).

## Limits

- One machine, shared: absolute times include the load of the day and the operating system
  (photutils and AutoProf ran 1-7 % slower than in August, by median per test, with macOS
  27.2.1 against 15.7.3 then). Quote ratios with the load range.
- AutoProf runs in a separate Python 3.10 process with a file-based harness; its fixed-ring
  ratios include that process and file work and are not a comparison of numerical kernels.
- Small synthetic study; accuracy is descriptive and separate from timing (above).
- The fixed-ring test reads five rings per call, so a per-call cost of isoster's default read
  dominates it; it does not represent a full forced-photometry profile.
