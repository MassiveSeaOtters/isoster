# Outer regularization evidence on isoster 1.7.0 (2026-12-05)

Session B, unit B4: review item N8 of `docs/archive/review-pre-drafting-2026-12-03.md`
(`docs/08-outer-regularization.md`) and the 5.0e-14 of item N9. User decision 4 of the session
spec (`docs/specs/2026-12-05-session-b-evidence.md`): port the HSC nine-galaxy harness to the
current settings, re-measure every number of the 1.3.0 rule on 1.7.0, and keep the rows of the
rules removed in 1.3.0 as history, labelled with experiment commit `31f5f82`.

isoster 1.7.0, package code at git `7f72433`; `git diff --quiet 7f72433 -- isoster/` succeeded
before every step. Scripts at git `05a5be1`; documents at `91f12ae`. This record supersedes,
for the rule of 1.3.0, the evidence tables of the design note
`docs/specs/2026-12-01-scale-free-regularization.md` (2026-12-01; mock tables at experiment commit
`31f5f82`, SGA-2020 strength 3 and 10 with the released 1.3.0, HSC table and rescaling values
without a kept printout) and the "1.5.3, 5.0e-14" of the 2026-12-04 status note in docs/08.

## What was run

All steps one after another by `outputs/benchmark_session_b/b4/run_all.sh`, which writes
`uptime` and the ten busiest processes before and after each step and checks the package first:

```
uv run python benchmarks/outer_regularization/flux_scale_dependence.py
uv run pytest tests/unit/test_regularization_scale_free.py -v
uv run python benchmarks/outer_regularization/hsc_edge_cases.py --output OUT/hsc/hsc_edge_cases.csv
uv run python benchmarks/outer_regularization/mock_truth.py \
    benchmarks/outer_regularization/mock_arms_current_rule.json OUT/mock/<name>.csv --workers 8 \
    --sample huang2013 --depth wide --noise-boost 5          # huang2013_wide_x5
    --sample s4g --depth wide --n 100                        # s4g_wide_x1
    --sample s4g --depth wide --n 100 --noise-boost 5        # s4g_wide_x5
    --sample huang2013 --depth wide --noise-boost 20         # huang2013_wide_x20
uv run python benchmarks/multiband/run_outer_reg_damping_pgc.py --out-dir OUT/multiband_pgc
uv run python benchmarks/multiband/run_outer_reg_damping_asteris.py --out-dir OUT/multiband_asteris
# SGA-2020, from a frozen export of sga_isoster main (559d324):
#   git -C <sga_isoster> archive main | tar -x -C <copy>
cd <copy> && SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020 PYTHONPATH=scripts \
  uv run --project <sga_isoster> --frozen --no-sync --with-editable <isoster> --with numba python \
  scripts/onetime/_qa_scale_free_regularization.py \
  <isoster>/benchmarks/outer_regularization/sga_arms_current_rule.json 200 OUT/sga/sga200_1_7_0.csv
```

`OUT` is `outputs/benchmark_session_b/b4/`. The SGA step imports the campaign code from the
export (printed: `campaign from <copy>/scripts/campaign/__init__.py`) and this repository's
isoster; `--frozen --no-sync` uses the `sga_isoster` environment without changing it. (The
live `sga_isoster` lock file carries an uncommitted change dated 2026-12-04 12:15; it was there
before this unit and was not touched.) Every printout names the isoster it imported:
`isoster 1.7.0 from <this repository>/isoster/__init__.py`.

New and changed scripts (`05a5be1`): `benchmarks/outer_regularization/hsc_edge_cases.py` (the
port; galaxies, loaders, fit settings and metric unchanged from
`examples/run_cross_galaxy_outer_reg_sweep.py`, arms free / strength 3 / strength 10 / LSB lock);
`flux_scale_dependence.py` (variance-map case, a line per case against the free fit, version
line); `mock_truth.py` (version line); arm files `mock_arms_current_rule.json` (strength 1, 3,
10, 30, 100, LSB lock) and `sga_arms_current_rule.json` (null, LSB lock, strength 3, 10, 30,
strength 10 with onset 50 px). A validation run with the uncommitted scripts
(`OUT/scratch_validation/`) gave the same HSC table to the last digit.

## Machine and load

Mac13,2 (Apple M1 Ultra), 20 CPUs, macOS 15.7.3, shared. Repository environment: Python 3.12.11,
NumPy 2.3.5, Numba 0.63.1, SciPy 1.17.0; SGA step: NumPy 2.4.2, Numba 0.68.1. Other heavy
processes throughout: another user's two Python jobs (an HSC download watcher, 6 days 22 h, and
a catalogue job, 9 h 45 min, one core each), a `node` process of ours (one core) and system
services (`WindowServer`, `SystemUIServer`, `suggestd`, the Dropbox helper). None of these runs
is a timing; nothing was timed.

| step | time (CST) | load (1 min) before → after |
|---|---|---|
| flux-scale test | 10:44:20–10:44:32 | 7.01 → 7.17 |
| unit test of the flux scale | 10:44:32–10:44:35 | 7.17 → 7.24 |
| HSC edge cases | 10:44:36–10:44:45 | 7.24 → 7.73 |
| Huang2013 wide, noise x5 | 10:44:45–10:44:58 | 7.73 → 9.41 |
| S4G wide, noise x1 | 10:44:58–10:45:11 | 9.41 → 9.80 |
| S4G wide, noise x5 | 10:45:11–10:45:18 | 9.80 → 10.10 |
| Huang2013 wide, noise x20 | 10:45:18–10:45:27 | 10.10 → 11.13 |
| multi-band PGC 006669 | 10:45:27–10:45:34 | 11.68 → 11.94 |
| multi-band Asteris | 10:45:34–10:45:50 | 11.94 → 11.41 |
| SGA-2020, 200 galaxies (10 processes) | 10:45:50–10:46:56 | 11.41 → 15.93 |

Outputs: `outputs/benchmark_session_b/b4/` (`<step>.txt` printouts, `<step>_load_*.txt`,
`run_all.sh`, `run_all.log`, the CSVs under `mock/`, `hsc/`, `sga/`, the multi-band FITS and QA
figures). The old values below are re-printed from the kept tables of the study
(`outputs/benchmark_outer_regularization/experiment_2026_12_01/`) by
`OUT/old_tables/summarize_old_csvs.py` and `summarize_old_sga.py` (printouts next to them); every
old mock and SGA-2020 number that docs/08 quoted is reproduced exactly from those tables.

## Old against new

Old = docs/08 before this unit (2026-12-01 study); new = 1.7.0. Ratios are the median over
galaxies of (rms error of the setting) / (rms error of the free fit) against the free fit of the
noiseless image.

**Rescaling test (6.1, section 2, section 10; item N9).** Largest change of any geometry value
when the image is multiplied by 0.001 or 1000:

| case | old | new |
|---|---|---|
| feature off | 4e-14 (no printout) | 5.4e-14 (x 0.001), 5.7e-14 (x 1000) |
| noise rule, no variance map | 4.2e-14 at `31f5f82`; 5.0e-14 on 1.5.3 | 5.7e-14, 5.7e-14 |
| noise rule, variance map | 8.5e-14 at `31f5f82` | 8.5e-14 (x 0.001), 5.7e-14 (x 1000) |

On the unscaled image the rule moves the centre by up to 0.00616 px from the free fit (0.00868 px
with the variance map), so the test is not empty. The central regularization at its defaults
leaves this mock's fit unchanged to the last digit, and still at strength 100; it acts only at
strength 1000 (`OUT/central_default_probe.py` / `.txt`). So it was not added to the script, and
its flux-scale claim rests on `tests/unit/test_regularization_scale_free.py` (strength 100,
noisier mock): 16 passed on 1.7.0.

**Huang2013, wide, noise x5, 93 galaxies (6.2).** Centre, eps, PA, intensity:

| setting, zone | old | new |
|---|---|---|
| s3 bright | 0.90 0.94 0.98 0.91 | 0.90 0.94 1.00 0.93 |
| s3 faint | 0.73 0.62 0.56 0.90 | 0.68 0.64 0.56 0.85 |
| s3 noise (23) | 0.66 0.45 0.67 0.82 | 0.76 0.58 0.37 1.07 |
| s10 bright | 0.82 0.92 0.95 0.88 | 0.79 0.90 0.99 0.87 |
| s10 faint | 0.48 0.43 0.39 0.86 | 0.52 0.48 0.43 0.90 |
| s10 noise | 0.47 0.40 0.44 1.04 | 0.44 0.56 0.54 1.28 |
| LSB lock faint | 0.99 1.00 1.00 1.00 | 0.96 1.00 1.00 1.01 |
| s1 faint (removed-parts table) | 0.90 0.80 0.63 0.92 (`31f5f82`) | 0.84 0.78 0.70 0.98 |

Free fit, median rms error (bright / faint / noise zone): centre 0.3784 / 3.388 / 6.91 px old,
0.3521 / 3.658 / 6.764 new. Same 93 galaxies, no failed rows in either run.

**S4G disks, wide, 100 galaxies (6.3).** Bright zone at noise x1 (eps, PA, intensity) | faint
zone at noise x5 (eps, PA, intensity):

| setting | old | new |
|---|---|---|
| s3 | 1.00 1.00 0.99 \| 0.61 0.56 0.86 | 1.00 1.00 1.00 \| 0.46 0.62 0.82 |
| s10 | 1.00 1.00 0.96 \| 0.42 0.52 0.83 | 1.00 1.00 0.95 \| 0.50 0.51 0.90 |
| s30 | 1.00 1.00 0.94 \| 0.39 0.48 0.83 | 1.01 1.00 1.01 \| 0.31 0.45 0.80 |
| s100 | 1.02 1.03 0.94 \| 0.38 0.42 0.83 | 1.05 1.06 1.07 \| 0.28 0.34 0.88 |

Same 100 galaxies. Rows the script could not pair ring by ring with the noiseless fit ("ring
grids differ", excluded from that arm's medians): noise x1 old 10 (1 galaxy), new 7 (4 galaxies);
noise x5 old 30 (3 galaxies), new 29 (6 galaxies). Galaxies per zone unchanged (noise x1 /
noise x5: bright 99 / 97, faint 42 / 90, noise 1 / 24).

**Huang2013, wide, noise x20 (limitation in 7).** Ellipticity, faint zone / noise zone:

| strength | old | new |
|---|---|---|
| 3 | 0.70 / 0.90 | 0.74 / 1.00 |
| 10 | 0.71 / 0.94 | 0.84 / 0.96 |
| 30 | 0.84 / 0.95 | 0.91 / 1.09 |
| 100 | 1.19 / 1.26 | 1.16 / 1.53 |

New faint-zone intensity: 1.04, 1.10, 1.07, 1.19 at strength 3, 10, 30, 100 (old 1.01, 0.98,
1.02, 1.12).

**SGA-2020, 200 galaxies of batch 01 (6.4).** Win / loss % (inner, mid, outer) | wander
(centre px, eps, PA deg). Old: strength 3 and 10 with the released 1.3.0 (no table kept), the
other rows from the experiment code (`sga_grid4.csv`):

| setting | old | new |
|---|---|---|
| free fit | wander 6.47 0.082 9.11 | wander 5.76 0.083 9.33 |
| null | 4.5/2.0 5.5/2.0 3.0/2.5 \| 5.68 0.087 8.55 | 1.5/1.5 0.5/0.5 3.0/2.0 \| 5.53 0.079 8.12 |
| s3 | 1.0/3.0 1.5/3.0 3.0/3.5 \| 4.67 0.059 6.17 | 0.0/2.5 1.5/2.0 2.0/2.5 \| 4.66 0.056 5.67 |
| s10 | 0.5/6.5 2.0/5.5 2.5/5.0 \| 3.48 0.048 3.80 | 1.5/4.5 0.5/3.0 1.0/4.0 \| 3.35 0.046 3.80 |
| s30 | 3.0/15.5 2.0/14.0 3.0/5.0 \| 1.99 0.034 2.67 | 1.5/13.5 1.5/13.5 1.0/7.0 \| 1.97 0.035 2.87 |
| s10, onset 50 px | 1.5/2.0 1.5/5.0 1.5/4.0 \| 3.59 0.048 4.34 | 0.0/1.5 1.5/2.0 1.0/5.5 \| 3.49 0.047 4.70 |
| LSB lock | 0.0/0.0 0.5/0.0 0.5/2.0 \| 4.95 0.071 7.42 | 0.0/0.0 0.0/0.0 0.5/2.0 \| 4.62 0.066 7.05 |

No fit failed (errors 0 in every arm). The thresholds (inner 4.3 %, mid 3.2 %, outer 0.8 %) are
fixed inputs of the script from the SGA-2020 campaign analysis of 2026-11-30 and were not
measured again. The SGA re-fit of unit B6 later measured them on 1.7.0 as 1.8 / 1.4 / 0.7 %
(`2026-12-05-sga2020-round2-1-7-0.md`), so this table and B6's win / loss tables use different
thresholds and cannot be compared directly (noted by the independent check B9).

**Nine HSC edge cases (6.5, 7; `docs/07-lsb-features.md`).** Median drift (px), median largest PA
step (deg), median largest eps step, total capped steps (PA, eps):

| setting | old (no printout) | new |
|---|---|---|
| free fit | 19.18 5.79 0.074 2, 5 | 17.82 8.80 0.073 2, 5 |
| s3 | 18.78 4.52 0.047 0, 1 | 15.55 4.70 0.046 0, 0 |
| s10 | 8.88 3.44 0.035 0, 0 | 7.89 3.91 0.037 0, 0 |
| LSB lock | 14.18 5.79 0.054 0, 5 | 14.06 4.54 0.043 0, 3 |

Per galaxy against the free fit (`OUT/hsc/hsc_against_free.txt`): the drift is larger at strength
3 on 6 of 9 galaxies, at strength 10 on 3 of 9 (the three real cluster centrals), with the LSB
lock on 0 of 9; the largest PA step is larger at strength 10 on 0 of 9.

**Multi-band demonstrations (7).** Scatter (median absolute deviation) of eps and PA (rad) over
the last 20 rings; printed `1.572e-01` etc., quoted to three decimals:

| galaxy, arm | old (1.3.0, no printout kept) | new |
|---|---|---|
| PGC 006669, free fit | 0.157, 0.702 | 0.157, 0.181 |
| PGC 006669, all three damped | 0.196, 0.139 | 0.194, 0.102 |
| Asteris, free fit | 0.123, 0.172 | 0.000, 0.129 |
| Asteris, all three damped | 0.115, 0.134 | 0.007, 0.128 |

The damped arm of both scripts is strength 2 with an onset (40 px, 80 px), not the default the
old table named. 4 to 7 of the last 20 rings of each of these fits have stop code -1 and repeat
an earlier ring's geometry; 11 of the Asteris free fit's last 20 rings share one ellipticity
(`OUT/multiband_tail_stop_codes.txt`). The old PGC free-fit PA scatter (0.702) is close to the
new centre-only arm (0.719), which the table does not show; without the 1.3.0 printout it cannot
be told whether the old row was mislabelled or the fit changed (1.7.0 changed the multi-band
noise weighting).

**Step-factor table (3).** Arithmetic, printed in `OUT/step_factor_table.txt`; unchanged.

## Rows kept from experiment commit `31f5f82`

Labelled in docs/08 and not re-run: the 1.2.4 rule (0.20 px and 0.203 in the rescaling test, the
legacy mock rows, the SGA 0.0 / 98.0 row, the HSC 0.13 px row), the pull toward an inner
reference (mock table; the section 2 paraphrase), the iteration-choice penalty (1.21 against
0.80), the radius rule (S4G rows, SGA row, "below 1e-13"), the central regularization before
1.3.0 (0.17), and the centre anchor (HSC 20.43 / 6.09 px, SGA 5.0 / 10.0 %). They cannot be re-run
on 1.7.0 because the switches that select these rules (`outer_reg_normalization`,
`outer_reg_mode`, `outer_reg_selector`, `outer_reg_anchor_center`) were removed in 1.3.0 and exist
only at `31f5f82`. The HSC free-fit row of that commit (19.18 px) is kept next to the legacy row
so that the legacy row has its own reference.

## Sentences changed in the documents

- 08 section 2: the feature-off rescaling change is 5.7e-14 on 1.7.0 (was 4e-14); the pull
  "1.4 to 3.6 in every zone and every variant" corrected to the kept tables: faint zone 1.7 to
  3.6, never below the free fit (the strength-0.3 bright zone was 1.01 and 1.08).
- 08 section 4: "no harm in the bright zone from 3 to 30" now quotes 1.00 to 1.01.
- 08 section 6 status note: rewritten (1.7.0 rows unlabelled, old rows labelled, why).
- 08 section 6.1: the variance-map value (8.5e-14) is measured, not "below 1e-13"; the central
  regularization's cure rests on the unit test, since at its defaults it does not act on this mock.
- 08 section 6.2: faint-zone eps and PA "about 0.6" kept (0.64, 0.56); "bright zone slightly
  better" became "no worse (0.90 to 1.00)"; new sentence: the noise-zone intensity error grows
  (1.07 at strength 3, 1.28 at 10).
- 08 section 6.3: "bright zone at 1.00 from 3 to 30" became "within 1.00 to 1.01"; strength 100
  now loses a little in the bright zone (1.05 to 1.07).
- 08 section 6.4: strength 3 inner loss 2.5 % against 1.5 % for the null (was 3.0 / 2.0); the
  wander falls by a third or more in eps and PA but only by a fifth in the centre (was "about a
  third"); strength 30 inner loss 13.5 % (was 15.5 %); the old paragraph on released and
  experiment code replaced.
- 08 section 6.5: metric description made exact (x and y offsets in quadrature; "at least 90 %
  of the cap"); new: the drift at strength 3 is larger than the free fit's on six of nine.
- 08 section 7: drift sentence (15.55 against 17.82 px); x20 overshoot now also at strength 30 in
  the noise zone (1.09), plus a faint-zone intensity cost at every strength from 3 to 100, and the
  advice "nearer 3 to 10 when the outskirts are this faint"; the multi-band arms are strength 2
  with an onset, the ellipticity is less steady on both galaxies, and the measure is weak; the
  1.04 timing is labelled 1.3.0 and not re-timed; SGA wander "a fifth to two fifths".
- 08 section 10: reproduce commands for the HSC harness, the arm files, the SGA harness.
- 07 (what the outer regularization does not do): 17.82 / 15.55 px, six of nine.
- 10 (data note): the outer regularization demonstration was rerun under 1.7.0.

## Not re-measured

- The Asteris timing ratio 1.04 (a timing; the machine was shared with a campaign).
- The SGA win / loss thresholds (fixed inputs; B6 re-fits the campaign).
- Everything labelled `31f5f82` (see above).
- Left for B8: the audit evidence row (`method-code-consistency-audit.md`, "Outer regularization
  (1.3.0 rule)") and the publication README status row for N8.
