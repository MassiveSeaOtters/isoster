# Evidence for the numbers new in isoster 1.6.0

> Every number here is an isoster 1.6.0 value. Session B (2026-12-05/06) did not re-measure
> them, except item 49 (the SGA-2020 spot check), re-run on isoster 1.7.0 in the
> [session B quick items](2026-12-05-session-b-quick-items-1-7-0.md) record (N5). isoster
> 1.7.0 changes multi-band fits only (`docs/01-user-guide.md`, "What changes in 1.7.0"),
> so the multi-band numbers here (U2, U2b, the multi-band rows of U5 and U7) describe the
> 1.6.0 weighting of the bands.

Date: 2026-12-04. Branch `prepaper-fixes`, work units U2 to U7 of
`docs/specs/2026-12-04-prepaper-fixes.md`, plus the intensity-error research note that U4 is
built on. This record lists, for each number that the 1.6.0 work measured and a public document
quotes: the number, where it is quoted, the script and command that printed it, the log, and the
code it ran on.

- **Logs** are under `outputs/` (not tracked; they exist on the development machine). `P/` below
  is `outputs/benchmark_prepaper_fixes/`. `Ln` is line n of the log.
- **Scripts** are tracked as copies in `benchmarks/prepaper_fixes/evidence/` (`E/` below), with
  path edits only; its `README.md` gives the commands, arguments and what each script needs.
  Commands are run from the repository root as
  `uv run --extra dev python E/<unit>/<script>.py [arguments] > <log>`. Where the redirect into
  the log is not recorded in a runner script or journal, the command is the plain form above
  with the arguments the log shows.
- **Code.** "Copy of X" means the run imported a frozen copy of the package whose every
  `isoster/*.py` file is identical (by git file hash) to commit X; the log prints that copy's path.
  "X (by time)" means the run imported the repository's working tree; the log was written after
  the previous commit that changed the package and before X, which then recorded the change. That
  is an inference: an edit made after the run and before the commit would not show. The package
  code is the same at `c2c8856`, `47d73eb` and `6808a93`; `2f40876` changed only the direct
  multi-band read. The `1.6.0.devNN` labels that some logs print were written into each copy's
  `pyproject.toml`; they are not commit counts.
- **Where quoted**: `01` … `10` are `docs/01-user-guide.md` … `docs/10-multiband.md`; `1.x` is
  the technical chapter `docs/technical/1.x-*.md`; `audit`, `outline` and `ER` are
  `method-code-consistency-audit.md`, `method-section-outline.md` and
  `reference/2026-12-04-edge-on-isophotes.md` in `docs/publication/`; `README` is the repository
  README. Search the document for the number to find the line.
- **Derived**: a number that no log prints but that follows from printed numbers by a ratio, a
  range or a sum. The arithmetic is given.

Not listed: numbers checked in CI by `benchmarks/draft_timings/check_draft_numbers.py` or
`benchmarks/performance/check_speedup_claims.py`; numbers from tracked records older than 1.6.0
(those records are their own source); test counts, tolerances, versions and dates.

## U2 and U2b: multi-band error model

| # | Numbers | Quoted in | Script and command | Log | Code |
|---|---|---|---|---|---|
| 1 | Error calibration, joint over single-band: 28.726 → 1.000, 0.727 → 1.000, 0.805 → 1.020; 1.019 → 1.000, 1.031 → 1.000, 1.010 → 1.016; 1.000 → 1.000, 0.447 → 1.000, 1.087 → 1.114; 0.000 → 1.000 (twice), 0.805 → 1.020; 0.000 → 1.055, 0.000 → 1.030, 8.382 → 1.030 | 10 ("Error model (1.6.0)"), audit | `E/u2/print_calibration.py`, run from the code's folder (it imports that folder's `tests/multiband/test_error_model_mb.py`) | `P/u2/calibration_before.log` and `calibration_after.log`, L3-L7 | Before: copy of `ac94373`. After: `4303acc` (by time) |
| 2 | 154 rings of 50 galaxies, sma 217 to 288 px; 110 rings with stop code 0 in both; median eps offset 0.0130 → 0.0096, PA 0.0253 → 0.0299 rad, centre 2.674 → 2.620 px; with C12 undone the non-error columns are identical | 10 | No saved script | `P/u2/c12_truth_check.log` L3-L6 (sma range printed as 216.7 - 288.4); `P/u2/c12_attribution.log` L2 | `4303acc` (by time) |
| 3 | Regularization feedback: at most 7e-4 px in centre and 5e-4 rad in PA (OLS; printed 6.67e-04 and 5.46e-04); not at all (variance maps, equal weights); at most 5.81e-10 (weights 1 : 5) | 10 | `E/u2/regularization_feedback.py OUT.json`, once per code; the comparison of the two files has no saved script | `P/u2/regularization_feedback.log` L2-L5 | After: `4303acc` (by time) |
| 4 | Pooled gradient at sma 32.15: -7160.51 (with the dropped band) against -5373.27; now -5373.28 | 10 | `t07_dropped_band_in_gradient.py` of the pre-drafting review (`outputs/review_pre_drafting_2026_12_03/mb_code/`, not copied) | `P/u2/before/` and `P/u2/after/t07_dropped_band_in_gradient.log` L6 | Before: the working tree after `ac94373`, before the U2 edits (by time). After: a working tree in the middle of U2, before `4303acc`; not certain it equals the commit |
| 5 | "the first version of this change cost 16 %" | 10 | `E/u2/timing.py` | `P/u2/timing_before.log` and `timing_after.log` L1: 33.5 and 38.8 ms (OLS). *Derived*: 38.8 / 33.5 = 1.158 | Before: probably a copy of `ac94373`. After: `4303acc` (by time) |
| 6 | Timing table (each round the median of 7 fits; median of 3 rounds): 34.8 / 41.4 / 33.5 ms; 34.2 / 35.5 / 34.6 ms; 40.5 / 47.7 / 41.6 ms; 1.67 / 1.75 / 1.69 s; 1.994 / 2.096 / 2.047 s | 10, audit | `bash E/u2b/run_timing.sh 3 <pre-U2> <U2> <U2b> > P/u2b/timing_rounds.log`, then `E/u2b/summarize_timing.py P/u2b/timing_rounds.log` | `P/u2b/timing_summary.log` L4-L50 | Copies of `ac94373`, `4303acc` and `1afc264` |
| 7 | Error step 6.1 µs per ring instead of 20.6 | 04 | As row 6 | `P/u2b/timing_summary.log` L44-L45 | As row 6 |
| 8 | Error columns move by at most 1.01e-13; nothing on the SGA sets | 04, 10 | `E/u2b/error_column_agreement.py P/after_u2 P/after_u2b` | `P/u2b/error_column_agreement.log` L63; SGA sets L85-L153 | `1afc264` (by time) |

## U3: result-changing fixes

| # | Numbers | Quoted in | Script and command | Log | Code |
|---|---|---|---|---|---|
| 9 | `sigma_bg` floor: mean iterations 7.87 → 7.47 (S/N above 3); old floor 7.87 against 7.79; median eps error 0.0067 in both; 0.0091 against 0.0090; centre 0.925 against 0.892 px; 0.0125 → 0.0099; 0.3528 → 0.3189; 36 rings | 02, 1.4.4 | `E/u3/f_sigma_bg_floor.py`, run from the code's folder | `P/u3/f_sigma_bg_floor_after.log` L5-L12; `f_sigma_bg_floor_before.log` L10 | After: `d108d77` (by time). Before: copy of `ac9935f` |
| 10 | Spread of the intensity 1.78 and 1.39 times the median `intens_err` (cubic), 1.96 and 1.12 (bilinear); 150 noise draws | 02, 10, 1.4.4 | As row 9 | `P/u3/f_sigma_bg_floor_after.log` L13-L17 | As row 9 |
| 11 | Multi-band floor table: 10.00x for `eps_err`, `intens_err_g`, `intens_err_r`; 1.00x for `a3_err_r` | 10 | `E/u3/f_floor_table_mb.py` | `P/u3/f_floor_table_mb.log` L2-L5 | `d108d77` (by time) |
| 12 | 197 code-3 rows; median 7.4 % from the truth (converged 0.71 %, code 2 near code 3 12.3 %); median 238 error bars (converged 7.0) | 01, audit, 1.4.6 | `E/u3/e_stop3_quality.py` | `P/u3/e_stop3_quality.log` L2, L5, L9 (0.0744, 0.0071, 0.1234; 238.40, 7.02) | `ac9935f` (by time) |
| 13 | Faint-band error +7 % at flux ratio 30, +21 % at 100, x2.3 at 10³, x19 at 10⁴ | 10 | `E/u3/d_flux_ratio.py` | `P/u3/d_flux_ratio.log` L8-L14. *Derived*: 0.00238 / 0.00222 = 1.072; 0.00269 / 0.00222 = 1.212; 0.00517 / 0.00222 = 2.33; 0.04172 / 0.00222 = 18.8 | `ac9935f` (by time) |
| 14 | Band read 599.57 against 1.6545 at sma 55.60, now 1.6545 | 10 | `probe_mb_fixall.py` of the pre-drafting review (`outputs/review_pre_drafting_2026_12_03/robustness/`, not copied) | `P/u3/d_probe_mb_fixall.log` L55, L113 | Before: copy of `358cf30`. After: `ac9935f` (by time) |
| 15 | First-ring failures with a variance map at eps 0.9 and 0.95: 12 of 12 → 0 of 12 | audit | `E/u3/a_thin_galaxies.py LABEL`, once per code | `P/u3/a_thin_pre_u3.log` and `a_thin_u3a.log` L10, L12 | Before: copy of `1afc264`. After: a copy of an intermediate state close to `3db04df`, not a commit |
| 16 | Usable fraction below 0.6: median relative error 0.07925 → 0.06793 (71 rings) | audit | `E/u3/c_partial_ring_truth.py` | `P/u3/c_partial_ring_truth.log` L2 | `358cf30` (by time) |

## U4: `intens_err_with_geometry`

| # | Numbers | Quoted in | Script and command | Log | Code |
|---|---|---|---|---|---|
| 17 | The second intensity error costs 8.6 to 11.5 % of a single-band fit | README, 03, 04, 1.3, audit | `bash E/u4/run_timing.sh 5 <before> <after> > P/u4/timing.out`, then `E/u4/summarise_timing.py P/u4/timing.out` | `P/u4/timing_summary.out` L2-L5 (11.5 %, 10.5 %, 8.6 %, 9.1 %; median of 5 alternating rounds) | Copies of `d108d77` and `4e2952c`. Measured before U5-U7 |
| 18 | `intens_err` / actual scatter 0.36-0.57 (complete ring, star mask, image edge), 0.16-0.26 (quarter masked), 0.05-0.08 (half masked) | 01, 03, 06, 1.4.2, audit | `E/u4/calibration.py 200 16` | `P/u4/calibration_200.out`, column `intens_err`, L3-L32. *Derived*: lowest and highest per mask case | `4e2952c` (by time) |
| 19 | `intens_err_with_geometry` / actual 1.02-1.19 overall; 1.02-1.07 complete, star, edge; 1.11-1.19 quarter; 1.06-1.12 half; 1.00-1.06 eccentric anomaly and in-loop ISOFIT; 0.91-1.04 at fixed geometry; half-masked cubic median 1.12 | 01, 03, 1.4.2, audit, outline | `E/u4/calibration.py 200 16`; `E/u4/calibration_half_median.py 200 16` | `P/u4/calibration_200.out` L3-L53; `P/u4/calibration_half_median_200.out` L2. *Derived*: ranges over rows | `4e2952c` (by time) |

## Research note on the intensity error

Code: a copy of the 1.5.3 package (commit `d79923b`); the ring read under test is re-implemented
in the note's own `ring_error_core.py`. Logs in `outputs/research_intens_err/`.

| # | Numbers | Quoted in | Script and command | Log | Code |
|---|---|---|---|---|---|
| 20 | Truncating the cubic kernel to the 4 × 4 taps of the read lowers the variance of a ring mean "by about 1 %" | 03 | `E/research_intens_err/validate_kernel.py` (no longer runs; see the scripts' README) | `validate_kernel.out` L8-L18. *Derived*: 2.000083 / 2.023338 = 0.9885; 6.621655 / 6.687368 = 0.9902; 4.971311 / 5.026737 = 0.9890 | 1.5.3 |
| 21 | Median/mean variance ratio 1.22-1.37; the `sqrt(pi/2)` rule over-reports by 3-21 % | 03 | `fixed_geometry_mc.py 400`, then `make_tables.py` | `tables.md`, Table 3, L80-L84 (column `Var(mean) x pi/2`: lowest 1.03, L84; highest 1.21, L83) | 1.5.3 |
| 22 | No variance map, PSF-convolved mock: 1.69 at sma 2-8 (cubic), about 1.0 elsewhere; bilinear 4.30 at sma 2-8 and 15.2 at 1-2; with a map 0.92-1.05 | 03, 1.4.2 | `full_fit_psf.py 200`, then `make_tables.py` | `tables.md` L91-L106 (15.22 printed) | 1.5.3 |
| 23 | Correlated noise at fixed geometry: 0.85 and 0.56 at large sma, 0.77 and 0.38 at small sma; with a map 0.82 and 0.52 | 03, 1.4.2 | `fixed_geometry_mc.py 400`, then `make_tables.py` | `tables.md` L59-L66 | 1.5.3 |

## U5: edge-on rescue and the thin-ring flag

Before: a copy of `4e2952c` (label `1.6.0+pre.u5.1fdb31c`). After: `529d3f3` (by time).
These numbers are also tabulated, with their logs, in the 1.6.0 section of `ER`.

| # | Numbers | Quoted in | Script and command | Log | Code |
|---|---|---|---|---|---|
| 24 | 288 flat mocks: first-ring failures 208 → 0, good fits 77 → 284; W 0 → 0, 284 → 284; EA 211 → 0, 51 → 241; worked-before fits identical (80 of 80, 288 of 288, 77 of 77); one rescued default fit not good (0.161); EA 21 of 211 not good (0.114-0.297); median abs deps 0.0027, abs dPA 0.15° | 01, 03, 1.4.4, audit, ER | `E/u5/suite_run.py flat LABEL`, `suite_references.py flat`, `suite_summarize.py flat before after` | `P/u5/suite_summary_flat.log` L5-L60 | Before / after |
| 25 | 240 normal galaxies identical ring for ring | 01, 03, 10, 1.4.4, audit, ER | As row 24, `normal` | `P/u5/suite_summary_normal.log` L31-L34 | Before / after |
| 26 | Two bands: 165 → 0 failures, 120 → 285 good; W 0 → 0, 286 → 286; 123 fits that worked before identical | 03, 10, 1.4.4, audit, ER | `E/u5/multiband_suite.py flat LABEL`, `suite_summarize.py flat_mb before after` | `P/u5/suite_summary_flat_mb.log` L5-L21 | Before / after |
| 27 | References: truth 272, truth plus rescue 16 | ER | `E/u5/suite_references.py flat` | `P/u5/suite_references_flat.log` L2 | After |
| 28 | Reviewer's probe: failures at eps 0.7, 0.8, 0.85, 0.9 rescued with outer eps 0.700, 0.800, 0.853, 0.922 (0.923 with a map); two bands 0.800, 0.922 | ER | `E/u5/reviewer_probe.py` | `P/u5/reviewer_probe.log` L4-L22 | Before (L1) / after (L12) |
| 29 | Eight real edge-on disks: default 4 → 0 failures; constant variance map 0 → 0; catalogue start 1 → 0; EA 5 → 0; median abs(eps − catalogue) 0.096, 0.096, 0.095, 0.025, EA with map 0.027 | 01, 02, 03, 1.6, audit, outline, ER | `E/u5/real_edge_on.py LABEL` | `P/u5/real_edge_on_before.log` and `real_edge_on_after.log` L53-L57 | Before / after |
| 30 | 20 flattest SGA galaxies: default 3 → 0; sma0 = 30 1 → 0; pipeline variance map 1 → 0; catalogue start 2 → 1 (PGC018729) | 01, 03, 1.6, audit, ER | `E/u5/sga_flat.py LABEL` | `P/u5/sga_flat_before.log` and `sga_flat_after.log` L24-L27 | Before / after |
| 31 | 30 edge-on and 73 SGA fits identical; flagged 646 of 2283 rings (none beyond sma 6.21 px) and 873 of 3879 (none beyond 2.39 px) | ER | `E/u5/real_compare.py` | `P/u5/real_compare.log` L1, L12, L13, L21 | After |
| 32 | Thin rings: −0.210 to −0.258 in eps below a minor axis of 0.5 px, −0.014 to −0.042 at 0.5-1 px; flagged rings −0.159 to −0.174; unflagged at most 0.014 | 01, 03, 1.6 (0.21-0.26), audit, ER | `E/u5/thin_ring_bias.py` | `P/u5/thin_ring_bias.log` L4-L16. *Derived*: ranges over the eps rows | After |
| 33 | Mock `n4_eps0.5__mask_half`: 54 usable rings, median eps 0.477, PA 1.209; central row moved by 6e-5 px (printed 5.916e-05) | ER | `E/u5/harness_rescued_case.py`; `benchmarks/prepaper_fixes/compare.py` | `P/u5/harness_rescued_case.log` L3; `P/after_u5/compare_stdout.log` L36-L37 | After |

## U6: measurements made for the documents

Code: `529d3f3` (by time; the only later U6 package change, `e3d6745`, edits message strings).

| # | Numbers | Quoted in | Script and command | Log | Code |
|---|---|---|---|---|---|
| 34 | Free fit and forced photometry agree to 8.6e-12 (lazy gradient) and 8.3e-12 (exact), 57 rings | 01, 1.6 | `E/u6/free_vs_forced.py` | `P/u6/free_vs_forced.log` L1-L2 (8.574e-12, 8.298e-12) | `529d3f3`; reproduced digit for digit at `6808a93` |
| 35 | Shared-mode plot normalization: last ring g 0.0172, r 0.0162 (debug off) against 0.02 (debug on) | 10, 1.4.5 | `E/u6/shared_plot_norm.py` | `P/u6/shared_plot_norm.log` L4-L12 | `529d3f3` |
| 36 | Uniform variance map against none: 7 of 59 rings differ, innermost at sma 74.0; control 3.0e-11; at sma 74 OLS 0.393, WLS 0.295, d_eps 0.055; largest 5.24 | 1.4.2 | `E/u6/uniform_variance.py` | `P/u6/uniform_variance.log` L1-L8 | `529d3f3` |
| 37 | All 11 locked rings on three noisy mocks report code −1 | 1.4.6 | `E/u6/locked_stop_codes.py` | `P/u6/locked_stop_codes.log` L1-L3. *Derived*: 4 + 5 + 2 = 11 | `529d3f3` |
| 38 | Before the U7 change: eps up to 0.0924 and `x0` up to 5.92 px with variance maps; 0.131 without | 1.4.5 | `E/u6/mb_flux_units.py 1` and `0`, into one log | `P/u6/mb_flux_units.log` L2, L6, L16 | `529d3f3` |

## U7: review fixes and the limits documented in item 9

| # | Numbers | Quoted in | Script and command | Log | Code |
|---|---|---|---|---|---|
| 39 | After the U7 change: iteration count changed on 0 to 3 of 60 rings; eps up to 0.0281, `x0` up to 4.18 px; nothing moved without clipping at factor 2; control 1.98e-14 (eps) and 1.25e-12 px (`x0`); 0.047 without maps | 1.4.5 | `E/u7/fix7_mb_flux_units.py 1` and `0`, into one log | `P/u7/fix7_mb_flux_units_after.log` L3-L18 | `c2c8856` (by time); the `== nclip 1` section reproduced digit for digit at `6808a93` |
| 40 | numba on and off: first differing ring sma 4.24, stop code 2 after 50 iterations, 486.34 against 485.28; ring at sma 1.35: 696.5680, 696.5295, 696.5436 (image x (1 + 1e-13)) | 01, 03 | `E/u7/fix8/first_divergence.py dump VARIANT NOISE OUT.json` with and without `NUMBA_DISABLE_JIT=1`, then `compare`; `E/u7/fix8/inner_rings.py VARIANT [PERTURB]` | `P/u7/fix8/first_divergence.log` L20-L24; `P/u7/fix8/inner_rings.log` L51, L64, L77 | `47d73eb` (package of `c2c8856`; by time) |
| 41 | A fit with a mask takes 15 % longer (cubic, 12 masked SGA cutouts), 5 % with bilinear reads, 24 % for two-band SGA fits; earlier, with the Euclidean fill, 24-26 % (cubic) | 01, audit | `bash E/u7/run_timing.sh 5 <b0d815f> <093cdc7> <093cdc7 + taxicab fill = ac83ad4>`, then `E/u7/summarise_timing.py` on it | `P/u7/timing_taxicab_summary.out` (+15.5 %, +15.0 %, +5.2 %, +23.6 %); earlier `P/u7/timing_fix6c_fix7_summary.out` (+25.7 %, +23.8 %, +4.8 %) | Copies of `b0d815f`, `093cdc7`, `ac83ad4` |
| 42 | Multi-band first iteration costs 1.6 % without and 10.2 % with variance maps (57 rings); 31.7 / 31.4 / 32.2 ms, 32.3 / 32.2 / 35.6 ms, 503.8 / 639.7 / 678.3 ms (+34.6 %) | 01, 10, audit | As row 41 | `P/u7/timing_fix6c_fix7_summary.out` L5-L7 | As row 41. The 1.6 % and 10.2 % are against `b0d815f`, so they include the masked-pixel change |
| 43 | Faint band 394 times the truth (flux ratio 10⁶, sma 74); 16 rings of 50 fits reported from a raw-unit first iteration, none after; faint band now 0.931 of the truth | 01, 10, 1.4.5 | `E/u7/review_scripts/mb_last_ring_leak.py`, `mb_leak_vs_ratio.py`, `mb_last_ring_trace.py` | `P/u7/fix7_mb_last_ring_leak_before.log` and `_after.log` L5 (394.422, 0.931); `P/u7/fix7_mb_leak_vs_ratio_before.log` (*derived*: 16 = sum of the per-fit counts over its 50 lines) | Before: copy of `56aef89`. After: `c2c8856` (by time) |
| 44 | The moment rescue fits any elongated central source: satellite trail 45 good rings, median eps 0.950; cosmic ray 43, 0.949 | 01, 03 | `bash E/u7/run_item9.sh` (`rescue_attack.py`) | `P/u7/item9/rescue_attack.log` L44, L49 | `c2c8856` (by time) |
| 45 | `intens_err_with_geometry` too large: up to 8.09x (cubic, sma 1.5) and 61.4x (bilinear, sma 0.5); 1.10-1.15 at sma 21-26 at an image edge, rising to 4.43 and 10.2 at sma 38 and 42 (in-loop ISOFIT); 1.66 at sma 42 (default) | 01, 03 | `run_item9.sh` (`r04_interr_calibration.py 60`) | `P/u7/item9/r04_interr_calibration.log` L15, L28, L52-L69 | `c2c8856` (by time) |
| 46 | Median below 3 px: 43 times (201-px mock), 17 times (half masked, median); thin EA 3.98 times (sma 3-30); half-masked median 1.65 beyond sma 30 | 01, 03 | `run_item9.sh` (`sb_err_calibration.py`) | `P/u7/item9/sb_err_calibration.log` L122-L129 (43.14, 17.24) | `c2c8856` (by time) |
| 47 | Quiet band: scatter 1.3299e-01 against `intens_err_g` 4.0990e-03 (joint, no maps); 4.4959e-03 / 3.7234e-03 (geometry fixed); 7.8513e-03 / 3.7123e-03 (g alone); 8.0675e-03 / 4.4721e-03 (with maps); 7.8513e-03 / 4.4721e-03; 17 times noisier, 32 times too small | 10, 1.4.5, audit | `run_item9.sh` (`t04_ols_pooled_intens_err.py`, `t04b_ols_pooled_intens_err_fixed.py`); `E/u7/item9/t04_with_maps.py` | `P/u7/item9/t04_ols_pooled_intens_err.log` L2, L6; `t04b_ols_pooled_intens_err_fixed.log` L2; `t04_with_maps.log` L3, L5. *Derived*: 1.3299e-01 / 7.8513e-03 = 16.94; 1.3299e-01 / 4.0990e-03 = 32.44 | `c2c8856` (by time); `t04_with_maps.py` reproduced digit for digit at `6808a93` |
| 48 | 65535 under a star mask moved a ring by 658 error bars | 01, 04 | `E/u7/review_scripts/cubic_mask_leak.py` | `P/u7/fix6_cubic_mask_leak_before.log` L7 (657.88) | Uncertain: probably the working tree at `a7437ca`; the `_after` log, written 56 s later from the same folder, already shows the change |
| 49 | SGA spot check re-run: the cubic residual within 3 px of a mask is better on 4 of 9 galaxies and worse on 5, by at most 0.155 sigma; ESO364-032 4.649 → 3.756 sigma away from the mask | 04 | `bash E/u7/run_sga_spot_check.sh <b0d815f>` (tracked `benchmarks/sga2020/cubic_spot_check.py --repeats 1`); the near-mask table has no saved script | `P/u7/sga_spot_check/per_galaxy_near_mask.out` (*derived*: 9 galaxies have a finite near-mask value; 1.200 → 1.045 is the largest change) | `c2c8856` (by time) and a copy of `b0d815f` |
| 50 | The configurations have 65 single-band and 72 multi-band fields | audit, outline | `uv run --extra dev python -c "from isoster.config import IsosterConfig; from isoster.multiband import IsosterConfigMB; print(len(IsosterConfig.model_fields), len(IsosterConfigMB.model_fields))"` | Printed `65 72` (2026-12-04, not saved to a log) | `98c428a` |

## The edge-on study

The study (`ER`, sections 1-10) ran on a copy of 1.5.3 plus a prototype
(`outputs/research_edge_on/prototype_changes.diff`). `ER` names the log of every number in
brackets, and its section 10 gives the commands. Its scripts are not copied to `E/`, because
they need that prototype at a fixed path. The study numbers that other public documents quote:

| Numbers | Quoted in | Script | Log | Code |
|---|---|---|---|---|
| The first ring of eps 0.7 or more ends with stop code −1 after two iterations | 01, 03, 1.6, publication README | `exp01_trace_first_ring.py`, `exp03_walk_without_test.py` | `exp01_trace_first_ring.log` L11, L19, L51, L59; `exp03_walk_without_test.log` L1, L6, L11 | 1.5.3 plus prototype |
| +1.766 instead of −3.394 at true eps 0.9 (one-ring clipping) | 03, publication README | `exp04_clipping_asymmetry.py` | `exp04_clipping_asymmetry.log` L5, L7 | 1.5.3 plus prototype; 1.6.0 removed the behaviour (U3) |
| 9 % of the samples on the outer half of the major axis against 66 % in eccentric anomaly (eps 0.9, sma 10) | 03, audit, outline | `exp07_pixel_reuse.py` (NumPy only, no isoster) | `exp07_pixel_reuse.log` L33 (0.09, 0.66) | Holds for any version |
| 288 flat and 240 normal synthetic galaxies | publication README | `exp08_suite.py` | `exp08_suite_flat.log` L12, `exp08_suite_normal.log` L10 | 1.5.3 plus prototype |
| Moment estimate within −0.040 to +0.016 in eps without PSF, about 0.05 low with a 3-px PSF, down to −0.395 for bulge plus disk | 03 | `exp08b_moment_accuracy.py` | `exp08b_moment_accuracy.log` L2-L9 | Moments from the prototype |
| Catalogue ellipticity 0.79-0.88 of the eight edge-on disks | 01 | `exp10_edgeon_real.py` (BA 0.116-0.209 hard-coded) | `exp10_edgeon_real.log`, the `cat=` values | Catalogue values |
| Thin rings −0.210 to −0.258 and −0.014 to −0.042 | 01 | `exp11_inner_rings_and_shapes.py`; the same values on 1.6.0 in row 32 | `exp11_inner_rings_and_shapes.log` L3-L28 | 1.5.3 plus prototype |

Corrected in `ER` on 2026-12-04 while checking it against its logs: a fit takes 0.027-0.058 s
(not 0.085; `summary_suite_*.txt` print `time/fit=` from 0.027s to 0.058s); B4 has 239 of 240
good normal fits (`summary_suite_normal.txt`); the B2 row "sma ≤ 40" cell is 0.00045 / 0.23 /
0.33 (it was blank); B5 fails 217 of 288, the default's total, but with different counts per
ellipticity (it said "217 of 217").

## Numbers in public documents with no log that prints them

- "about 3.7 times its actual scatter" (10, the multi-band error model): a first version of the
  U2 change; the run left no log. Labelled so in 10.
- "0.52–0.88 of the actual scatter" (10, limitation 15; audit): reported by the reviewer of the
  pre-drafting review; no log of that run is archived. Labelled so in both.
- 0.268 per pixel (03): the pole of the cubic B-spline prefilter, 2 − √3. Analytic.
- Samples 0.6 to 1 px apart along a ring (03, 1.4.2): the sampling geometry, stated in the
  research note. Not a measurement.
- In `ER`: the default failures at eps 0.6 fall at PA 1.0 and 2.2, and 20 bulge-plus-disk
  references are moment-started fits: both read from `exp08_suite_flat.jsonl`, printed by no
  script; the prototype's 119 added lines are counted from `prototype_changes.diff`.
- Older timings without an archived printout are labelled where they are quoted: 0.11 ms per
  ring (04, 1.4.2; 1.0.0 development code) and the runtime table of 07 (before 1.3.0).
