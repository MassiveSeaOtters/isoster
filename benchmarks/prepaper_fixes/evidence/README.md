# Scripts behind the new numbers of isoster 1.6.0

These are copies of the small scripts that printed the numbers new in the 1.6.0 documents.
Which number came from which script, log and commit is listed in
`docs/publication/reference/2026-12-04-prepaper-fixes-evidence.md`. The logs themselves stay
under `outputs/` (not tracked): `outputs/benchmark_prepaper_fixes/<unit>/` and
`outputs/research_intens_err/`.

## What was changed in the copies

Each copy is the script as it ran, with **path edits only**:

- The absolute path of the repository became a path found from the script's own location
  (`Path(__file__).resolve().parents[4]` in Python, `$(dirname "$0")/../../../..` in the shell
  runners), and the runners call the copies in this folder.
- Outputs that a script wrote beside itself now go to
  `outputs/benchmark_prepaper_fixes/rerun/<unit>/`, so a rerun never overwrites the archived logs
  and never writes into this tracked folder. The U5 scripts and the research-note scripts read
  and write their data files in that folder; set `EVIDENCE_DATA=<folder>` to use another one.
- The SGA-2020 data folder defaults to `/Volumes/galaxy/isophote/sga2020`; set
  `SGA_ISOSTER_ROOT` to change it. `u2b/run_timing.sh` also needs `SGA_ISOSTER_REPO`, a checkout
  of the separate `sga_isoster` repository.
- `u4/summarise_timing.py` takes the rounds log as an argument instead of reading
  `timing.out` beside itself. `u7/run_sga_spot_check.sh` takes the copy of commit `b0d815f`
  as an argument.

Ruff skips this folder (`pyproject.toml`), so the copies stay as they ran.

## Running them

Run everything from the repository root:

```bash
uv run --extra dev python benchmarks/prepaper_fixes/evidence/<unit>/<script>.py [arguments] > log
```

That measures the code checked out in the repository. The "before" half of a before/after pair
ran on a copy of an earlier commit. To repeat it, make such a copy
(`git worktree add ../isoster-<commit> <commit>`) and use it as follows:

- scripts that put the working folder first on the import path (`u2/*`, `u2b/timing.py`,
  `u3/a_thin_galaxies.py`, `u3/f_sigma_bg_floor.py`, `u4/timing.py`, `u7/timing.py`): run them
  with the copy as the working folder, `cd <copy> && uv run --project <repository root> --extra
  dev python <repository root>/benchmarks/prepaper_fixes/evidence/<unit>/<script>.py`; the
  timing runners do this for each copy they are given;
- the others: `PYTHONPATH=<copy> uv run --extra dev python ...`, or, for
  `u7/fix7_mb_flux_units.py`, `ISOSTER_ROOT=<copy>`.

Every script prints the path of the isoster it imported in its first lines; check it.

## Commands

The record gives the log each command wrote. "Copy of X" means a copy of commit X as above.

| Folder | Command (arguments as run) | Notes |
|---|---|---|
| `u2/` | `print_calibration.py` (from a copy of `ac94373`, then from the repository) | Imports `tests/multiband/test_error_model_mb.py` of the working folder. |
| `u2/` | `regularization_feedback.py OUT.json` | Writes the per-ring geometry to `OUT.json`. The comparison of the two files that gave `u2/regularization_feedback.log` has no saved script. |
| `u2/` | `timing.py` | One run per code. |
| `u2b/` | `bash run_timing.sh 3 <copy ac94373> <copy 4303acc> <copy 1afc264> > timing_rounds.log`, then `summarize_timing.py timing_rounds.log` | The SGA parts need `SGA_ISOSTER_REPO` and the SGA data. |
| `u2b/` | `error_column_agreement.py outputs/benchmark_prepaper_fixes/after_u2 outputs/benchmark_prepaper_fixes/after_u2b` | Compares two runs of the comparison harness (`benchmarks/prepaper_fixes/run_fit_sets.py`). |
| `u3/` | `f_sigma_bg_floor.py`, `f_floor_table_mb.py`, `e_stop3_quality.py`, `d_flux_ratio.py`, `a_thin_galaxies.py LABEL` | No arguments except the label. |
| `u3/` | `c_partial_ring_truth.py` | Reads the harness runs `after_u3b` and `after_u3c`. |
| `u4/` | `calibration.py 200 16` (draws, processes) | Also writes `calibration_200.json`. |
| `u4/` | `calibration_half_median.py 200 16` | Imports `calibration.py`. |
| `u4/` | `bash run_timing.sh 5 <copy d108d77>/before <copy 4e2952c>/after > timing.out`, then `summarise_timing.py timing.out` | The summary expects the two copies to be folders named `before` and `after`. Needs the SGA data. |
| `u5/` | `suite_run.py {flat,normal} LABEL`, `suite_references.py {flat,normal}`, `suite_summarize.py {flat,normal} before after` | `LABEL` is `before` (copy of `1fdb31c`) or `after`. |
| `u5/` | `multiband_suite.py {flat,normal} LABEL`, then `suite_summarize.py {flat,normal}_mb before after` | Needs `suite_references.py` run first. |
| `u5/` | `real_edge_on.py LABEL`, `sga_flat.py LABEL`, then `real_compare.py` | `real_edge_on.py` reads the eight Legacy Survey cutouts in `outputs/research_edge_on/cutouts/`; `sga_flat.py` needs the SGA data. |
| `u5/` | `reviewer_probe.py`, `thin_ring_bias.py` | No arguments. |
| `u5/` | `harness_rescued_case.py` | Reads the harness runs `baseline_1_5_3`, `after_u4`, `after_u5`. |
| `u6/` | `free_vs_forced.py`, `locked_stop_codes.py`, `shared_plot_norm.py`, `uniform_variance.py`, `mb_flux_units.py NCLIP` | `mb_flux_units.py` ran with `1` and `0` into one log. |
| `u7/` | `fix7_mb_flux_units.py NCLIP` | Ran with `1` and `0`, on a copy of `56aef89` (`ISOSTER_ROOT`) and on the repository. |
| `u7/` | `bash run_timing.sh 5 <copy b0d815f> <copy 56aef89> <copy c2c8856> > rounds.log`, then `summarise_timing.py rounds.log base=<dir> fix6=<dir> fix7=<dir>` | Needs the SGA data. |
| `u7/` | `bash run_item9.sh` | Runs `rescue_attack.py`, `r04_interr_calibration.py 60`, `sb_err_calibration.py`, `t04_ols_pooled_intens_err.py` and `t04b_ols_pooled_intens_err_fixed.py` from `review_scripts/`. |
| `u7/` | `item9/t04_with_maps.py` | Imports `review_scripts/mock_mb.py`. |
| `u7/` | `review_scripts/mb_last_ring_leak.py`, `mb_leak_vs_ratio.py`, `mb_last_ring_trace.py` | Before (copy of `56aef89`) and after (the repository at `c2c8856`). |
| `u7/` | `review_scripts/cubic_mask_leak.py` | Before and after, both from the repository folder, 56 s apart; which code the "before" run saw is not certain (see the record). |
| `u7/` | `fix8/first_divergence.py dump VARIANT NOISE OUT.json` (with and without `NUMBA_DISABLE_JIT=1`), then `compare A.json B.json`; `fix8/inner_rings.py VARIANT [PERTURB]` | Import `review_scripts/common_new.py`. |
| `u7/` | `bash run_sga_spot_check.sh <copy b0d815f>` | Runs the tracked `benchmarks/sga2020/cubic_spot_check.py --repeats 1` on both codes. The table of residuals near masks (`per_galaxy_near_mask.out`) has no saved script. |
| `research_intens_err/` | `fixed_geometry_mc.py 400`, `full_fit_mc.py 200`, `full_fit_psf.py 200`, then `make_tables.py` | The first argument is the number of noise draws, as in the output file names; the process count used was not recorded. Ran on the 1.5.3 package; the ring read is re-implemented in `ring_error_core.py`. |
| `research_intens_err/` | `validate_kernel.py` | **Does not run**: `ring_error_core.py` was edited after this script's log was written, and `Ring.read` lost an argument. The log is `outputs/research_intens_err/validate_kernel.out`. |

## Checked on 2026-12-04

Run from the repository root at commit `6808a93` (package code of `2f40876`), these copies
printed the archived numbers again, digit for digit:

- `u6/free_vs_forced.py`: 8.574e-12 and 8.298e-12;
- `u7/fix7_mb_flux_units.py 1`: every `variance=` line of the `== nclip 1` section of
  `fix7_mb_flux_units_after.log`;
- `u7/item9/t04_with_maps.py`: 8.0675e-03 against 4.4721e-03 and 7.8513e-03 against 4.4721e-03.

`u3/c_partial_ring_truth.py`, `u4/calibration.py 4 4` and `u5/thin_ring_bias.py` also ran.

## Not copied

- The edge-on study (`outputs/research_edge_on/`): its scripts need the 1.5.3 prototype that
  the study tested (1.5.3 plus `prototype_changes.diff`, at a fixed path); see section 10 of
  `docs/publication/reference/2026-12-04-edge-on-isophotes.md`.
- The pre-drafting review's probes that the 1.6.0 work re-ran
  (`outputs/review_pre_drafting_2026_12_03/`): `mb_code/t07_dropped_band_in_gradient.py` and
  `robustness/probe_mb_fixall.py`.
- `u4/breakage.py`, `u5/test_mock_check.py` and `u7/niter_count.py`: they check tests or count
  iterations, and no document quotes their output.
