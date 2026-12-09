# Round-2 mock accuracy on isoster 1.7.0 (2026-12-05)

Session B, unit B5: review items N2 and N3 of `docs/archive/review-pre-drafting-2026-12-03.md`
(spec `docs/specs/2026-12-05-session-b-evidence.md`). The paper's accuracy numbers on the
round-2 mocks came from isoster 1.0.0 fits (campaigns of 2026-10-10/11, last scored
2026-11-29). This record re-fits every isoster arm of the two full campaigns with isoster
1.7.0, scores them exactly as the 2026-11-29 rescore did, and re-runs the switch-radius study
and the combined summary. It supersedes, for the numbers, the
[2026-11-29 rescore](2026-11-29-round2-rescore-1-2-2.md) and the
[2026-10-11 combined summary](2026-10-11-round2-combined-summary.md); their reasoning and
definitions (zones, renderers, best models per tool) still hold unless this record says
otherwise.

"1.0.0 fits" below means the 2026-10-10/11 profiles as scored on 2026-11-29; "1.7.0 fits" means
this re-fit. Every number is copied from a printout listed under [Files](#files). Truth RMS is
in per cent of the true model, on one common pixel support per input with the 2-pixel inner
cut; zones are inner (< 0.5 R_ref), mid and outer (>= 2 R_ref). Cross-tool wins are paired and
use each tool's best model: AutoProf's profile drawn `log_off`, photutils' profile drawn
`log_on`.

## Summary

Two isoster arms are quoted. `samp_cubic_ea` (cubic read, eccentric-anomaly sampling) is the
paper's headline arm but not the default. The default configuration is `ref_default`, which
reads cubically since 1.1.0; in the 1.0.0 fits `ref_default` was the bilinear read, which this
re-fit carries as `samp_bilinear`.

- **Headline arm, disks (S4G, `samp_cubic_ea`, `log_on`):** 0.450 -> 0.437 %. Beats the best
  AutoProf model on 95 -> 96 % of the 1,800 inputs and the best photutils model on 97 -> 98 %.
- **Headline arm, ellipticals (Huang2013, `samp_cubic_ea`, `log_on`):** 0.568 -> 0.535 %.
  Wins 74 -> 75 % (AutoProf) and 92 -> 93 % (photutils). Without harmonics (`log_off`) 0.619 ->
  0.620 %, wins 85 and 97 % unchanged.
- **Default configuration (`ref_default`, `log_on`):** disks 1.106 -> 0.542 %, ellipticals
  1.253 -> 0.565 %; wins against AutoProf 72 -> 95 % and 32 -> 76 %, against photutils 86 ->
  96 % and 74 -> 93 %. With `log_off`: 1.462 -> 1.092 % and 1.268 -> 0.618 %. Nearly all of
  this is the change of read kernel: the same cubic read in the 1.0.0 fits (`samp_cubic`) gave
  0.543 and 0.575 % (`log_on`), now 0.542 and 0.565 %.
- **The bilinear read is unchanged:** `samp_bilinear` 1.108 and 1.247 % (`log_on`) against the
  old `ref_default`'s 1.106 and 1.253 %.
- **Medians moved little, single inputs did move.** For the cubic read, `log_on`, 32 % of the
  disk inputs are lower by more than 2 % and 42 % higher (54 and 23 % on the ellipticals): the
  fitter changes between 1.0.0 and 1.7.0 move individual profiles both ways.
- **Harmonics** (`samp_cubic_ea`, `log_on` / `log_off`, median ratio): ellipticals 1.126 ->
  1.083, still worse on the small, noisy images (z = 0.35 and 0.5: worse on 86 and 95 % of
  inputs, was 89 and 97 %); outer zone 1.190 -> 1.148 (ellipticals) and 1.189 -> 1.119 (disks).
  The disks still gain everywhere but the outer zone (0.477 -> 0.468).
- **Conclusions that hold:** isoster never fails (0 of 47,466 fits); the cubic read halves the
  error on the ellipticals and lowers it by a quarter on the disks; the headline arm beats both
  other tools on most inputs; harmonics help on the disks and on large, bright ellipticals and
  cost in the outer zone; the clipped mean beats the median; the kernel-switch rules fire where
  they did and replay exactly; the default is worse than the bilinear read by more than 20 % on
  1 of 837 and 1 of 1,800 inputs (plain cubic in the 1.0.0 fits: 1 and 3).
- **Conclusions that changed:** the default now beats AutoProf on 81 % (ellipticals) and 69 %
  (disks) of inputs with `log_off`, not 30 and 39 %; outer damping no longer costs accuracy
  (1.3.0 rule); the native renderer is no longer worse than `log_off` on the ellipticals; the
  arms that inherit the default now read cubically and sit with plain cubic, not with the
  bilinear read. Details under [Combined summary](#combined-summary-1-0-0-fits-against-1-7-0-fits).
- **Not re-measured:** the speed paragraph of the 2026-10-11 record (isoster 0.065 s per fit;
  photutils 100 to 137 and AutoProf 116 to 152 times slower) was measured with isoster 1.0.0
  and is labelled so there. The fit times of this re-fit were taken on a shared machine and are
  not speed evidence. Speed on isoster 1.7.0:
  [speed against photutils](2026-12-05-speed-vs-photutils-1-7-0.md) and
  [technical-chapter timings](2026-12-05-technical-chapter-timings-1-7-0.md); the three-way
  timing with AutoProf is a later unit (B7).

## What was run

isoster 1.7.0, package code at git `7f72433`; `git diff --quiet 7f72433 -- isoster/` succeeded, and the frozen export's `isoster/`
is identical to `git archive 7f72433 isoster/` (`diff -r`, no output).

- **Only isoster was re-fitted.** Same images (`mock_data/`, generator commit `8632e1f`), same
  17 isoster arms as the 2026-10-10 campaigns, plus `samp_bilinear` (18 arms). The photutils
  and AutoProf folders of the 2026-10-10 campaigns (4 arms each) are symbolic links in the new
  tree, made by `benchmarks/exhausted/campaigns/link_tool_results.py`, which checks that the
  two campaigns describe each input identically and refuses to replace anything. Nothing of
  theirs was re-fitted, copied, moved or changed: after the run, no file or folder in the two
  2026-10-10 fit trees, the two 2026-11-29 scorings or the two 2026-10-10/11 switch-radius
  folders was newer than the start of this unit (`find -newer`, 0 entries in each of the six).
- **Campaigns.** `benchmarks/exhausted/configs/campaign.round2_{huang2013,s4g}_2026_12_05.yaml`
  (and `campaign.round2_sample_2026_12_05.yaml` for the small sample), output
  `<root>/fits/round2_{huang2013,s4g}_2026_12_05/`. New names, so `skip_existing` could not
  reuse a 1.0.0 profile. Eight galaxies in parallel, as in 2026-10-10. Root:
  `/Volumes/galaxy/isophote/publication_single_band_round2_2026_10_10` (a USB disk).
- **Frozen export.** `git archive 0b0b2e6` (the configurations and scripts of this unit) into
  `<root>/source/isoster_b5_0b0b2e6`, version set to `1.7.0+sessionb`, environment made with
  `uv sync --frozen --extra dev` (Python 3.12.11, NumPy 2.3.5, SciPy 1.17.0, Numba 0.63.1,
  astropy 7.2.0, photutils 2.3.0, pandas 3.0.6). `isoster.__file__` was
  `<root>/source/isoster_b5_0b0b2e6/isoster/__init__.py`, `isoster.__version__`
  `1.7.0+sessionb`. A one-line `.git` file in the export points to a shallow bare clone holding
  only `0b0b2e6`, so `environment.json` (`git_sha`) and each scoring `provenance.json`
  (`analysis_commit`) name that commit.
- **Scoring: the same as 2026-11-29.** `round2_small_sample.py` (file SHA-256
  `782eff0767b7…`, the same file as in 2026-11-29's `provenance.json`), mock generator
  `8632e1f`, `profit-cli` SHA-256 `dee3b2445fea…`, 8 workers, `inner_cut_pix` 2.0. The truth
  image was regenerated and matched every campaign image exactly (the script stops otherwise).
- **Machine.** Mac Studio (Mac13,2, Apple M1 Ultra, 20 cores, 128 GB), shared: the SGA-2020
  re-fit of unit B6 and another user's Python jobs ran at the same time. The fit times in the
  run records were measured under this load and are not speed evidence.

Every step ran through `outputs/benchmark_session_b/b5/run_b5.sh` (from the export; it logs
the load average and wall time of each step), the tables through `analyze_b5.sh`:

```
# in <root>/source/isoster_b5_0b0b2e6, each command as `uv run --frozen --no-sync python ...`
-m benchmarks.exhausted.orchestrator.cli run benchmarks/exhausted/configs/campaign.round2_<ds>_2026_12_05.yaml
-m benchmarks.exhausted.campaigns.link_tool_results --source <root>/fits/round2_<ds>_2026_10_10 \
   --target <root>/fits/round2_<ds>_2026_12_05 --dataset <ds>
-m benchmarks.exhausted.analysis.round2_small_sample --campaign <root>/fits/round2_<ds>_2026_12_05 \
   --dataset <ds> --output <root>/analysis/<ds>_full_2026_12_05 \
   --mock-source <root>/source/isophote_test_8632e1f --profit-cli <profit-cli> --workers 8
-m benchmarks.exhausted.analysis.round2_switch_radius --campaign <root>/fits/round2_<ds>_2026_12_05 \
   --dataset <ds> --output <root>/analysis/<ds>_switch_radius_2026_12_05 --workers 8
-m benchmarks.exhausted.analysis.round2_rescore_tables <root>/analysis 2026_11_29 2026_12_05 \
   --before-arm samp_bilinear=ref_default
-m benchmarks.exhausted.analysis.round2_combined_summary \
   --analysis huang2013=<A>/huang2013_full_2026_12_05 s4g=<A>/s4g_full_2026_12_05 \
   --switch huang2013=<A>/huang2013_switch_radius_2026_12_05 s4g=<A>/s4g_switch_radius_2026_12_05 \
   --bilinear-arm samp_bilinear
-m benchmarks.exhausted.analysis.round2_combined_summary \
   --analysis huang2013=<A>/huang2013_full_2026_11_29 s4g=<A>/s4g_full_2026_11_29 \
   --switch huang2013=<A>/huang2013_switch_radius_2026_10_10 s4g=<A>/s4g_switch_radius_2026_10_11 \
   --bilinear-arm ref_default          # the 1.0.0 fits through the same script, for "before"
```

`--before-arm samp_bilinear=ref_default` compares the new bilinear arm with the old
`ref_default`, which was the bilinear read; `--bilinear-arm` names the bilinear arm that the
combined summary's regression and win tables use as the reference.

## Run times and load

Load averages are the one-minute values printed by `uptime` at the start and end of each step.

| step | Huang2013 (837 inputs) | S4G (1,800 inputs) |
|---|---|---|
| isoster fits, 18 arms | 15,066 ok, 0 failed; 4208 s, 11:41:41-12:51:49; load 8.52 -> 7.52 | 32,400 ok, 0 failed; 8771 s, 12:51:49-15:18:00; load 7.63 -> 9.60 |
| photutils and AutoProf links | 1,674 links; 81 s | 3,600 links; 383 s |
| scoring (`round2_small_sample`) | 4520 s, 15:25:44-16:41:04; load 5.28 -> 7.39 | 7334 s, 16:41:04-18:43:18; load 7.39 -> 7.54 |
| switch radius | 243 s; load 7.54 -> 6.75 | 294 s; load 6.75 -> 6.91 |
| tables (`analyze_b5.sh`, both samples) | 18:58:02-18:59:58 | |

The scorer read 21,762 and 46,800 run records (isoster 15,066 and 32,400; photutils and AutoProf
3,348 and 7,200 each, all through the links).

**Small sample first.** Three galaxies per sample (Huang2013 ESO185-G054, NGC1172, NGC1600 with
9 scenarios each; S4G ESO012-010, NGC1326, NGC4409 with 6 each; 810 fits) were run end to end
before the full campaigns (`campaign.round2_sample_2026_12_05.yaml`). Fits 413 s (11:17:43 to
11:24:36, six galaxies in parallel, load 7.06 -> 10.75), all ok. Summed run time of a galaxy's
18 arms over its scenarios: Huang2013 258.1, 316.4 and 704.4 s; S4G 120.3, 135.8 and 150.2 s.
Scoring 606 s (Huang2013) and 120 s (S4G); switch radius 13 and 11 s, every refit replaying the
saved profile. On these inputs `samp_cubic_ea` `log_on` gave 0.622 against 0.619 % (Huang2013,
27 inputs) and 0.660 against 0.659 % (S4G, 18). Nothing was written into the old folders.

## What differs between the two sets of fits

The images, the arm settings (`benchmarks/exhausted/configs/isoster_arms.yaml`), the campaign
settings and the scorer are the same; the package is not. Checked on every input of both
samples with `check_refit.py` (outputs `check_refit_<dataset>_full.txt`):

- **Read kernel.** `ref_default` and every arm that does not set `sampling_interpolation`
  (`geom_ea`, `geom_simul`, `geom_simul_ea`, `harm_simul_ea`, `int_median`, `lsb_autolock`,
  `reg_outer_damp`, `stack_all`) read bilinearly in the 1.0.0 fits and cubically now (the
  default since 1.1.0): 7,533 (Huang2013) and 16,200 (S4G) configurations changed `sampling_interpolation`
  from `bilinear` to `cubic`. On 1.7.0 `ref_default` and `samp_cubic` are the same
  configuration, and their profiles are identical in every column of every ring on
  all 837 and all 1,800 inputs. `samp_bilinear` is the old bilinear read, fitted with 1.7.0.
- **Outer regularization.** The configuration keys of the rule that 1.3.0 replaced are gone
  from every configuration (`outer_reg_mode`, `outer_reg_weights`, `outer_reg_ref_sma_factor`
  removed; `outer_reg_sma_onset` 50 -> none; `outer_reg_strength` 2 -> 3; new
  `outer_reg_tolerance`). They act only in the three arms that switch the regularization on
  (`reg_outer_damp`, `samp_cubic_ea_outer_damp`, `stack_all`), which now use the noise-scaled
  rule of 1.3.0; 1.7.0 also turns on `geometry_convergence` for them (the configuration
  validation says so in the fit log). No other key differs.
- **Code, not configuration.** Between 1.0.0 and 1.7.0 the single-band fitter changed in ways
  no configuration key shows; among them: harmonics are stored only on rings with stop code 0
  or 2 whose relative gradient error is within `maxgerr` (1.1.2, 1.2.0), measured on the
  iteration whose geometry the ring reports (1.2.4) and normalized by a centred gradient
  (1.4.0); the ring iteration is compiled (1.4.1); since 1.6.0 the rings of the gradient are
  clipped like the fitted ring, the reported intensity is the average of the clipped samples,
  the central pixel is read at the centre of the innermost accepted ring, and a failed first
  ring gets a moment-based rescue. 1.7.0 changes multi-band fits only.
- **Scorer.** Unchanged (same file, same settings, see above). The renderer it calls is now
  1.7.0's: since 1.2.3 the log-linear renderer switches to linear interpolation only in the
  intervals next to a ring of non-positive intensity, not over the whole model (the caveat of
  the 2026-11-29 record). Profiles with such a ring, per arm: `samp_cubic_ea` 45 of 837 (Huang2013) and 36 of
  1,800 (S4G), `ref_default` 49 and 38, `samp_bilinear` 42 and 23 (in the 1.0.0 fits 41 and 28
  for `samp_cubic_ea`). The scorer's step
  that zeroes the harmonics of rings that 1.2.0 would not store (written for the 1.0.0
  profiles) zeroed none of the 1.7.0 harmonics (0 of 3,155,708 and 7,157,284 stored
  non-zero values).
- **Common pixel support.** All models of an input are scored on the pixels where every model
  is finite, so new isoster profiles (and the extra arm) also move the photutils and AutoProf
  numbers slightly, although their profiles are the same files.

## Headline numbers by zone

Paired medians and win fractions of the two headline arms, in all four zones, from
`zone_wins.py` (the rules of `round2_rescore_tables`, with a zone loop). The 1.0.0 column of
`samp_bilinear` is the old `ref_default` (bilinear); `samp_cubic` is the same cubic read in both
fits, so it separates the fitter changes from the change of default.

### S4G (disks): 1,800 inputs

| model | zone | median, 1.0.0 fits | median, 1.7.0 fits | % wins vs best AutoProf, 1.0.0 | 1.7.0 | % wins vs best photutils, 1.0.0 | 1.7.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| `samp_cubic_ea` `log_on` | all | 0.450 | 0.437 | 95 | 96 | 97 | 98 |
| `samp_cubic_ea` `log_off` | all | 1.011 | 1.008 | 95 | 96 | 66 | 66 |
| `ref_default` `log_on` | all | 1.106 | 0.542 | 72 | 95 | 86 | 96 |
| `ref_default` `log_off` | all | 1.462 | 1.092 | 39 | 69 | 36 | 61 |
| `samp_bilinear` `log_on` | all | 1.106 | 1.108 | 72 | 72 | 86 | 83 |
| `samp_bilinear` `log_off` | all | 1.462 | 1.462 | 39 | 39 | 36 | 36 |
| `samp_cubic` `log_on` | all | 0.543 | 0.542 | 94 | 95 | 95 | 96 |
| `samp_cubic` `log_off` | all | 1.098 | 1.092 | 68 | 69 | 61 | 61 |
| `samp_cubic_ea` `log_on` | inner | 0.183 | 0.188 | 96 | 97 | 99 | 99 |
| `samp_cubic_ea` `log_off` | inner | 0.563 | 0.560 | 87 | 88 | 78 | 78 |
| `ref_default` `log_on` | inner | 1.014 | 0.257 | 61 | 96 | 79 | 97 |
| `ref_default` `log_off` | inner | 1.242 | 0.590 | 38 | 69 | 38 | 75 |
| `samp_bilinear` `log_on` | inner | 1.014 | 1.022 | 61 | 60 | 79 | 76 |
| `samp_bilinear` `log_off` | inner | 1.242 | 1.242 | 38 | 38 | 38 | 38 |
| `samp_cubic` `log_on` | inner | 0.248 | 0.257 | 96 | 96 | 98 | 97 |
| `samp_cubic` `log_off` | inner | 0.591 | 0.590 | 69 | 69 | 75 | 75 |
| `samp_cubic_ea` `log_on` | mid | 0.621 | 0.597 | 94 | 94 | 92 | 92 |
| `samp_cubic_ea` `log_off` | mid | 1.236 | 1.234 | 92 | 92 | 49 | 49 |
| `ref_default` `log_on` | mid | 0.965 | 0.764 | 82 | 93 | 83 | 90 |
| `ref_default` `log_off` | mid | 1.610 | 1.353 | 43 | 56 | 32 | 42 |
| `samp_bilinear` `log_on` | mid | 0.965 | 1.004 | 82 | 83 | 83 | 76 |
| `samp_bilinear` `log_off` | mid | 1.610 | 1.611 | 43 | 44 | 32 | 32 |
| `samp_cubic` `log_on` | mid | 0.713 | 0.764 | 92 | 93 | 93 | 90 |
| `samp_cubic` `log_off` | mid | 1.345 | 1.353 | 56 | 56 | 42 | 42 |
| `samp_cubic_ea` `log_on` | outer | 0.851 | 0.775 | 63 | 69 | 61 | 66 |
| `samp_cubic_ea` `log_off` | outer | 0.703 | 0.703 | 82 | 82 | 75 | 76 |
| `ref_default` `log_on` | outer | 0.794 | 0.781 | 69 | 69 | 68 | 66 |
| `ref_default` `log_off` | outer | 0.660 | 0.718 | 82 | 77 | 82 | 74 |
| `samp_bilinear` `log_on` | outer | 0.794 | 0.729 | 69 | 75 | 68 | 75 |
| `samp_bilinear` `log_off` | outer | 0.660 | 0.659 | 82 | 82 | 82 | 82 |
| `samp_cubic` `log_on` | outer | 0.857 | 0.781 | 63 | 69 | 59 | 66 |
| `samp_cubic` `log_off` | outer | 0.719 | 0.718 | 76 | 77 | 73 | 74 |

### Huang2013 (ellipticals): 837 inputs

| model | zone | median, 1.0.0 fits | median, 1.7.0 fits | % wins vs best AutoProf, 1.0.0 | 1.7.0 | % wins vs best photutils, 1.0.0 | 1.7.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| `samp_cubic_ea` `log_on` | all | 0.568 | 0.535 | 74 | 75 | 92 | 93 |
| `samp_cubic_ea` `log_off` | all | 0.619 | 0.620 | 85 | 85 | 97 | 97 |
| `ref_default` `log_on` | all | 1.253 | 0.565 | 32 | 76 | 74 | 93 |
| `ref_default` `log_off` | all | 1.268 | 0.618 | 30 | 81 | 70 | 96 |
| `samp_bilinear` `log_on` | all | 1.253 | 1.247 | 32 | 32 | 74 | 82 |
| `samp_bilinear` `log_off` | all | 1.268 | 1.267 | 30 | 30 | 70 | 69 |
| `samp_cubic` `log_on` | all | 0.575 | 0.565 | 74 | 76 | 91 | 93 |
| `samp_cubic` `log_off` | all | 0.620 | 0.618 | 81 | 81 | 96 | 96 |
| `samp_cubic_ea` `log_on` | inner | 0.173 | 0.181 | 87 | 88 | 99 | 99 |
| `samp_cubic_ea` `log_off` | inner | 0.232 | 0.232 | 93 | 93 | 98 | 98 |
| `ref_default` `log_on` | inner | 1.088 | 0.190 | 30 | 88 | 83 | 99 |
| `ref_default` `log_off` | inner | 1.099 | 0.234 | 27 | 91 | 71 | 98 |
| `samp_bilinear` `log_on` | inner | 1.088 | 1.087 | 30 | 29 | 83 | 84 |
| `samp_bilinear` `log_off` | inner | 1.099 | 1.098 | 27 | 27 | 71 | 71 |
| `samp_cubic` `log_on` | inner | 0.191 | 0.190 | 87 | 88 | 99 | 99 |
| `samp_cubic` `log_off` | inner | 0.234 | 0.234 | 91 | 91 | 98 | 98 |
| `samp_cubic_ea` `log_on` | mid | 0.648 | 0.620 | 62 | 64 | 83 | 87 |
| `samp_cubic_ea` `log_off` | mid | 0.836 | 0.834 | 72 | 72 | 81 | 81 |
| `ref_default` `log_on` | mid | 1.236 | 0.676 | 47 | 64 | 77 | 86 |
| `ref_default` `log_off` | mid | 1.352 | 0.858 | 40 | 60 | 63 | 79 |
| `samp_bilinear` `log_on` | mid | 1.236 | 1.225 | 47 | 49 | 77 | 83 |
| `samp_bilinear` `log_off` | mid | 1.352 | 1.353 | 40 | 40 | 63 | 63 |
| `samp_cubic` `log_on` | mid | 0.686 | 0.676 | 61 | 64 | 82 | 86 |
| `samp_cubic` `log_off` | mid | 0.858 | 0.858 | 60 | 60 | 79 | 79 |
| `samp_cubic_ea` `log_on` | outer | 4.204 | 4.041 | 42 | 44 | 35 | 41 |
| `samp_cubic_ea` `log_off` | outer | 3.671 | 3.756 | 59 | 58 | 52 | 51 |
| `ref_default` `log_on` | outer | 3.949 | 4.069 | 45 | 44 | 41 | 39 |
| `ref_default` `log_off` | outer | 3.552 | 3.833 | 60 | 51 | 60 | 53 |
| `samp_bilinear` `log_on` | outer | 3.949 | 3.778 | 45 | 49 | 41 | 48 |
| `samp_bilinear` `log_off` | outer | 3.552 | 3.568 | 60 | 60 | 60 | 60 |
| `samp_cubic` `log_on` | outer | 4.321 | 4.069 | 40 | 44 | 34 | 39 |
| `samp_cubic` `log_off` | outer | 3.826 | 3.833 | 51 | 51 | 53 | 53 |

## Full-aperture tables

Output of `round2_rescore_tables` ("before" = 1.0.0 fits). "% better / worse by > 2 %" counts
inputs whose RMS moved by more than 2 % between the two fits. photutils and AutoProf profiles
are the same files; their numbers move only through the common pixel support.

### S4G

| model | n | median before | median now | p90 now | % better by > 2 % | % worse by > 2 % | % wins vs best AutoProf | % wins vs best photutils | % wins vs best AutoProf before | % wins vs best photutils before |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `isoster` `ref_default` `log_off` | 1800 | 1.462 | 1.092 | 2.91 | 92 | 2 | 69 | 61 | 39 | 36 |
| `isoster` `ref_default` `native` | 1800 | 1.156 | 0.598 | 1.81 | 91 | 4 | 90 | 94 | 68 | 52 |
| `isoster` `ref_default` `log_on` | 1800 | 1.106 | 0.542 | 1.77 | 91 | 5 | 95 | 96 | 72 | 86 |
| `isoster` `samp_bilinear` `log_off` | 1800 | 1.462 | 1.462 | 3.12 | 2 | 1 | 39 | 36 | 39 | 36 |
| `isoster` `samp_bilinear` `native` | 1800 | 1.156 | 1.163 | 2.07 | 11 | 23 | 68 | 51 | 68 | 52 |
| `isoster` `samp_bilinear` `log_on` | 1800 | 1.106 | 1.108 | 2.03 | 13 | 24 | 72 | 83 | 72 | 86 |
| `isoster` `samp_cubic` `log_off` | 1800 | 1.098 | 1.092 | 2.91 | 4 | 2 | 69 | 61 | 68 | 61 |
| `isoster` `samp_cubic` `native` | 1800 | 0.601 | 0.598 | 1.81 | 25 | 34 | 90 | 94 | 90 | 93 |
| `isoster` `samp_cubic` `log_on` | 1800 | 0.543 | 0.542 | 1.77 | 32 | 42 | 95 | 96 | 94 | 95 |
| `isoster` `samp_cubic_ea` `log_off` | 1800 | 1.011 | 1.008 | 2.52 | 3 | 2 | 96 | 66 | 95 | 66 |
| `isoster` `samp_cubic_ea` `native` | 1800 | 0.524 | 0.506 | 1.50 | 40 | 26 | 92 | 96 | 91 | 95 |
| `isoster` `samp_cubic_ea` `log_on` | 1800 | 0.450 | 0.437 | 1.46 | 46 | 32 | 96 | 98 | 95 | 97 |
| `isoster` `samp_cubic_snr200` `log_off` | 1800 | 1.085 | 1.092 | 2.91 | 2 | 2 | 69 | 62 | 69 | 62 |
| `isoster` `samp_cubic_snr200` `native` | 1800 | 0.591 | 0.599 | 1.84 | 24 | 35 | 90 | 95 | 90 | 95 |
| `isoster` `samp_cubic_snr200` `log_on` | 1800 | 0.537 | 0.538 | 1.78 | 32 | 42 | 95 | 97 | 95 | 97 |
| `photutils` `baseline_median` `native` | 1658 | 1.923 | 1.924 | 3.64 | 0 | 0 | 33 | 16 | 33 | 16 |
| `photutils` `baseline_median` `log_on` | 1658 | 1.257 | 1.257 | 3.46 | 0 | 0 | 59 | - | 59 | - |
| `autoprof` `baseline` `native` | 1773 | 1.743 | 1.743 | 5.42 | 0 | 0 | 10 | 37 | 10 | 37 |
| `autoprof` `baseline` `log_off` | 1773 | 1.539 | 1.539 | 4.62 | 0 | 0 | - | 41 | - | 41 |

Harmonics on against off, 1.7.0 fits (the 1.0.0 values are in the
[2026-11-29 record](2026-11-29-round2-rescore-1-2-2.md)):

| zone | inputs | n | median ratio | % worse by > 2 % | % better by > 2 % |
|---|---:|---:|---:|---:|---:|
| all | every input | 1800 | 0.468 | 8 | 90 |
| all | depth deep | 600 | 0.470 | 6 | 92 |
| all | depth noiseless | 600 | 0.408 | 0 | 99 |
| all | depth wide | 600 | 0.559 | 18 | 80 |
| all | z = 0.05 | 900 | 0.493 | 4 | 95 |
| all | z = 0.1 | 900 | 0.439 | 12 | 86 |
| outer | every input | 1798 | 1.119 | 61 | 14 |
| outer | depth deep | 600 | 1.199 | 90 | 9 |
| outer | depth noiseless | 599 | 1.000 | 1 | 26 |
| outer | depth wide | 599 | 1.219 | 92 | 7 |
| outer | z = 0.05 | 899 | 1.128 | 62 | 11 |
| outer | z = 0.1 | 899 | 1.111 | 61 | 17 |

### Huang2013

| model | n | median before | median now | p90 now | % better by > 2 % | % worse by > 2 % | % wins vs best AutoProf | % wins vs best photutils | % wins vs best AutoProf before | % wins vs best photutils before |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `isoster` `ref_default` `log_off` | 837 | 1.268 | 0.618 | 1.89 | 95 | 3 | 81 | 96 | 30 | 70 |
| `isoster` `ref_default` `native` | 837 | 1.320 | 0.616 | 2.22 | 95 | 3 | 69 | 93 | 29 | 38 |
| `isoster` `ref_default` `log_on` | 837 | 1.253 | 0.565 | 2.21 | 95 | 3 | 76 | 93 | 32 | 74 |
| `isoster` `samp_bilinear` `log_off` | 837 | 1.268 | 1.267 | 2.22 | 9 | 7 | 30 | 69 | 30 | 70 |
| `isoster` `samp_bilinear` `native` | 837 | 1.320 | 1.311 | 2.44 | 26 | 7 | 30 | 43 | 29 | 38 |
| `isoster` `samp_bilinear` `log_on` | 837 | 1.253 | 1.247 | 2.41 | 28 | 8 | 32 | 82 | 32 | 74 |
| `isoster` `samp_cubic` `log_off` | 837 | 0.620 | 0.618 | 1.89 | 21 | 19 | 81 | 96 | 81 | 96 |
| `isoster` `samp_cubic` `native` | 837 | 0.634 | 0.616 | 2.22 | 48 | 17 | 69 | 93 | 67 | 90 |
| `isoster` `samp_cubic` `log_on` | 837 | 0.575 | 0.565 | 2.21 | 54 | 23 | 76 | 93 | 74 | 91 |
| `isoster` `samp_cubic_ea` `log_off` | 837 | 0.619 | 0.620 | 1.84 | 19 | 22 | 85 | 97 | 85 | 97 |
| `isoster` `samp_cubic_ea` `native` | 837 | 0.627 | 0.587 | 2.23 | 47 | 16 | 69 | 93 | 67 | 91 |
| `isoster` `samp_cubic_ea` `log_on` | 837 | 0.568 | 0.535 | 2.21 | 55 | 20 | 75 | 93 | 74 | 92 |
| `isoster` `samp_cubic_snr200` `log_off` | 837 | 0.586 | 0.586 | 1.78 | 21 | 17 | 85 | 97 | 85 | 97 |
| `isoster` `samp_cubic_snr200` `native` | 837 | 0.608 | 0.595 | 2.18 | 48 | 14 | 71 | 95 | 69 | 94 |
| `isoster` `samp_cubic_snr200` `log_on` | 837 | 0.546 | 0.529 | 2.14 | 56 | 20 | 78 | 96 | 76 | 94 |
| `photutils` `baseline_median` `native` | 806 | 2.293 | 2.290 | 4.16 | 4 | 3 | 8 | 1 | 8 | 1 |
| `photutils` `baseline_median` `log_on` | 806 | 1.395 | 1.394 | 2.59 | 3 | 0 | 29 | - | 29 | - |
| `autoprof` `baseline` `native` | 820 | 1.219 | 1.218 | 2.61 | 1 | 0 | 14 | 67 | 14 | 67 |
| `autoprof` `baseline` `log_off` | 820 | 1.142 | 1.146 | 2.37 | 1 | 0 | - | 71 | - | 71 |

Harmonics on against off, 1.7.0 fits:

| zone | inputs | n | median ratio | % worse by > 2 % | % better by > 2 % |
|---|---:|---:|---:|---:|---:|
| all | every input | 837 | 1.083 | 57 | 39 |
| all | depth deep | 372 | 1.067 | 54 | 42 |
| all | depth noiseless | 93 | 0.431 | 0 | 90 |
| all | depth wide | 372 | 1.146 | 74 | 23 |
| all | z = 0.05 | 279 | 0.525 | 14 | 81 |
| all | z = 0.2 | 186 | 1.065 | 55 | 39 |
| all | z = 0.35 | 186 | 1.179 | 86 | 12 |
| all | z = 0.5 | 186 | 1.189 | 95 | 3 |
| outer | every input | 837 | 1.148 | 75 | 17 |
| outer | depth deep | 372 | 1.176 | 82 | 16 |
| outer | depth noiseless | 93 | 0.824 | 0 | 59 |
| outer | depth wide | 372 | 1.163 | 87 | 7 |
| outer | z = 0.05 | 279 | 1.002 | 46 | 39 |
| outer | z = 0.2 | 186 | 1.181 | 83 | 13 |
| outer | z = 0.35 | 186 | 1.181 | 94 | 4 |
| outer | z = 0.5 | 186 | 1.162 | 92 | 1 |

## Combined summary: 1.0.0 fits against 1.7.0 fits

`round2_combined_summary.py`, headline renderer `log_off`, run on both sets of fits
(`combined_summary_1_0_0_fits.md`, bilinear read `ref_default`; `combined_summary.md`, bilinear
read `samp_bilinear`). On the 1.0.0 fits the script reproduces the review's printout of the same
scoring (`outputs/review_pre_drafting_2026_12_03/numbers/audit_round2/combined_summary_on_1_2_2_metrics.md`)
apart from the columns and sections added in this unit. Values below are old -> new;
Huang2013 first, S4G second. The 2026-10-11 record quotes the original scoring of the same fits
(commit `971b9ed`), so its numbers differ from the "old" ones here by the two later rescorings
(2026-10-22 and 2026-11-29).

**Reliability.** isoster ran 15,066 + 32,400 fits without a failure (0 -> 0). photutils and
AutoProf outcomes are unchanged (same files): photutils `baseline_median` 31 and 142 failed
inputs, AutoProf `baseline` 17 and 27.

**Truth RMS, `log_off`, median per zone** (all / inner / mid / outer):

| arm | Huang2013 | S4G |
|---|---|---|
| `ref_default` (old bilinear, new cubic) | 1.2677 / 1.0985 / 1.3516 / 3.5516 -> 0.6176 / 0.2335 / 0.8578 / 3.8328 | 1.4616 / 1.2422 / 1.6102 / 0.6599 -> 1.0924 / 0.5902 / 1.3527 / 0.718 |
| `samp_bilinear` (1.7.0) | 1.2668 / 1.0984 / 1.3526 / 3.5675 | 1.4616 / 1.2421 / 1.6112 / 0.6589 |
| `samp_cubic` | 0.6198 / 0.2335 / 0.858 / 3.8264 -> 0.6176 / 0.2335 / 0.8578 / 3.8328 | 1.0979 / 0.5909 / 1.3446 / 0.7191 -> 1.0924 / 0.5902 / 1.3527 / 0.718 |
| `samp_cubic_ea` | 0.6191 / 0.2318 / 0.8355 / 3.6714 -> 0.6204 / 0.2318 / 0.8344 / 3.7557 | 1.0108 / 0.5633 / 1.2363 / 0.703 -> 1.0082 / 0.5601 / 1.2337 / 0.7027 |
| `samp_cubic_snr200` | 0.5856 / 0.2334 / 0.8418 / 3.4492 -> 0.5859 / 0.2336 / 0.8378 / 3.4828 | 1.0855 / 0.5902 / 1.34 / 0.6862 -> 1.0917 / 0.5902 / 1.3306 / 0.6812 |
| `samp_cubic_rms010` | 0.5946 -> 0.6062 (all) | 1.0899 -> 1.0861 (all) |
| `samp_cubic_outer2re` (oracle) | 0.5992 / 3.4518 -> 0.5998 / 3.4825 (all / outer) | 1.0916 / 0.6493 -> 1.0918 / 0.6576 (all / outer) |
| photutils `baseline_median` | 1.3998 -> 1.3997 (all) | 1.6553 -> 1.6551 (all) |
| AutoProf `baseline` | 1.1416 -> 1.1456 (all) | 1.5392 -> 1.5392 (all) |

The cubic read against the bilinear one, both on 1.7.0: 0.6176 against 1.2668 % (ellipticals),
1.0924 against 1.4616 % (disks); inner zone 0.2335 against 1.0984 and 0.5902 against 1.2421.
The outer zone stays the place where the bilinear read is better (3.5675 against 3.8328 and
0.6589 against 0.718), as in the 1.0.0 fits.

**Wins against AutoProf `baseline`, `log_off`, zone `all`:** `ref_default` 0.2976 -> 0.8098 and
0.3897 -> 0.6881 (the default changed kernel); `samp_cubic` 0.8061 -> 0.8098 and 0.6842 ->
0.6881; `samp_cubic_ea` 0.8549 -> 0.8512 and 0.9543 -> 0.9554; `samp_bilinear` 0.3 and 0.392.
Outer zone: `ref_default` 0.5134 and 0.7702, `samp_bilinear` 0.6037 and 0.8233,
`samp_cubic_ea` 0.5793 and 0.8216. EA against plain cubic: 0.7001 -> 0.681 and 0.9522 -> 0.9483.

**Flux bias** (median signed / absolute, zone `all`): default 0.198 / 0.2361 -> 0.0699 / 0.152
and 0.101 / 0.1263 -> 0.0221 / 0.0582; the bilinear read on 1.7.0 0.1909 / 0.2326 and 0.0977 /
0.1256; `samp_cubic_ea` 0.0935 / 0.1486 -> 0.0938 / 0.1508 and 0.0441 / 0.0544 -> 0.0417 /
0.0526. photutils `baseline_median` stays the most biased (0.4993 and 0.2338 signed).

**Data residual in noise units** (noisy inputs, all / inner): default 1.0432 / 3.4068 -> 1.0006
/ 0.965 and 1.8609 / 11.5581 -> 1.3794 / 4.3852; `samp_bilinear` 1.0442 / 3.4068 and 1.8561 /
11.5574; `samp_cubic_ea` 1.0005 / 0.961 -> 1.0005 / 0.9619 and 1.3238 / 4.1881 -> 1.3217 /
4.1825. The ellipticals are at the noise with the cubic read; on the disks every tool stays
above it (AutoProf 1.8739, photutils 2.0078).

**Geometry.** Default: median centre offset 0.0197 -> 0.0222 px and 0.002 -> 0.0023 px; largest
offset of a fit 1.3801 -> 1.3126 and 0.3973 -> 0.4093 px; converged fraction 0.9833 -> 0.9792
and 1 -> 1. The new values equal those of `samp_cubic` (0.0222, 1.3126, 0.9792), so the change
is the kernel; `samp_bilinear` gives 0.0197, 1.3737, 0.9825. Rings per fit 53 and 55, unchanged.

**Regressions** (full-aperture ratio per input, count worse by more than 20 %). Against the
bilinear read: `samp_cubic` 1 -> 1 (worst 1.2172 -> 1.2837) and 3 -> 1 (1.2541 -> 1.2614);
`samp_cubic_ea` 1 -> 1 (1.299 -> 1.2161) and 2 -> 1 (1.2506 -> 1.2375); median ratio
`samp_cubic` 0.5286 -> 0.5237 and 0.8086 -> 0.8086. Against plain cubic: `samp_cubic_ea` 3 -> 2
(1.2464 -> 1.257) and 0 -> 1 (1.1245 -> 1.2452); `samp_cubic_outer2re` 10 -> 10 on the
ellipticals. The eccentric-anomaly tail on the disks quoted in 2026-10-11 (155 inputs) was
already absent in the 2026-11-29 scoring of the 1.0.0 fits (2) and stays absent (1).

**Kernel switch.** Every switch refit replayed its saved profile exactly (1.0000, both samples).
Firing fractions are unchanged except S4G `snr200` on noiseless images (0.2783 -> 0.2767).
The switch radii (10/50/90 % quantiles, units of R_ref) changed in five places: Huang2013
`rms010` wide median 1.9215 -> 1.9185 and 90 % 3.0922 -> 3.0856, `snr200` deep 90 % 4.2943 ->
4.3087; S4G `snr200` noiseless 0.3082 / 0.5563 / 1.2525 -> 0.3078 / 0.5518 / 1.2162. Outer zone by
depth, ellipticals `wide`: plain cubic 6.2789 -> 6.419, `snr200` 5.7427 -> 5.7673, bilinear
5.8211 -> 5.8488; the switch still repairs the cubic read's outer-zone noise on the ellipticals.
Disks `deep`: the 2 R_ref oracle 0.6258 -> 0.6257 still beats `snr200` 0.6785 -> 0.6766.

**Integrator.** `int_median` used to read bilinearly and now reads cubically: median 0.6402
against mean 0.6176 % and 1.1001 against 1.0924 % (the median is better on a fraction
0.3393 and 0.2589 of the inputs; was 1.3251 against 1.2677 and 1.5171 against 1.4616 with bilinear reads). With cubic +
EA: 0.6373 against 0.6204 and 1.0128 against 1.0082 (0.3751 and 0.3306). The mean stays.

**Outer regularization (changed).** On 1.0.0 outer damping on top of cubic + EA cost accuracy
(`samp_cubic_ea_outer_damp` 0.712 against `samp_cubic_ea` 0.619 %, 1.089 against 1.011 %;
`summary.md`, `log_off`). With the 1.3.0 rule it does not: 0.601 against 0.620 % and 1.006
against 1.008 %. `reg_outer_damp` (now cubic) 0.602 and 1.094 % against the default's 0.618 and
1.092 %.

**Arms that inherit the default.** `geom_ea`, `geom_simul`, `geom_simul_ea`, `harm_simul_ea`,
`lsb_autolock`, `stack_all` read bilinearly in the 1.0.0 fits (1.249 to 1.354 % and 1.389 to
1.555 %) and cubically now: 0.61 to 0.622 % (ellipticals) and 1.008 to 1.104 % (disks). On the
disks the three with eccentric-anomaly sampling (`geom_ea`, `geom_simul_ea`, `harm_simul_ea`,
1.008 to 1.012 %) sit with `samp_cubic_ea` (1.008 %), the others with plain cubic (1.092 %).

**Renderer dependence (changed in one place).** On the ellipticals the order switch arms <
plain cubic < bilinear read holds under all six renderers. On the disks it holds under five; in
the native render `samp_cubic_snr200` (0.5986) is now just above plain cubic (0.5977). The
native render of the default on the ellipticals is no longer worse than `log_off` (0.6164
against 0.6176; plain cubic in the 1.0.0 fits 0.6339 against 0.6198).

## What still holds, what changed

Holds: isoster does not fail; the cubic read is the largest single gain (over the full
aperture it halves the ellipticals' error and lowers the disks' by a quarter; in the inner zone
it cuts both by more than half); the
headline arm `samp_cubic_ea` with harmonics beats AutoProf and photutils on 96 and 98 % of disk
inputs and 75 and 93 % of elliptical inputs; with harmonics it is the lowest arm on the disks
(0.437 %, shared with `geom_ea`, the same settings on 1.7.0), while on the ellipticals four arms
are lower (`samp_cubic_ea_outer_damp` 0.518, `samp_cubic_snr200` 0.529, `samp_cubic_ea_median`
0.53, `harm_simul_ea` 0.533 against 0.535 %; `summary.md`, `log_on`; the fourth was missed until
the independent check B9); harmonics are
signal on the disks and on large, bright ellipticals and noise on small, noisy ones and in the
outer zone; the bilinear read keeps an edge in the outer zone; the switch rules behave as
before; the clipped mean stays; regressions are rare.

Changed: the default configuration is now the cubic read, so every number quoted for "the
default" in the 2026-10-11 and 2026-11-29 records (bilinear) is replaced by the much better one
above; outer damping (1.3.0 rule) is neutral to slightly helpful instead of costly; the
harmonic penalty in the outer zone is smaller; the native renderer no longer trails `log_off` on
the ellipticals; on single inputs the 1.7.0 fits differ by more than 2 % from the 1.0.0 ones
far more often than the medians suggest.

Not re-derived here: the speed paragraph of the 2026-10-11 record (isoster 1.0.0, labelled
there); the per-dataset full-campaign records of 2026-10-10 and 2026-10-11 and the small-sample
record (their numbers are 1.0.0 fits; this record replaces their headline values); the
photutils and AutoProf fits themselves (reused). The `docs/publication/README.md` "Main record"
paragraph and the method-code consistency audit's speed line are left to unit B8.

## Files

Root `/Volumes/galaxy/isophote/publication_single_band_round2_2026_10_10`:

- fits: `fits/round2_{huang2013,s4g}_2026_12_05/` (isoster profiles; `photutils`, `autoprof`
  links; `linked_tool_results_<dataset>.json`), sample `fits/round2_sample_2026_12_05/`;
- scoring: `analysis/{huang2013,s4g}_full_2026_12_05/` (`fit_metrics.csv`, `summary.md`,
  `provenance.json`), switch `analysis/{huang2013,s4g}_switch_radius_2026_12_05/`, sample
  `analysis/sample_*_2026_12_05/`;
- tables: `analysis/combined_2026_12_05/` (`rescore_tables.md`, `zone_wins.md`,
  `combined_summary.md`, `combined_summary_1_0_0_fits.md`);
- frozen export `source/isoster_b5_0b0b2e6/`.

In the repository (untracked, `outputs/benchmark_session_b/b5/`): `run_b5.sh`, `analyze_b5.sh`,
`zone_wins.py`, `check_refit.py`, `fit_times.py`, `sample_compare.py`, `compare_combined.py`,
their outputs, and `logs/` (every step's log, the guard logs, copies of the tables).
Commits: `0b0b2e6` (campaign files, `link_tool_results.py`, scoring options); this record and
the notes atop the superseded records are in the commit that adds this file.
