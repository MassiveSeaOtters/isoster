# Publication workspace

## Which code produced the headline numbers (2026-12-08)

The package is at 1.8.0 (released 2026-12-26). **The paper's numbers come from
isoster 1.7.0** (package code at git `7f72433`) or, where a row says so, an older version.
1.8.0 makes fits faster, makes `fix_pa=True` hold the position angle, and takes the PA
change of the central regularization over half a turn (both options are off by default); it
also corrects defects at unusual inputs. Other results agree with 1.7.0 to rounding, except
on rings that never settle. So no timing below describes 1.8.0, and no accurate timing of
1.8.0 exists. Session B (2026-12-05 to 08; spec
`docs/specs/2026-12-05-session-b-evidence.md`) re-measured the headline numbers on that
code. The dated records `reference/2026-12-05-*.md` and `reference/2026-12-08-*.md` hold the
new values, and each one says which older record it supersedes. A row marked
"history" may be quoted only with its version. An independent check of a sample of the new
numbers (unit B9) has not been made yet. Items N1-N9 refer to the pre-drafting review
(`docs/archive/review-pre-drafting-2026-12-03.md`).

| Number | Where it is recorded | Code that produced it | Status |
|---|---|---|---|
| Median 58x over `photutils.isophote` (237 of 243 configurations) | `benchmarks/performance/reference_speedup.json` | measured with isoster 1.7.0 on 2026-12-05 (package code at git `7f72433`) | Re-measured on 1.7.0 (B3, N1a): record `reference/2026-12-05-speed-vs-photutils-1-7-0.md`; controlled protocol, 5 timings per tool and configuration. Supersedes the isoster 1.1.0 single-timing sweep (median 40x, archive at git `bd3443d`) |
| Three-way timing, full fit: median ratios 57.56 (photutils / isoster) and 78.76 (AutoProf / isoster) with isoster's default (cubic) read; 76.82 and 122.18 with its bilinear read. The fixed-ring test (3.66 and 38.69) is in the record but left out of the paper (user decision, 2026-12-09) | record `reference/2026-12-08-three-way-timing-1-7-0.md`; LaTeX `latex/sections/timing-benchmark.tex` | isoster 1.7.0 (`7f72433`), campaign scripts `5484cd5`, 2026-12-08 (plan fingerprint `6147537532ef61fe`) | Re-measured on 1.7.0 (B7, N1b) on a shared machine (1-minute load 3.89-8.31, 5-95 % of the run); quote with the load range. With the default read the medians over conditions agree within 10 % between sessions and load halves (the bilinear photutils ratio varies 77.31-85.94 between sessions); 58 of 220 single-condition ratios do not meet the 10 % agreement rule. The OS changed before the run (macOS 15.7.3 in August and in B1-B3 on 2026-12-05, 27.2.1 in B7), so comparisons with August mix version, OS and load. Supersedes the isoster 1.0.0 campaign of August 2026 (37.3, 63.0, 29.9, 341.2; `three-way-timing-benchmark-reference.md`, now history) |
| Technical-chapter timings: lazy gradient 61 against 423 gradient evaluations, wall-time saving 24 %; eccentric anomaly 1.64 and in-loop ISOFIT 2.10 times the default fit; cubic fit 1.65 times bilinear; NumPy fallback 3.58 times slower | `benchmarks/draft_timings/reference_timings.json` (guarded by `check_draft_numbers.py`); record `reference/2026-12-05-technical-chapter-timings-1-7-0.md` | isoster 1.7.0 (`7f72433`), archived 2026-12-05 | Re-measured on 1.7.0 (B1, N1c, N6). Supersedes the isoster 1.1.0 archive (`a8063d7`; 1.02, 1.31, 1.22 and a 21 % saving there) |
| Round-2 mock accuracy, headline arm `samp_cubic_ea` (`log_on`): truth RMS 0.437 % (S4G disks) and 0.535 % (Huang2013 ellipticals); beats the best AutoProf / photutils model on 96 / 98 % and 75 / 93 % of inputs | `reference/2026-12-05-round2-mock-accuracy-1-7-0.md` | isoster 1.7.0 (`7f72433`) fits from the frozen export `0b0b2e6`, scored as on 2026-11-29 | Re-measured on 1.7.0 (B5, N2). Supersedes the 2026-11-29 rescore of the isoster 1.0.0 fits (0.450 / 0.568 %; 95 / 97 % and 74 / 92 %) |
| Round-2 mock accuracy, default configuration `ref_default` (`log_on`): 0.542 % (disks), 0.565 % (ellipticals); beats the best AutoProf model on 95 / 76 % of inputs | same record | isoster 1.7.0 | Re-measured on 1.7.0 (B5). **Meaning changed:** in the 1.0.0 fits `ref_default` was the bilinear read (1.106 / 1.253 %, wins 72 / 32 %); the default now reads cubically and is nearly as accurate as the headline arm |
| Round-2 combined summary (cubic against bilinear, wins, flux bias, regressions, kernel switch, integrator, outer damping) | same record, "Combined summary"; earlier: `reference/2026-10-11-round2-combined-summary.md` | isoster 1.7.0 fits | Re-measured on 1.7.0 (B5, N3). Changed: outer damping no longer costs accuracy (0.601 against 0.620 %, `log_off`, ellipticals); the eccentric-anomaly tail on the disks stays absent (1 input, not 155). The 2026-10-11 numbers are history (isoster 1.0.0 fits, scored at `971b9ed`) |
| Round-2 speed: isoster 0.065 s per fit; photutils 100 to 137 and AutoProf 116 to 152 times slower | `reference/2026-10-11-round2-combined-summary.md`, "Speed" | isoster 1.0.0, fits at git `da060d8` (Huang2013) and `14dbe76` (S4G), 2026-10-10/11 | History; not re-measured. The 1.7.0 re-fit ran on a shared machine, so its fit times are not speed evidence |
| SGA-2020 round-2 residuals: default arm's inner-zone residual 0.827 against 0.898 (photutils) and 1.491 (AutoProf), 1,962 galaxies; feature win / loss fractions; null thresholds 1.8 / 1.4 / 0.7 % | `reference/2026-12-05-sga2020-round2-1-7-0.md` | isoster 1.7.0 (`7f72433`), 26 arms, 51,974 fits | Re-measured on 1.7.0 (B6, N4). Supersedes the first section of the 2026-10-13 record (isoster 1.2.3). **Meaning changed:** the case for variance weights is thinner (the OLS inner residual is more than 5 sigma above the weighted one on 12 galaxies, against 46 under 1.2.3). The cubic-better count is 1,623 of 1,999, unthresholded (October 1,333; 1.2.3 1,523). The four arms of options removed in 1.3.0 were dropped |
| SGA-2020 round-2 body: geometry, stop codes, depth, published SGA profiles, single-worker timing, grz colours, poster figures | 2026-10-13 record, sections 1-10 | isoster 1.1.1 fits (unchanged by the 1.2.3 refit); `sga_isoster` branch `feature/bm1r2-phase4-analysis`, no commit recorded | History; not rerun on 1.7.0. The 1.7.0 profiles differ from 1.2.3 beyond R_ref (median over galaxies of each galaxy's median ring-centre shift 3.0 px for `ref_default`), so each section needs its own rerun before the paper quotes it |
| SGA cubic spot check: inner residual 0.894 (bilinear) against 0.845 (cubic), cubic better on 11 of 12 galaxies | `reference/2026-12-05-session-b-quick-items-1-7-0.md`, N5 | isoster 1.7.0 | Re-measured on 1.7.0 (B2). Supersedes the 2026-10-12 record (isoster 1.1.0: 1.266 / 1.215). **Meaning changed:** the `cubic_nan_masked` arm now equals plain cubic bit for bit, because since 1.6.0 the fit blanks masked pixels itself |
| Multi-band joint / separate fit time: 0.59 (g + r), 0.45 (g + r + z) | same record, N7 | isoster 1.7.0 | Re-measured on 1.7.0 (B2). Both fits take 1.21 to 1.25 times their 1.5.2 time, timed side by side. 0.78 (released 1.5.1) and 0.59 / 0.49 (1.5.2) in the 2026-12-03 part-2 record are history |
| Harmonic normalization factor `|grad_harmonic| / |grad|`, 200 SGA-2020 galaxies: median 1.031 inside 0.1 R_ref, 1.139 to 1.214 between 0.1 and 2 R_ref | same record, N9 | isoster 1.7.0 | Re-measured on 1.7.0 (B2). The 1.4.0 values (1.031; 1.148 to 1.256) in the 2026-12-02 record are history |
| Multi-band harmonics on two-band mocks: 10 to 47 judged ring-bands per mock stored as zero | same record, N9 | isoster 1.7.0 | Re-measured on 1.7.0 (B2). The `shared` rows with two radii moved through the 1.7.0 noise normalization (18 mocks outside the acceptance, was 16). The 96 SGA-2020 galaxies of the 2026-12-03 record were not re-run (isoster 1.5.0, history) |
| Outer regularization (`docs/08`): HSC median centre drift 17.82 px (free) against 15.55 px (strength 3); Huang2013 faint-zone ε and PA errors 0.64 and 0.56 of the free fit's; SGA-2020 outer centre wander 4.66 against 5.76 px; flux rescaling 5.7e-14 without a variance map (8.5e-14 with one) | `reference/2026-12-05-outer-regularization-1-7-0.md` | isoster 1.7.0 | Re-measured on 1.7.0 (B4, N8). **Meaning changed:** at strength 3 the centre drift is larger than the free fit's on six of the nine HSC galaxies, and the SGA centre wander falls by a fifth, not a third. Rows of the rules removed in 1.3.0 are history, experiment commit `31f5f82`. The Asteris timing ratio 1.04 is a 1.3.0 value, not re-timed |
| LSB lock and options (`docs/07`, section 5.2): rings inside the lock radius identical to the free fit's; run time of the lock 0.89, eccentric anomaly 1.37, in-loop ISOFIT 1.68; ISOFIT drift case 40.55 against 8.82 px | `reference/2026-12-05-session-b-quick-items-1-7-0.md` | isoster 1.7.0 | Re-measured on 1.7.0 (B2). Replaces a table from code before 1.3.0 that had no archived printout |
| Cubic read in multi-band fits (`docs/10`, item 14): prefilter 9.98 / 24.02 ms for 2 / 5 bands of 500 px; cubic adds 17 to 26 % to a fit on the 300 px fixture | same record | isoster 1.7.0 | Re-measured on 1.7.0 (B2). The 1.1.1 figures (commit `d8e5a19`, "5 %") are history |
| Numbers new in 1.6.0 (units U2 to U7) | `reference/2026-12-04-prepaper-fixes-evidence.md` | isoster 1.6.0 | Not re-measured in session B, except the spot check (item 49, above). 1.7.0 changes multi-band fits only (user guide, "What changes in 1.7.0"), so the multi-band numbers there (U2, U2b, the multi-band rows of U5 and U7) describe the 1.6.0 weighting of the bands |
| Compiled ring iteration: 1.4.1 / 1.4.0 time ratio 0.51 | `reference/2026-12-02-speed-review.md` | isoster 1.4.1 | History: a comparison of two versions; absolute times are superseded by the 1.7.0 chapter archive |

## Status of the record (2026-12-06)

The mock images used before 2026-10-10 (round 1) were generated without PSF
convolution, so every accuracy result measured on them is superseded.

**Main record:**
[Round-2 mock accuracy on isoster 1.7.0](reference/2026-12-05-round2-mock-accuracy-1-7-0.md)
(2026-12-05, session B unit B5). Every isoster arm of the two full campaigns (Huang2013,
837 inputs; S4G, 1,800 inputs) re-fitted with isoster 1.7.0 and scored exactly as the
2026-11-29 rescore did; the switch-radius study and the combined summary
(`benchmarks/exhausted/analysis/round2_combined_summary.py`) re-run on the new fits; the
photutils and AutoProf fits reused unchanged. It quotes two isoster arms: the headline arm
`samp_cubic_ea` (cubic read and eccentric anomaly; not the default) and the default
configuration `ref_default`, which reads cubically since 1.1.0. The old bilinear read is
carried as the arm `samp_bilinear`. Its definitions (zones, renderers, the best model of
each tool) follow the
[2026-10-11 combined summary](reference/2026-10-11-round2-combined-summary.md), whose
numbers are those of the isoster 1.0.0 fits, with `ref_default` the bilinear read.

The isoster 1.0.0 fits were scored three times: originally (2026-10-10/11), under isoster
1.2.1 with the log-linear harmonics-on renderer added
([Round-2 rescore](reference/2026-10-22-round2-rescore-log-on.md)), and under isoster
1.2.2 with model pixel radii solved to 1e-4 px instead of 0.1 px
([Round-2 rescore under 1.2.2](reference/2026-11-29-round2-rescore-1-2-2.md)). The 1.7.0
re-fit supersedes all three for the numbers. It is scored with the 1.7.0 renderer, so the
caveat of the 2026-11-29 record (isoster 1.2.3 changed log-linear rendering next to rings
with non-positive intensity) no longer applies.

Supporting documents, in order of events:

- [Isoster vs AutoProf gap review](reference/2026-10-09-isoster-autoprof-gap-review.md):
  the diagnosis (bilinear read bias, missing PSF in the mocks), opt-in cubic sampling
  and the log-linear renderer.
- [Round-2 small-sample campaign](reference/2026-10-10-round2-small-sample-campaign.md):
  20 galaxies, the integrator and outer-zone follow-up, the self-contained sampling switch.
- [Round-2 Huang2013 full campaign](reference/2026-10-10-round2-huang2013-full-campaign.md):
  multi-component Sersic ellipticals (837 inputs, 25 arms, three tools), with the switch-radius
  study.
- [Round-2 S4G full campaign](reference/2026-10-11-round2-s4g-full-campaign.md): the same
  arms on 300 barred disk galaxies (1800 inputs); where the harmonics matter and where the
  kernel switch fires too late.
- [SGA-2020 cubic spot check](reference/2026-10-12-sga2020-cubic-spot-check.md):
  twelve real Legacy Survey cutouts fitted with both ring reads under the campaign
  settings; same rings, no cost, better data residual in the cores, masked-pixel
  filling tested and not adopted. Its tables are superseded by the 1.7.0 re-run (session B
  quick items, below).
- [Renderer fix: odd harmonics follow the unwrapped position angle](reference/2026-10-12-renderer-odd-harmonic-frame.md):
  before 1.1.1 one > π/2 position-angle jump between rings rendered `a3, b3` with the
  wrong sign over the rest of the galaxy; mechanism, evidence, and the exposure of the
  round-2 `native` renderer rows (the `log_off` headline is unaffected).
- [SGA-2020 benchmark, round 2](reference/2026-10-13-sga2020-bm1-round2.md): 1,999 real
  Legacy Survey galaxies, 30 isoster arms against photutils and AutoProf under 1.1.1;
  feature advantages measured per galaxy without truth, poster-child galaxies per
  feature, reproduction of the published SGA profiles, per-fit cost, grz forced vs
  joint colours, and three isoster issues (in-loop ISOFIT failed-ring harmonics, the
  renderer on spiral cores, the first-isophote warning). Isoster arms refitted with 1.2.3 on
  2026-11-30 (first section of the record): the residual comparisons changed, and the
  outer regularization was found to depend on the image's flux units. That first section
  is superseded by the 1.7.0 refit (below); the rest of the record was not rerun.
- [Withholding noise harmonics](reference/2026-10-21-noise-harmonics-withholding.md):
  the 1.2.0 rules, a measured gradient for stored harmonics and an S/N cut in the
  renderer, tested on the mocks and SGA-2020.
- [Renderer radius solve on twisting isophotes](reference/2026-10-21-renderer-radius-solve.md):
  SGA issue 2, the 1.2.1 bisection fix, its effect on SGA spirals and on the mocks.
- [Round-2 rescore](reference/2026-10-22-round2-rescore-log-on.md): both mock campaigns
  under 1.2.1 with the log-linear harmonics-on renderer; the headline numbers, each
  tool's best model, and where the harmonics help.
- [Round-2 rescore under 1.2.2](reference/2026-11-29-round2-rescore-1-2-2.md): the same
  fits scored again with model pixel radii solved to 1e-4 px; the headline numbers of the
  isoster 1.0.0 fits, superseded by the 1.7.0 re-fit (below).
- [Speed review of the single-band fit](reference/2026-12-02-speed-review.md): isoster
  1.4.1. Where the default fit spent its time, the compiled ring iteration that halves it,
  how far results move (rounding, and the fit's own sensitivity on unsettled rings), and
  the study of the all-parameter update on the round-2 mocks (no default change).
- [Tuned compiled routines](reference/2026-12-25-tuned-kernels.md): isoster 1.8.0,
  first part. The default fit takes about half the time of 1.7.0; what a C++ version would
  add; how far results move (within the fit's own sensitivity to rounding). No number quoted
  in the paper has been re-measured with it.
- [Compiled ring loop](reference/2026-12-26-compiled-ring-loop.md): isoster 1.8.0,
  on top of the tuned routines. The default fit takes about a quarter of the time of 1.7.0 (rough
  ratio); `fix_pa` and the central regularization's PA difference corrected; how much too small
  the harmonic errors are.
- [Relative costs of the options](reference/2026-12-27-relative-costs-1-8-0.md): isoster 1.8.0
  against 1.7.0, rough, on a laptop in use.
- [Second review, and the multi-band loop](reference/2026-12-26-multiband-ring-loop.md): isoster
  1.8.0, on top of the compiled ring loop. Six defects at unusual inputs or in source checkouts
  corrected; a default multi-band fit takes about 0.34 to 0.42 of its time before (rough ratio).
- [Multi-band harmonics](reference/2026-12-03-multiband-harmonics.md): isoster 1.5.0.
  The multi-band fitter gets the centred gradient per band, measures harmonics on the
  reported ellipse and stores none where the gradient fails the fit's test (two-band mocks
  with a known answer, 96 SGA-2020 galaxies in g, r, z); run time of a joint fit against
  separate single-band fits. Multi-band harmonic amplitudes in every earlier record were
  measured with the one-sided gradient.
- [Speed of the multi-band fit](reference/2026-12-03-multiband-speed.md): isoster 1.5.1.
  Where a joint fit spent its time, the compiled ring read and compiled iteration that
  make it faster than separate single-band fits (joint / separate 1.89 to 0.76 for g + r,
  timed before 1.5.1's review-fix commits; the released 1.5.1 re-times at 0.78 in part 2),
  and how far results move, measured against a control (1.5.0 on images perturbed by
  1e-13). Supersedes the run-time section of the multi-band harmonics record.
- [Speed of the multi-band fit, part 2](reference/2026-12-03-multiband-speed-part-2.md):
  isoster 1.5.2. Sums taken in NumPy's order make the compiled clipping and gradient rings
  exact; per-band masks use the compiled paths; compiled harmonics (rounding only) and a
  compiled read under loose validity. Joint / separate 0.78 to 0.59 for g + r, 0.64 to 0.49
  for g + r + z. Closes the open items of the first speed record except the loose-validity
  iteration. Its run-time table is superseded by the 1.7.0 re-timing (session B quick
  items, below).
- [Speed of the multi-band fit, part 3](reference/2026-12-03-multiband-speed-part-3.md):
  isoster 1.5.3. The loose-validity iteration (each band keeps its own good samples) in one
  compiled call, with compiled gradient rings and harmonics: the 40 g + r SGA fits from
  4.810 to 1.936 s (default setting 1.630 s). Read and clipping identical to 1.5.2; the
  solve agrees to rounding, judged against four controls on SGA-2020 and on masked
  three-band mocks; default and per-band-mask results unchanged bit for bit.
- [Harmonic normalization by a centred gradient](reference/2026-12-02-harmonic-gradient.md):
  isoster 1.4.0. With the one-sided gradient the stored harmonics of 1.3.0 were larger by
  a median factor of 1.031 below 0.1 R_ref and 1.148 to 1.256 beyond it (200 SGA-2020
  galaxies; photutils on mocks with a known answer stores 1.05 to 1.34 times the truth); the
  centred gradient that replaces it, what it costs, and the bare-fit speed-ups that came
  with it. Harmonic amplitudes in every earlier record were measured with the one-sided
  gradient. The factor was re-measured on 1.7.0 (session B quick items, below).

- [Isophotes of flat (edge-on) galaxies](reference/2026-12-04-edge-on-isophotes.md):
  study on 1.5.3 of why the first ring of a galaxy with ellipticity 0.7 or more fails
  (the gradient-error test measures the trial ring's shape error, not the noise; one-ring
  clipping at 0.9 and above), the options tested on 288 flat and 240 normal synthetic
  galaxies, 8 real edge-on disks and 20 flat SGA-2020 galaxies, and accuracy limits
  (sampling weights, thin rings, PSF, axis cuts). Its first section records what 1.6.0
  adopted (two-ring clipping, the moment rescue, the thin-ring flag; the noise-based
  gradient error declined) and the numbers measured again on 1.6.0.

- [Evidence for the numbers new in 1.6.0](reference/2026-12-04-prepaper-fixes-evidence.md):
  for each number the 1.6.0 work (units U2 to U7 and the intensity-error research note)
  measured and a public document quotes, the script, command, log under `outputs/` and code
  commit that printed it; the scripts are copied to `benchmarks/prepaper_fixes/evidence/`.
  Also lists the few quoted numbers that no archived log prints.

Session B (2026-12-05 to 08): the evidence re-measured on isoster 1.7.0 (package code at git
`7f72433`), one record per unit.

- [Technical-chapter timings on 1.7.0](reference/2026-12-05-technical-chapter-timings-1-7-0.md)
  (B1): the timing archive of the technical chapter re-made with 18 sessions; the sample
  count now includes the compiled reads; the band-scaling table times the whole default
  multi-band fit; statements whose meaning changed (eccentric anomaly and ISOFIT now 1.64
  and 2.10 times the default fit, multi-band cost close to linear in the band count).
- [Session B quick items](reference/2026-12-05-session-b-quick-items-1-7-0.md) (B2):
  multi-band joint against separate fits, the SGA-2020 cubic spot check, the harmonic
  normalization factor, the multi-band harmonics mocks, the cubic read in multi-band fits,
  and the drift and run-time tables of `docs/07-lsb-features.md`.
- [Speed against photutils on 1.7.0](reference/2026-12-05-speed-vs-photutils-1-7-0.md)
  (B3): the controlled protocol (warm-up, five timings per tool, alternating order,
  medians) and the median 58x of the status table.
- [Outer regularization on 1.7.0](reference/2026-12-05-outer-regularization-1-7-0.md)
  (B4): every number of the 1.3.0 rule in `docs/08-outer-regularization.md` re-measured,
  including the nine HSC edge cases with a ported script; rows of the removed rules kept as
  history at `31f5f82`.
- [Round-2 mock accuracy on 1.7.0](reference/2026-12-05-round2-mock-accuracy-1-7-0.md)
  (B5): the main record above.
- [SGA-2020 round 2 on 1.7.0](reference/2026-12-05-sga2020-round2-1-7-0.md) (B6): 26
  isoster arms refitted into new campaign folders, Phase 4 re-run; supersedes the first
  section of the 2026-10-13 record and resolves its 1,333 / 1,523 mix.
- [Three-way timing on 1.7.0](reference/2026-12-08-three-way-timing-1-7-0.md) (B7):
  isoster (cubic default and bilinear read), photutils and AutoProf on the August design,
  run on the shared machine with the load recorded; spreads, per-session and load-half
  values, and the slowdown of the unchanged tools against August.

Round-1 reports are kept in [`reference/round1-no-psf/`](reference/round1-no-psf/README.md)
with a note on what carries over (the timing benchmark, the AutoProf setup corrections,
the evaluation definitions). The round-1 campaign data stay on the external disk; whether
to keep them is a later decision.

## What is here

Source documents for the ISOSTER method paper. **These files are tracked in
git** as of 2026-08-21 — they feed the manuscript and the technical chapter,
and keeping them untracked once cost a fully corrected draft that existed on
one machine only.

| Path | What |
|---|---|
| `reference/2026-*.md` | Dated campaign and analysis reports; the current ones are listed above |
| `reference/round1-no-psf/` | Round-1 reports on PSF-free mocks, superseded for accuracy numbers |
| `reference/README.md` | What reference papers were consulted |
| `method-section-outline.md` | Method-section plan, rewritten from the 1.6.0 code; numbers brought to the session B records (isoster 1.7.0) on 2026-12-06 |
| `outline-technical-section.md` | May 2026 technical-section outline; **superseded** by `method-section-outline.md`, kept for its framing decisions |
| `introduction-outline-discussion.md` | Introduction structure, agreed with the author |
| `method-code-consistency-audit.md` | Audit of the draft against the code |
| `manuscript-only/` | Sections excised from the public docs because the experiments have not been performed (§1.4.4.8, §1.4.5.9); `huang2013-scientific-analysis.md` there is a round-1 draft marked superseded |
| `literature/` | Literature notes for the introduction |
| `latex/` | AASTeX manuscript sources (`.tex`, `.bib`, class/style files) |
| `references.bib` | Bibliography |
| `three-way-timing-benchmark-reference.md` | Detailed Stage 4 process, conditions and caveats behind the paper's benchmark description; its results are isoster 1.0.0 (August 2026), superseded by `reference/2026-12-08-three-way-timing-1-7-0.md` |

Deliberately **not** tracked (see `.gitignore`):

- `reference/*.pdf`, `reference/*.txt` — third-party published papers, ~19 MB,
  not ours to redistribute.
- `html/`, `latex/outputs/`, `latex/manuscript.pdf` — build products.
- `draft-superseded-2026-08-20/` — a dead copy of the technical chapter,
  superseded by `docs/technical/`. See `README-draft-retired.md`.

None of this is published on the documentation site: the Sphinx configuration
(`docs/conf.py`) excludes `publication/` from the build. Tracked and published are
different things.

The chapter itself is **not** here. It lives in `docs/technical/`, tracked and
published by Sphinx, with its numbers checked against
`benchmarks/draft_timings/reference_timings.json` in CI.
