# Publication workspace

## Which code produced the headline numbers (2026-12-04)

The package is at 1.6.0. No headline number below was measured on it. Session B (after
the 1.6.0 branch is merged) re-measures them on the final code; its records will
supersede the ones named here. Until then, quote each number with its version. Items
N1-N5 refer to the pre-drafting review (`docs/archive/review-pre-drafting-2026-12-03.md`).

| Number | Where it is recorded | Code that produced it | Status |
|---|---|---|---|
| Median 58x over `photutils.isophote` (237 of 243 configurations) | `benchmarks/performance/reference_speedup.json` | measured with isoster 1.7.0 on 2026-12-05 (package code at git `7f72433`) | Current: controlled protocol, 5 timings per tool and configuration, record `reference/2026-12-05-speed-vs-photutils-1-7-0.md` (session B, B3). Supersedes the isoster 1.1.0 single-timing sweep (median 40x, archive at git `bd3443d`) |
| Three-way timing (37.3, 29.9, 63.0, 341.2) | `three-way-timing-benchmark-reference.md`, LaTeX `timing-benchmark.tex` | isoster 1.0.0, 2026-08-26/27 | Session B (N1) |
| Technical-chapter timings | `benchmarks/draft_timings/reference_timings.json` | isoster 1.1.0 (a8063d7), 2026-10-11 | Eccentric anomaly re-times at 1.60x (chapter 1.02x), in-loop ISOFIT 2.06x (1.31x) on 1.5.3. Session B (N1, N6) |
| Round-2 mock accuracy (0.450 % / 0.568 %, win fractions 95/74 %, 97/92 %) | 2026-11-29 rescore under 1.2.2 | fits made with isoster 1.0.0, scored with the 1.2.2 renderer | 1.4.0 changed the stored harmonics, so the drawn models move. Session B (N2) |
| Round-2 combined summary ("main record" below) | 2026-10-11 record | fits made with isoster 1.0.0 (the same fits as the row above) | Its own script on the 1.2.2 metrics gives S4G cubic 1.55 -> 1.38 and an eccentric-anomaly tail of 2 inputs, not 155; its eccentric-anomaly conclusion no longer holds. Session B (N3) |
| SGA-2020 round-2 residuals | 2026-10-13 record, first section | isoster 1.2.3 | 1.4.0 moved 10.0 % / 3.5 % of 200 galaxies. Session B (N4) |
| SGA cubic spot check | 2026-10-12 record | isoster 1.1.0 | Re-run gives residuals 0.894 / 0.844 (record: 1.266 / 1.215). Session B (N5) |
| Multi-band joint / separate (0.78, 0.59, 0.49) | 2026-12-03 multi-band speed records | isoster 1.5.1 / 1.5.2 | 0.78 is the released 1.5.1, timed next to 1.5.2 (part 2); the first record's 0.76 was timed before 1.5.1's review-fix commits (review N7). Not re-timed on 1.6.0. Session B |

## Status of the record (2026-11-29)

The mock images used before 2026-10-10 (round 1) were generated without PSF
convolution, so every accuracy result measured on them is superseded.

**Main record:**
[Round-2 benchmark summary: Huang2013 and S4G](reference/2026-10-11-round2-combined-summary.md).
Both full campaigns side by side, every metric (fit outcomes, fit time, truth RMS and
flux bias per zone, data residual in noise units, centre and convergence, win fractions,
regression ratios, depth and redshift dependence, renderer dependence, kernel switch,
integrator) and the conclusions for the paper. Numbers come from
`benchmarks/exhausted/analysis/round2_combined_summary.py`. Its "Decision taken" section
records that cubic sampling became the Isoster default in 1.1.0, so the `ref_default` arm
of every campaign reported there is the old bilinear read.

The numbers of the round-2 mock records are rescored under isoster 1.2.1, with the
log-linear harmonics-on renderer added, in
[Round-2 rescore](reference/2026-10-22-round2-rescore-log-on.md); where they differ, that
record holds.
Those were rescored again under isoster 1.2.2 (model pixel radii solved to 1e-4 px instead
of 0.1 px) in [Round-2 rescore under 1.2.2](reference/2026-11-29-round2-rescore-1-2-2.md),
which holds the current headline numbers. That record notes one caveat: isoster 1.2.3
changed log-linear rendering next to rings with non-positive intensity, and the records
are not rescored for it.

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
  filling tested and not adopted.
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
  outer regularization was found to depend on the image's flux units.
- [Withholding noise harmonics](reference/2026-10-21-noise-harmonics-withholding.md):
  the 1.2.0 rules, a measured gradient for stored harmonics and an S/N cut in the
  renderer, tested on the mocks and SGA-2020.
- [Renderer radius solve on twisting isophotes](reference/2026-10-21-renderer-radius-solve.md):
  SGA issue 2, the 1.2.1 bisection fix, its effect on SGA spirals and on the mocks.
- [Round-2 rescore](reference/2026-10-22-round2-rescore-log-on.md): both mock campaigns
  under 1.2.1 with the log-linear harmonics-on renderer; the headline numbers, each
  tool's best model, and where the harmonics help.
- [Round-2 rescore under 1.2.2](reference/2026-11-29-round2-rescore-1-2-2.md): the same
  fits scored again with model pixel radii solved to 1e-4 px; the current headline numbers.
- [Speed review of the single-band fit](reference/2026-12-02-speed-review.md): isoster
  1.4.1. Where the default fit spent its time, the compiled ring iteration that halves it,
  how far results move (rounding, and the fit's own sensitivity on unsettled rings), and
  the study of the all-parameter update on the round-2 mocks (no default change).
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
  iteration.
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
  gradient.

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
| `method-section-outline.md` | Method-section plan, rewritten from the 1.6.0 code (current) |
| `outline-technical-section.md` | May 2026 technical-section outline; **superseded** by `method-section-outline.md`, kept for its framing decisions |
| `introduction-outline-discussion.md` | Introduction structure, agreed with the author |
| `method-code-consistency-audit.md` | Audit of the draft against the code |
| `manuscript-only/` | Sections excised from the public docs because the experiments have not been performed (§1.4.4.8, §1.4.5.9); `huang2013-scientific-analysis.md` there is a round-1 draft marked superseded |
| `literature/` | Literature notes for the introduction |
| `latex/` | AASTeX manuscript sources (`.tex`, `.bib`, class/style files) |
| `references.bib` | Bibliography |
| `three-way-timing-benchmark-reference.md` | Detailed Stage 4 process, conditions, results, and caveats supporting the paper's short benchmark description |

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
