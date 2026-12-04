# Pre-drafting review of isoster 1.5.3 (2026-12-03)

Five independent reviewers, each on its own frozen `git archive` export of main at `8d56ff3`
(relabelled 1.5.3.dev21-25), none touching the live folder:
1. multi-band code; 2. single-band and shared code; 3. adversarial runtime tester (about 230
attack cases, numba on and off); 4. documents against code; 5. key numbers and reproducibility.

Their scripts and outputs: `outputs/review_pre_drafting_2026_12_03/{mb_code,sb_code,robustness,docs,numbers}/`.
The scripts import helpers from their own folder and expect to run from the root of a 1.5.3 export
(`git archive 8d56ff3`), with `uv run --extra dev python <folder>/<script>.py`.

"Re-ran" = the lead agent re-ran the reviewer's script and got the same printed output.
Severity: A = wrong numbers or a crash in plausible use / false statement that could reach the
paper; B = weakness, loophole, stale or misleading; C = minor.

## Code

| ID | Sev | What | Evidence (printed) | Checked |
|---|---|---|---|---|
| C1 | A | Multi-band intensity errors without variance maps (the default) use one residual variance pooled over all bands (`fitting_mb.py` ~1772-1793, 1907-1909) | g noise 0.05, r noise 2.0, 40 realisations, geometry fixed: reported 1.0846e-01 for both bands; actual scatter 4.5046e-03 (g), 1.6735e-01 (r). Tester: reported/actual 2.52, 0.806, 0.273 for flux 1/3/10 | re-ran `mb_code/t04b_ols_pooled_intens_err_fixed.py` |
| C2 | A | `loose_validity=True` without variance maps: every `intens_err_<b>` is exactly 0 (falls back to `var_res_b = 0.0`) | min = median = max = 0.000e+00 on 34 rings, numba on and off | re-ran `mb_code/t03_loose_ols_intens_err.py` |
| C3 | A | Multi-band error bars depend on the overall scale of the weights (covariance (AᵀWA)⁻¹ is a covariance only when W = 1/variance) | with variance maps, `band_weights=[10,10]` vs `[1,1]`: eps_err 6.235e-06 vs 1.972e-05; `per_band_count`: 1.912e-04 | re-ran `mb_code/t02_weight_scale_errors.py` |
| C4 | A | Multi-band with centre, eps and PA all fixed: after clipping, the bright band's harmonics leak into a faint band's intensity (first iteration kept as best, solved without per-band scaling; `fitting_mb.py` ~3021) | flux 1e-3/1/1e3, sma 45.95: band g 1671.3395 joint vs 3.7129 single-band; tester: +8.6 % at flux 0.1/1/10; +233 % in a free fit with `geometry_parameterized_solve=False` | re-ran `robustness/probe_mb_fixall.py` |
| C5 | A | ±inf pixels: multi-band reads test only `isnan` (`sampling_mb.py` 494, 525; `numba_kernels_mb.py` 342-347, 474-478, 588-592); compiled and NumPy paths then disagree | cubic, sma 19.97: ndata 123 / intens_g 145.07996 (compiled) vs 122 (single-band); tester: numba on gives codes 2 with g intensity 65.4x truth, numba off gives code 3 | re-ran `mb_code/t01_inf_pixels.py` |
| C6 | A | Single-band partial rings: the reported intensity is the constant term of the harmonic fit (an extrapolation on a short arc) with the error of a plain mean | 17 % of the ring usable, stop code 2: 3.970 ± 0.043; sample mean 50.628; truth 50.676; the constant term's own error 40.983 | re-ran `sb_code/arc_intercept_err.py` |
| C7 | A | Single-band geometry errors exactly 0 in small flux units (`fitting.py:507`, `abs(gradient) < 1e-10`) | scale 1e-12: 29 of 53 rings zero; 1e-20: 53 of 53 (geometry itself unchanged to 1e-14) | re-ran `sb_code/flux_scale.py` |
| C8 | A | Integer images are never converted to float: off-image samples count as 0 under bilinear reads | sma 97.7: 35.87 (int32) vs 302.42 (same values as float64) | re-ran `sb_code/int_image.py` |
| C9 | B | Thin galaxies fail the first isophote with the default start (retries only eps 0.05 or the original) | single-band fails for true eps 0.7-0.9; multi-band from 0.8; starting at the true eps gives 50-53 rings | re-ran `robustness/probe_thin_start.py` |
| C10 | B | Central pixel read at the starting centre, not the fitted one; default centre is w/2, not (w-1)/2; with `fix_center=True` and the default centre inner rings come out eps 0.93 instead of 0.07 | `sb_code/central_pixel.py`, `default_centre.py` | reviewer only |
| C11 | B | Forced photometry: `harmonics_shared` not saved to FITS/ASDF; reload rebuilds it from the config, so a forced run reloads as True and the QA plot normalizes a second time | in memory False; after FITS and ASDF round trips True | re-ran `mb_code/t10_forced_roundtrip_harmonics_flag.py` |
| C12 | B | Loose validity: a band dropped from the solve still enters the pooled gradient (`fitting_mb.py` ~1344-1370) | sma 32.15: grad -7160.51 vs -5373.27 with the band absent; grad_error 3.841 vs 1.069 | re-ran `mb_code/t07_dropped_band_in_gradient.py` |
| C13 | B | Single-band mask shape not checked (a transposed mask is accepted; a smaller one crashes with IndexError); the mask of a NumPy masked array is ignored (single- and multi-band) | `sb_code/mask_shape.py`, `input_types.py`; `robustness/probe_mask_shape.py` | reviewers |
| C14 | B | Config: unknown (misspelt) fields accepted silently; assignment after construction not validated; outer regularization switched on by assignment leaves `geometry_convergence` off; duplicate harmonic orders give intens 0.0, stop 0 everywhere | `sb_code/config_checks.py`, `config_assignment.py`, `dup_orders.py` | reviewer |
| C15 | B | Forced photometry: a ring with one usable sample gets stop 0 and `intens_err` 0.0; `integrator='adaptive'` silently becomes the mean (free and forced differ by up to 21 %) | `sb_code/forced_few_samples.py`, `forced_integrator.py` | reviewer |
| C16 | B | `maxsma=inf` accepted; the fit never ends (sma 9e7 after 59 s) | `robustness/probe_maxsma_inf.py` | reviewer |
| C17 | B | One empty inner ring makes the curve of growth NaN on 53 of 54 rows | `sb_code/cog_masked_core.py` | reviewer |
| C18 | B | Stop code 3 ("fewer than 6 points") on rings whose reported iteration has 30 samples (a later iteration drifted into the mask) | 3 quadrants masked, sma 20: stop 3, ndata 30 | re-ran `robustness/probe_quarter_ring.py` |
| C19 | B | Single-band `intens_err` smaller than the actual scatter of repeated noise draws, worse on masked rings | reported/actual 0.414 (no mask), 0.176 (quadrant masked), 0.0596 (half masked) | reviewer (`robustness/probe_err_montecarlo.py`) |
| C20 | C | `sigma_bg` floor engages on 0 of 55 rings at its natural value; +inf pixel makes `tflux_e` inf; inward rings on pure noise never fail; unhelpful errors (list image, 3-D image, x0=NaN; pa=NaN accepted); float mask 0.3 counts as good; flat image: numba on/off differ; "All-NaN slice" warnings; forced multi-band rows lack ndata/nflag without debug; one early return skips the `n_valid_<b>` stamp; `config_mb.py:222-237` docstring contradicts code; extreme flux spreads (1e-8/1/1e8) lose precision in the direct normal-equation solve | various | reviewers |

Sound (reviewers): compiled vs NumPy agreement in 12 single-band and 13 multi-band settings (largest
5.8e-10 of an error multi-band; ≤ 3e-13 relative single-band); gating of compiled paths; harmonics
normalized once (planted b4 = 0.030 recovered as 0.0300 on every single-band path); geometry
independent of flux units (≤ 3e-14); no input modified in place; bad variance pixels handled;
float32 / big-endian / Fortran-order / strided images identical to about 1e-11; config defaults
match the reference; stop-code table matches the code; output columns match; tests pass.

## Documents

| ID | Sev | What | Where |
|---|---|---|---|
| D1 | A | Headline numbers presented as current were measured on older code (see N1-N5) | publication/README.md:18-26; README.md, CLAUDE.md, index.md (40x); technical chapter timings |
| D2 | A | Cross-tool harmonic comparability: says isoster shares photutils' normalization (since 1.4.0 smaller by grad/grad_harmonic, median 1.15-1.26); says AutoProf "never checked", contradicting 09 ("Settled: the AutoProf harmonic scale differs") | 06-qa-functions.md:196-199; technical/1.5-comparison.md:371-375; 1.4.6:185 |
| D3 | A | Multi-band harmonics described as pre-1.5.0: "Multi-band fits still use the one-sided gradient" (checked: line 485); "no equivalent" of the zeroing rule | 01-user-guide.md:485; technical/1.4.5:530-533; 1.6:167-175 |
| D4 | A | "A uniform variance map gives the same fit as none, at any signal level" is false: sma 74 eps differs by 0.0543 (control 1.637e-11); the gradient error differs and drives step damping and the maxgerr test | technical/1.4.2:474-489, 593, 627 (re-ran `docs/tech_a_uniform_variance.py`) |
| D5 | A | Paper LaTeX says "Apple M2 Ultra"; record and this machine: M1 Ultra (checked with sysctl) | publication/latex/sections/timing-benchmark.tex:7 |
| D6 | B | `shared` vs `simultaneous_*` confused; "every band normalizes back to one value" holds only with debug=True (planted 0.02 plots 0.0172 / 0.0162) | technical/1.4.6:230-234; 1.4.5:446-451, 639-645 |
| D7 | B | Method text predates the compiled code: "sampling via scipy map_coordinates", numba "optional", SVD solve, 1.5-comparison describes pre-1.4.1 | README.md:18; CLAUDE.md:7; 1.0, 1.2, 1.3:429-441; 1.5:81-131; 04-architecture.md:93 |
| D8 | B | Paper planning documents stale throughout (bilinear as default, files that no longer exist, multi-band 1.30-1.52x, inner reference geometry, "smaller anchor radii", 62 config fields; README says mkdocs) | publication/method-code-consistency-audit.md; method-section-outline.md; publication/README.md:135-140 |
| D9 | B | Lazy-gradient caveat outlived its fix (free and forced harmonics agree since 1.4.0) | 01-user-guide.md:116-119; 1.6:184-187 |
| D10 | B | 10-multiband.md contradictions: "loose validity" in the exact list (line 419; means the loose read); "independent reproduces Stage-1 bit-for-bit" (941); "No other stored column changes" (828); 473 tests (1568; there are 643) | docs/10-multiband.md |
| D11 | B | Asteris data both rerun under 1.3.0 (08) and "not on the machine" (10) | 08:456-477; 10:35-40, 1133-1138 |
| D12 | B | Technical chapter behaviour: noise floor "always on" (`sigma_bg` default None); gradient failure "terminates growth" (loop runs to maxsma); locked rings "typically" code 0 (all -1 in a test); multi-band flux-unit invariance overstated | 1.1:87-100; 1.4.3:13-16, 226-231; 1.4.6:102-106; 1.4.5:66-68 |
| D13 | B | Surface-brightness rule (zp and pixel scale both or neither) not enforced in `plot_qa_summary_mb` | `docs/check_sb_pair.py` |
| D14 | C | Counts (07: 1326 tests; 1.2: 67 parameters, there are 65); stale line numbers (04:587-588); `pytest reference/tests/` on a gitignored folder; public pages and an error message point to unpublished `docs/agent/`; `reference_band` "diagnostics only" (drives geometry under `ref`); missing warning claimed in 1.4.6:410-414; six debug fields not five; missing §1.4.5.9; "The The" | various |

Aligned: config tables (65 single-band, 72 multi-band fields), stop codes, output columns,
signatures, CLI, FITS layout, harmonic storage rules in CLAUDE.md / 10 / 04, algorithm details,
test counts in 05. Gates pass: sphinx -E -W, check_draft_numbers 47/47, check_speedup_claims 11/11.
The gates compare prose with archives, not archives with today's code.

## Numbers

| ID | What | Status |
|---|---|---|
| N1 | Speed: 40x over photutils archived at git db0b379 (1.1.0, 2026-10-11); three-way ratios 37.3/29.9/63.0/341.2 from isoster 1.0.0 (already in the LaTeX); technical-chapter timings from `reference_timings.json`, no version, byte-identical to a 2026-10-10 output. 1.4.1 roughly halved the fit time (printed ratio 0.51). Eccentric anomaly now 1.60x (chapter 1.02x), in-loop ISOFIT 2.06x (1.31x), no numba 2.5x in one noisy measurement (1.22x) | printed but stale |
| N2 | Round-2 mock headline accuracy (0.450 % / 0.568 %, win fractions 95/74 %, 97/92 %): fits made with isoster 1.0.0 (checked: environment.json); 1.4.0 changed the stored harmonics, so the drawn models move | printed but stale |
| N3 | "Main record" 2026-10-11 round-2 combined summary: its own script on the current 1.2.2 metrics gives S4G cubic 1.55 -> 1.38, bilinear 2.08 -> 1.86, cubic beats AutoProf 80 % -> 68 %, eccentric-anomaly tail 155 -> 2 inputs (checked: regenerated table shows 2, worst 1.2506); its conclusion on eccentric anomaly no longer holds | re-run disagrees |
| N4 | SGA-2020 round-2 residual numbers are 1.2.3 values; 1.4.0 moved 10.0/3.5 % of 200 galaxies; record body mixes October and later numbers (1,333 vs 1,523) | printed but stale |
| N5 | SGA cubic spot check: ring values identical, residuals now 0.894/0.844 (quoted 1.266/1.215), 9 of 12 (10 of 12), near masks 1 of 9 (5 of 9) | re-run disagrees |
| N6 | Technical chapter: "414 against 414" no source, re-run 424/423; `run_draft_timings.py` undercounts samples since 1.4.1 (169 vs 467); band-scaling table times a function the default fit no longer calls; 1.4.5:877 "grows linearly" vs 1.6:339; timings outside the checker (0.11 ms/ring, 110 ms, 1.25/1.32, 1-3 %); docs CI does not run on `isoster/` changes | mixed |
| N7 | Multi-band joint/separate 0.76, 0.59, 0.49 timed before the review-fix commits (fitted values identical, so only timing); released 1.5.1 re-timed 0.78; part-2 record "2.03 s" should be 2.05; "46.0 and 56.1 ms" no source | printed, slightly stale |
| N8 | docs/08: HSC nine-galaxy table and 0.203 have no printed source and `hsc9.py` uses removed switches; mock tables ran on experiment commit 31f5f82; SGA fractions measured with 1.3.0 harmonics | no source / stale |
| N9 | "10 to 25 % too large" paraphrases printed 1.031 and 1.148-1.256; zeroed ring-bands "8-47" now 9-47; 4.2e-14 re-runs as 5.0e-14; 40x in index.md not covered by `check_speedup_claims.py` | minor |

Verified: 40x statistics recompute exactly from the raw run and the accuracy half reproduces on 1.5.3
(237/237); lazy-gradient counts; round-2 1.2.2 tables (530 cells); 0 isoster failures in 44,829 fits;
harmonic-gradient mock errors identical on 1.5.3; multi-band records (bit for bit); 1,562 tests.
