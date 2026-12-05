# Pre-paper fixes (branch `prepaper-fixes`, version 1.6.0)

Status: agreed with the user on 2026-12-04; work in progress. Source: the pre-drafting review of
1.5.3, `docs/archive/review-pre-drafting-2026-12-03.md` (item IDs C*, D*, N* below refer to it;
evidence scripts in `outputs/review_pre_drafting_2026_12_03/`).

Session A (this branch) closes the code, test and document gaps. Session B (after the user approves
merging A) re-measures the evidence (N1-N9) on the final code. No merge or push without the user's
approval; nothing deleted without the user's go.

## Decisions (user, 2026-12-04)

1. **Partial rings (C6).** Single-band reports the average of the samples that survive clipping
   (inverse-variance weighted with a variance map), as photutils does, not the constant term of the
   harmonic fit; the constant term stays available in the debug output. A new column gives the
   fraction of the ring that was usable, in single- and multi-band. No new stop code. Multi-band
   keeps its joint intercept as the default (documented choice; the decoupled ring mean exists).
2. **Single-band intensity error (C19).** `intens_err` keeps its current meaning (rms/sqrt(N), the
   photutils convention). Explore, design, implement and test an additional column with a more
   correct, data-based error (one that accounts for neighbouring samples sharing pixels, and for
   masks); document both.
3. **Edge-on / very flat galaxies (C9).** Investigate why isophote fitting fails for very flat
   systems (pixel reuse along the ring? the linearised geometry update? sampling? PSF? something
   else?), from the mathematical and technical side, and explore options to make it more stable
   (including major/minor-axis cuts as done in AstroPhot). Changes that would alter fits that work
   today come back to the user as proposals; additive retries may go in.
4. **Fixed-shape multi-band (C4).** A bug: with centre, ellipticity and PA all fixed, each band's
   intensity must equal a single-band fit on the same ellipse. Warn when the opt-in raw-units mode
   (`geometry_parameterized_solve=False`) meets bands of very different flux.
5. **Centre (C10).** The sma = 0 row is read at the innermost fitted ring's centre; the default
   centre is ((w-1)/2, (h-1)/2), single- and multi-band.

For every fix that changes results: compare the 1-D profiles with 1.5.3, and also the rendered
2-D model (better or worse, against the truth on mocks and the image on real galaxies).

## Work units (in order; one code-writing agent in the live folder at a time)

| Unit | Content | Acceptance |
|---|---|---|
| U1 | Input and config hygiene: inf -> NaN at entry (C5, `tflux_e`); float64 conversion (C8); mask shape check and masked arrays (C13); unknown config fields rejected, checks on assignment, unique harmonic orders, failed harmonic solve not "converged" (C14); forced photometry: at least 6 samples, warn on `adaptive` (C15); finite `maxsma` (C16); curve of growth with an empty ring (C17); `harmonics_shared` saved and forced = False (C11); zero-gradient test not a fixed 1e-10 (C7); clear errors for list/3-D images and NaN centre or PA; non-zero float mask = bad; "All-NaN slice" warnings; forced multi-band rows carry ndata/nflag; early return stamps `n_valid_<b>`; `config_mb` docstring; zp/pixel-scale pair enforced in `plot_qa_summary_mb` (D13) | Each fix has a test that fails without it. Normal fits identical to 1.5.3 in every column (single-band SGA set and mocks; multi-band 96 SGA galaxies in default, loose and per-band-mask settings; multi-band mocks). Any change is listed and explained |
| H | Comparison harness (benchmarks/prepaper_fixes/): fit sets with truth and real data; 1-D ring comparison and 2-D model residuals (zones; near masks and edges) between two checkouts | Runs in minutes; baseline archived for 1.5.3 |
| U2 | Multi-band error bars: per-band residual variance (C1), loose validity without variance maps (C2), errors independent of the overall weight scale and of `per_band_count` (C3), dropped bands out of the pooled gradient (C12) | Geometry and intensities unchanged unless an error feeds back into the fit (then explained); new noise-draw tests: a joint fit's error for a band matches a single-band fit of that band, and errors do not change when all weights are scaled |
| U3 | Result-changing decisions 1, 4, 5; stop-code labelling (C18); `sigma_bg` floor (C20) | 1-D and 2-D comparison with 1.5.3 through H; fixed-shape joint = single-band per band (test) |
| U4 | Corrected intensity error column (decision 2): design from the research note, implementation, noise-draw calibration tests (complete, masked, edge rings; bilinear and cubic; with and without variance map) | Reported/actual close to 1 where the design claims it; limits stated |
| U5 | Edge-on investigation (decision 3): report with mechanism, mathematics and tested options; additive retries if supported | Report in `docs/publication/reference/`; user decides on non-additive options |
| U6 | Documents: D1-D14, the paper planning notes rewritten from the current code, version labels on headline numbers (numbers themselves re-measured in session B) | Sphinx -E -W, `check_draft_numbers.py` |
| U7 | Independent review on a frozen export; fixes; full tests with and without numba; final report | No merge or push |

## Decisions, round 2 (user, 2026-12-04)

- The corrected intensity-error column (U4) is on by default if, after compiling, it costs at
  most 15 % of the fit time; above that it is a switch, off by default.
- The gradient compares two rings; both are sigma-clipped the same way (U3, result-changing,
  with the 1-D and 2-D comparison).
- No noise-based replacement of the gradient-error test (option B9 of the edge-on study).
- Additive edge-on items (U5): a moment-based rescue that runs only after today's first-isophote
  retries fail; a flag for rings whose minor axis is below 1 px; documents recommend
  eccentric-anomaly sampling for edge-on systems.
- U2 follow-up (U2b): compile the new per-ring multi-band error step; U2 cost +16 % on the
  default g + r path (33.5 -> 38.8 ms per 57-ring fit).
