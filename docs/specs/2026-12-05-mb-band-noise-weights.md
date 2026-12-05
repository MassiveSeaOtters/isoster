# Multi-band fits independent of each band's flux units (branch `mb-band-noise-weights`, 1.7.0)

Status: agreed with the user on 2026-12-05; implemented on this branch (1.7.0, not merged):
code and tests `3141084`; the image estimate changed to pixels two apart (spacing 2, user
decision 2026-12-05) in `38a3c4e`; review fixes (blank runs left out of the image estimate,
results saved before 1.7.0 loaded with the switch off, the fallback warning) in `93e3462`. The
implemented design and its evidence are in `docs/10-multiband.md` ("Fits independent of each
band's flux units") and `benchmarks/mb_band_noise/README.md`; this file keeps the design as
agreed. Research on a frozen copy of main
`1ccde25` (1.6.0): scripts, logs and patches in the session scratchpad `res_mb_units/review_scratch/`
(summary below; the numbers are quoted from `rescale_final_summary.txt`, `rescale_prenorm.log`,
`accuracy_summary.txt`, `timing_variants.log`).

## Problem

Multiplying one band's image by a constant k (a change of flux unit) moves the joint geometry.
Worst case over 5 mocks, k = 0.5, 2, 10, nclip 0 and 1: without variance maps 8.0e-02 in eps and
6.9 px in centre; with variance maps (scaled by k^2) 2.8e-02 and 5.5 px. Causes:

- Solve weights: with `geometry_parameterized_solve` each band weighs `w_b grad_b^2 / var_b`,
  which grows as k^2 when `var_b = 1` (no maps).
- The pooled one-sided gradient `G = sum W_b g_b / sum W_b` adds raw gradients of different
  bands, with or without maps. It drives the maxgerr gate and stop code -1, the step damping, the
  second-gradient and runaway tests, the iteration-0 seed (pooled with bare `w_b` even with maps),
  the convergence amplitude, the ranking of a ring's iterations, and the LSB auto-lock trigger.
- The convergence scatter pools raw residuals across bands.
- `sigma_bg` is one raw number for all bands.

Not causes: sigma clipping, the loose-validity drop rule, fflag, `per_band_count`.

## Decisions (user, 2026-12-05)

1. **Normalize every band by its own noise at entry**, run the fitter unchanged, and scale the
   flux-unit output columns back. Applies with and without variance maps.
   - Without maps: a robust estimate from second differences of unmasked pixels
     (1.4826 * MAD / sqrt(6)). Agreed with neighbouring pixels, `I(x-1) - 2I(x) + I(x+1)`
     (prototype: within 0.5 % of the true noise on smooth mocks, 18-24 % high in both bands of
     a crowded field; only the ratio between bands matters). Implemented with pixels two
     apart, `I(x-2) - 2I(x) + I(x+2)` (user decision 2026-12-05): resampled coadds correlate
     the noise of neighbouring pixels, which spacing 1 reads as lower noise; spacing 2 picks
     up four times the curvature of a steep profile. Since the review, stencils whose five
     pixels `x[i-2] .. x[i+2]` are equal (blank runs: an area without data filled with zeros
     or a constant) are left out, with a warning naming the band above 10 %.
   - With maps: sqrt(median variance) over usable pixels; the map is divided by its square.
   - Users may pass each band's noise to skip the estimate.
2. **Switch** `band_noise_normalization` (default True); False reproduces 1.6.0 exactly. To be
   removed after a release or two.
3. **`sigma_bg`** in multi-band: a scalar keeps its 1.6.0 meaning (the same raw value in every
   band); a per-band list or dict (each value in its band's units) is added.
4. **Pooled columns** `grad`, `grad_error`, `rms` stay, documented as dimensionless (in units of
   each band's noise). Per-band columns stay in each band's units.

`band_weights` keep their meaning as a relative preference (effective weight `w_b / s_b^2`); a
user who already set weights to 1/sigma^2 by hand would count the noise twice, which the docs say.

## Evidence from the prototype (entry normalization, `ISOSTER_PRENORM=1`)

- Invariance: geometry unchanged to rounding on all 20 settings (worst 7.4e-8 px); no change in
  iteration counts or stop codes. Same as six in-fitter switches (to 1.4e-8 in eps on 240 fits).
- Accuracy against truth, median over 30 seeds of each fit's median |eps error| (now, no maps ->
  fix, no maps; now, true maps): very different noise 2.01e-3 -> 1.48e-4 (1.46e-4); same in
  1000x units 5.04e-3 -> 1.48e-4; similar bands 1.74e-3 -> 1.76e-3 (1.72e-3); crowded field
  3.11e-2 -> 3.88e-2 (3.24e-2), no variant better beyond the scatter there.
- Per-ring residual scatter as the noise (rejected): weights by model misfit, not noise (n=4
  cusp: ring scatter 19.9 against a true noise of 1 at sma 3).
- Cost in the prototype: the estimate takes 26 ms per 801^2 band, 225 ms per 2000^2, 858 ms per
  4000^2; an 801 px two-band fit went 62.2 -> 126.8 ms. Must be cut (subsampled estimate).

## Acceptance

1. Rescaling any band by k in {0.5, 2, 10}, with and without maps, clipping on and off, shared
   and loose validity, joint and `ref` harmonic combination, `simultaneous_*` harmonics, LSB lock,
   regularizations: geometry equal to rounding, same iteration counts and stop codes; that band's
   flux columns scale by k, every other column unchanged. A test does this.
2. `band_noise_normalization=False` is bit-identical to 1.6.0 (`1ccde25`) on every multi-band
   harness set.
3. Every column is in the documented units; FITS/ASDF round trips keep the noise scales used
   (recorded in the result) and the new settings; a result saved before 1.7.0 loads with
   `band_noise_normalization=False`, the fit that ran (review fix).
4. Harness 1-D and 2-D comparison against main, with a verdict per set.
5. Cost of the estimate small against a default two-band fit; measured with alternating
   frozen copies, the target and the result stated.
6. Full tests with and without numba; Sphinx -E -W; draft-number and speed-claim checks;
   break_tests on a clean tree.
7. Docs: `10-multiband.md`, `02-configuration-reference.md`, `01-user-guide.md` ("What changes
   in 1.7.0"), `04-architecture.md`, technical 1.4.5; CLAUDE.md wording proposed if the
   harmonic-normalization rule needs it (shared harmonics are stored raw per band).
