# Regularization that does not depend on the image's flux units (2026-12-01)

> **Superseded numbers (2026-12-05).** The values of the 1.3.0 rule ("noise" rows, free fit,
> null, automatic LSB lock) in the evidence tables below were re-measured on isoster 1.7.0;
> see `docs/publication/reference/2026-12-05-outer-regularization-1-7-0.md` and
> `docs/08-outer-regularization.md`, section 6. The legacy, radius, pull, selector-penalty and
> anchor rows remain the record of experiment commit `31f5f82`.

Branch `feature/scale-free-regularization`. Direction approved by the user 2026-11-30.
Target version 1.3.0 (behaviour change for users of the feature; fits with the feature
off are unchanged).

## Problem

Up to 1.2.4 the outer regularization shrinks each geometry step by

    alpha = lambda * w * c^2 / (1 + lambda * w * c^2)

where `c` is the factor that turns a harmonic amplitude into a geometry step, and `c` is
proportional to 1 / gradient in image flux units. `lambda * w * c^2` therefore carries
units of 1 / flux^2: the same `outer_reg_strength` damps harder on an image stored in
small units. Measured (`benchmarks/outer_regularization/flux_scale_dependence.py`):
multiplying the image by 1000 moves the centre by 0.20 px with the feature on, 4e-14
with it off. On SGA-2020 (nanomaggies) the default froze the geometry far inside the
onset radius and lost the inner-zone residual on 98 % of galaxies.

Two more places mix the same units: the best-iteration selector adds
`lambda * w * (p - p_ref)^2` (px^2, rad^2) to `|amplitude|` (flux), and the central
regularization does the same against the previous ring (measured: image x 0.001 changes
the ellipticity by 0.17).

## Design (final)

### 1. Outer regularization: step damping measured against the ring's own noise

On every iteration of an outward ring:

    sigma_amp = 1-sigma error of a geometry harmonic amplitude on this ring (flux units)
              = sqrt(mean of the four geometry-harmonic variances)
                (WLS: diagonal of the exact covariance; OLS: diagonal of (A^T A)^-1
                 times the scatter of the ring about the harmonic model)
    sigma_p   = |c_p| * sigma_amp          1-sigma uncertainty of parameter p
                                           (px for the centre, 1 for eps, rad for PA)
    tau_p     = tolerance of parameter p   (centre: fraction of sma, times sma;
                                            eps: dimensionless; PA: radians)
    alpha_p   = lambda * (sigma_p / tau_p)^2 / (1 + lambda * (sigma_p / tau_p)^2)
    step_p    = (1 - alpha_p) * free step

`lambda = outer_reg_strength`, optionally multiplied by the logistic ramp in sma when
`outer_reg_sma_onset` is set. Every quantity in `alpha_p` is a ratio of two numbers in
the same units, so the fit does not change when the image is multiplied by a constant.
Where the data fix a parameter much better than its tolerance the ring moves freely;
where they do not, it stays near the previous ring. An infinite tolerance gives
`sigma_p / tau_p = 0` and leaves that parameter undamped.

Defaults: `outer_reg_strength = 3.0`, `outer_reg_tolerance = {"center": 0.05, "eps": 0.05,
"pa": 0.1}`, `outer_reg_sma_onset = None` (no ramp; the
noise scaling replaces it). `geometry_convergence` stays auto-enabled: shrunk steps end a
ring through geometry stability.

### 2. Removed

- **The pull toward an inner reference geometry** (`outer_reg_mode="solver"`), the
  reference itself (`_build_outer_reference`, `outer_reg_ref_sma_factor`, the result keys
  `outer_reg_x0_ref`, `outer_reg_y0_ref`, `outer_reg_eps_ref`, `outer_reg_pa_ref`) and
  the `outer_reg_mode` field. On mocks with a known answer the pull makes ellipticity
  errors 1.4 to 3.6 times those of the free fit in every zone and every variant tried
  (table below): real galaxies change ellipticity and position angle with radius, and one
  fixed reference contradicts that.
- **The selector penalty of the outer regularization.** It is a pull toward the same
  fixed reference by another route (the fit records whichever iteration is closest to
  the reference). At strength 1, with it the ellipticity errors in the faint zone were
  1.21 times the free fit's; without it, 0.80.
- **The per-parameter weights** (`outer_reg_weights`). 2026-12-01, by the user's
  decision: dropped because they duplicate the tolerances. Only
  strength x weight / tolerance^2 entered the rule, so a weight `w` with tolerance `tau`
  is the same as a tolerance `tau / sqrt(w)`, and a weight of 0 is an infinite tolerance.
  Passing `outer_reg_weights` raises the same "removed in 1.3.0" error as the other
  removed options. (The tables below were measured with all weights equal to 1, which is
  the rule as it now stands.)

### 3. Central regularization

Kept as a selector penalty against the previous ring, with the penalty multiplied by
`sigma_amp` so that it is in flux units for any calibration:

    effective_amp = |max_amp| + sigma_amp * lambda_c(sma) * sum_p w_p * dp^2

with `dp` in px (centre), dimensionless (eps) and radians (PA). `central_reg_strength`
now counts "amplitude-noise units per unit squared change"; the default 1.0 was not
re-tuned (the feature is off by default and showed no residual advantage on SGA-2020).

### 4. Multi-band

`isoster/multiband/fitting_mb.py` uses the same step damping and central penalty. It
gets the same rule with `sigma_amp` taken from the joint harmonic fit's covariance, and
the same new fields in `IsosterConfigMB`.

## Options compared

"noise" is the rule above. "radius" normalizes the amplitude by sma x gradient and the
centre offset by sma (the alternative the user asked to compare): flux-independent but
blind to the noise level. "legacy" is the 1.2.4 rule.

### Flux-scale invariance (exponential mock, image x 0.001 and x 1000)

| rule | largest geometry change |
|---|---|
| legacy | 0.203 |
| noise | 4.2e-14 (8.5e-14 with a variance map) |
| radius | 4.2e-14 (5.9e-14 with a variance map) |

### Mocks with a known answer (`benchmarks/outer_regularization/mock_truth.py`)

Truth = free fit of the noiseless image. Entries are the median over galaxies of
(rms error of the arm) / (rms error of the free fit on the same noisy image); below 1 is
better. Zones by truth intensity in units of the pixel noise: bright >= 1, faint 0.1 to
1, noise < 0.1. `sN` is the strength with the default tolerances and no ramp.

Huang2013, 93 galaxies, wide depth with the pixel noise multiplied by 5:

| arm | zone | centre | eps | PA | intensity |
|---|---|---:|---:|---:|---:|
| noise s3 | bright | 0.90 | 0.94 | 0.98 | 0.91 |
| noise s3 | faint | 0.73 | 0.62 | 0.56 | 0.90 |
| noise s3 | noise (23 galaxies) | 0.66 | 0.45 | 0.67 | 0.82 |
| noise s10 | bright | 0.82 | 0.92 | 0.95 | 0.88 |
| noise s10 | faint | 0.48 | 0.43 | 0.39 | 0.86 |
| noise s10 | noise | 0.47 | 0.40 | 0.44 | 1.04 |
| noise s1 with the selector penalty, onset 50 px | bright | 0.84 | 1.05 | 1.00 | 1.19 |
| noise s1 with the selector penalty, onset 50 px | faint | 0.58 | 1.21 | 1.02 | 1.06 |
| noise s1 without it, no ramp | faint | 0.90 | 0.80 | 0.63 | 0.92 |
| pull to inner reference, s3 | bright | 0.31 | 3.40 | 1.29 | 2.80 |
| pull to inner reference, s3 | faint | 0.17 | 3.61 | 1.53 | 1.60 |
| pull to inner reference, s0.3 | faint | 0.84 | 1.74 | 1.19 | 1.21 |
| legacy default | bright | 0.08 | 1.05 | 0.99 | 1.05 |
| legacy default | faint | 0.01 | 0.74 | 0.45 | 0.92 |
| legacy default | noise | 0.01 | 1.23 | 1.08 | 1.04 |
| automatic LSB lock | faint | 0.99 | 1.00 | 1.00 | 1.00 |

(The mock components are concentric, so any rule that freezes the centre wins the
centre column trivially.)

S4G disks, 100 galaxies, wide depth, noise x 1 (bright zone, where a regularizer must do
no harm) and noise x 5 (faint zone):

| arm | bright, x1: eps | PA | intensity | faint, x5: eps | PA | intensity |
|---|---:|---:|---:|---:|---:|---:|
| noise s3 | 1.00 | 1.00 | 0.99 | 0.61 | 0.56 | 0.86 |
| noise s10 | 1.00 | 1.00 | 0.96 | 0.42 | 0.52 | 0.83 |
| noise s30 | 1.00 | 1.00 | 0.94 | 0.39 | 0.48 | 0.83 |
| noise s100 | 1.02 | 1.03 | 0.94 | 0.38 | 0.42 | 0.83 |
| radius s0.5, no ramp | 1.59 | 2.02 | 1.15 | 0.94 | 0.49 | 1.01 |
| radius s2, no ramp | 3.87 | 4.88 | 1.96 | 0.63 | 0.88 | 0.82 |
| radius s2, onset 50 px | 1.31 | 1.49 | 0.99 | 0.49 | 0.48 | 0.84 |

The radius rule cannot tell a bright ring from a faint one, so a strength that helps the
faint zone damages the bright zone unless a fixed onset radius protects it, and that
radius is in pixels. The noise rule needs no onset. At noise x 20 on Huang2013 the noise
rule at s100 overshoots (eps 1.19 faint, 1.26 noise zone); s3 to s30 do not.

### SGA-2020, 200 galaxies of batch 01 (real data, variance maps)

Win / loss % of the residual against the free fit beyond the Phase-4 null thresholds
(inner 4.3 %, mid 3.2 %, outer 0.8 %); medians of the outer wander.

| arm | inner | mid | outer | centre px | eps | PA deg |
|---|---|---|---|---:|---:|---:|
| free fit | - | - | - | 6.47 | 0.082 | 9.11 |
| null (lazy gradient off) | 4.5 / 2.0 | 5.5 / 2.0 | 3.0 / 2.5 | 5.68 | 0.087 | 8.55 |
| legacy default | 0.0 / 98.0 | 0.5 / 87.5 | 1.5 / 23.5 | 0.00 | 0.000 | 0.00 |
| noise s3 | 1.0 / 2.0 | 1.5 / 3.0 | 3.0 / 3.5 | 4.67 | 0.059 | 6.17 |
| noise s10 | 1.0 / 6.5 | 2.0 / 5.5 | 2.5 / 4.0 | 3.46 | 0.047 | 3.80 |
| noise s30 | 3.0 / 15.5 | 2.0 / 14.0 | 3.0 / 5.0 | 1.99 | 0.034 | 2.67 |
| noise s10, onset 50 px | 1.5 / 2.0 | 1.5 / 5.0 | 1.5 / 4.0 | 3.59 | 0.048 | 4.34 |
| radius s2, onset 50 px | 4.5 / 44.5 | 0.5 / 27.0 | 2.5 / 3.5 | 3.97 | 0.055 | 3.20 |
| automatic LSB lock | 0.0 / 0.0 | 0.5 / 0.0 | 0.5 / 2.0 | 4.95 | 0.071 | 7.42 |

s3 is within the null on the residual and cuts the outer wander by about a third; that
is why it is the default. s10 is the stronger setting, with a small residual cost.

### HSC edge cases (9 galaxies, `examples/run_cross_galaxy_outer_reg_sweep.py` loaders)

Median over the nine: centre drift beyond 10 px, largest ring-to-ring PA and eps step.

| arm | drift px | PA step deg | eps step | saturated steps (PA, eps) |
|---|---:|---:|---:|---|
| free fit | 19.18 | 5.79 | 0.074 | 2, 5 |
| legacy default | 0.13 | 2.81 | 0.021 | 0, 0 |
| noise s3 | 18.78 | 4.52 | 0.047 | 0, 1 |
| noise s10 | 8.88 | 3.44 | 0.035 | 0, 0 |
| automatic LSB lock | 14.18 | 5.79 | 0.054 | 0, 5 |

**A behaviour the new rule does not reproduce.** On these images the legacy rule froze
the centre (drift 0.13 px). The new rule smooths the eps and PA profiles but leaves
most of the centre drift at s3, because that drift is driven by bright neighbours and
their haloes, which the data report with high confidence. A noise-scaled rule treats a
confident measurement as real. Contamination needs masking, `fix_center`, or the
automatic LSB lock; the regularization is for noise.

A hybrid that damps eps and PA and pulls only the centre toward the inner reference was
tried (`anchor` arms): HSC drift 20.43 px at s3 and 6.09 at s10, SGA inner-zone loss 5.0 %
and 10.0 %. It adds the reference machinery back for little gain and was not adopted.

## Implementation plan

1. `isoster/config.py`: new field `outer_reg_tolerance`; `outer_reg_strength` default 3.0;
   `outer_reg_sma_onset` optional, default None; remove `outer_reg_mode`,
   `outer_reg_ref_sma_factor` and the experimental switches.
2. `isoster/fitting.py`: `sigma_amp` per iteration; damping through
   `_tikhonov_alpha(c_p * sigma_amp / tau_p, lambda)`; remove the outer selector
   penalty, the pull branches and the reference arguments; central penalty times
   `sigma_amp`.
3. `isoster/driver.py`: remove `_build_outer_reference` and the reference result keys.
4. Multi-band: same rule and fields.
5. Tests: flux-scale invariance for the outer and central regularization, single and
   multi-band, with and without a variance map; damping leaves a high-S/N ring unchanged;
   removed options raise a clear error.
6. Documents: 02, 03, 04, 07, 08 (rewritten around the new rule and this evidence),
   technical 1.4.3 and 1.6, 10; examples and benchmark arm files that pass removed
   options.

## Reproduce

    uv run python benchmarks/outer_regularization/flux_scale_dependence.py
    uv run python benchmarks/outer_regularization/mock_truth.py ARMS.json OUT.csv \
        --sample huang2013 --depth wide --noise-boost 5

The arm files, result tables and the SGA and HSC harnesses of this study are in
`outputs/benchmark_outer_regularization/experiment_2026_12_01/` (not tracked); the
experimental switches they use exist at commit `31f5f82` only.

## Status

Implemented in 1.3.0 (commits `1c0c847` and `60bd337`; documents updated in the commit
that added this section). `docs/08-outer-regularization.md` is now the canonical
document for the outer regularization: formula, configuration, evidence, limitations
and migration from 1.2.x. This file stays as the dated design record.

The SGA-2020 rows above for strength 3 and 10 are from the experiment code. The released
code, rerun on the same 200 galaxies on 2026-12-01, gives 1.0 / 3.0, 1.5 / 3.0, 3.0 / 3.5
with wander 4.67 px, 0.059, 6.17 deg at strength 3, and 0.5 / 6.5, 2.0 / 5.5, 2.5 / 5.0
with 3.48 px, 0.048, 3.80 deg at strength 10. The SGA harness is tracked in `sga_isoster`
(`scripts/onetime/_qa_scale_free_regularization.py`). The multi-band scripts and the HSC
example sweep were rerun under 1.3.0 the same day (section 7 of the canonical document).
