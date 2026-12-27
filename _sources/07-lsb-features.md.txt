# LSB Regime Features: Design and Implementation

This document describes the two complementary features that stabilize
isoster isophote fits in the deep low-surface-brightness (LSB) regime:

1. **Automatic LSB Geometry Lock** (`lsb_auto_lock`) — a hard switch that
   freezes geometry once the outward fit crosses a gradient-quality
   threshold.
2. **Outer regularization** (`use_outer_center_regularization`) — a soft
   mechanism that shrinks each geometry step of an outward ring according
   to how well that ring's own data can measure the parameter. It never
   freezes anything.

Both features target outward isophotes whose geometry wanders once the
radial gradient collapses into the background. They act at different
stages and can be used together.

For usage, see `docs/01-user-guide.md` ("Automatic LSB Geometry Lock" and
"Outer Region Center Regularization"). For parameter names and defaults,
see `docs/02-configuration-reference.md` sections 12 and 13. **For the
full reference on the outer regularization (formula, evidence,
limitations, migration from 1.2.x), see
`docs/08-outer-regularization.md`.** This document (07) explains
*why* the features exist, *how* the algorithms were chosen, and
*where* the implementation lives file by file.

:::{admonition} Changed in 1.3.0
:class: note

The outer regularization was redesigned in 1.3.0. The earlier design
(a pull toward an inner reference geometry, a penalty in the choice of
the recorded iteration, and a strength that depended on the image's
flux units) was removed. The automatic LSB lock is unchanged.
:::

## 1. Motivation

Photutils/isofit-style elliptical isophote fitting iterates on the largest
absolute harmonic amplitude to update one geometry parameter per iteration
(the traditional coordinate descent). Convergence is signalled when the
largest amplitude drops below a tolerance. In the high-S/N regime this
works well; in the LSB regime it fails in two distinct ways:

- **Noise-driven amplitude updates**: once the local gradient collapses to
  zero, the harmonic amplitudes are dominated by noise. Each iteration's
  "largest" amplitude is random, so the geometry does a random walk outward
  rather than converging.
- **Contamination-driven amplitude updates**: masked bright neighbours, PSF
  wings, unresolved blends and detector artifacts add slowly varying
  harmonics. The fit walks toward the contaminant instead of staying on
  the galaxy centroid.

The two failures need different tools. The outer regularization is for
the first one (noise). The second one (contamination) is measured by the
data with high confidence, so a rule scaled by the noise lets it through;
it needs a better mask, `fix_center`, or the automatic lock
(`docs/08-outer-regularization.md`, section 7).

Both manifest in the HSC edge-case galaxies in
`examples/example_hsc_edgecases/`. Free fits on the 6-galaxy set show
pre-lock outward centroid drifts from ~1.7 px (clean case) to ~8 px
(blending bright star); `pl_rms` of the centroid trajectory runs
0.4-1.4 px, far above the sub-pixel noise floor of the inner region.

### Why not `fix_center=True`?

`fix_center=True` is the hard solution: freeze x0/y0 for the entire fit.
It works, but it is *too blunt*:

- It throws away the inner fit's own information. If the user does not
  supply an accurate `(x0, y0)`, the frozen center is worse than whatever
  the inner isophotes would have converged to.
- It hides centering errors. A drifting fit is a diagnostic signal; a
  fix_center fit silently bakes in whatever initial guess was used.
- It is incompatible with forced photometry in any useful way (the template
  already fixes geometry).

The two LSB features are softer and data-driven: they act only where
the fit itself signals that it has entered the LSB regime.

### Why not just the auto-lock?

The auto-lock is a hard freeze, and it only fires once the outward fit
has *already* wandered in the region before the lock. The locked tail is
anchored to the last clean isophote's geometry, which may already be
displaced.

The outer regularization fills part of this gap: it slows noise-driven
wander ring by ring as the fit walks outward, with no threshold to
cross. On 200 SGA-2020 galaxies (isoster 1.7.0) the lock alone reduced the
median outer wander of the centre from 5.76 to 4.62 px; the regularization at
its default strength reduced it about as much, to 4.66 px, and at strength 10
to 3.35 px (`docs/08-outer-regularization.md`, section 6.4). The
regularization's larger gain is in the ellipticity and position angle (wander
0.056 and 5.67 deg at the default strength against 0.066 and 7.05 deg with the
lock). The two used together were not measured in that study.

## 2. Algorithmic considerations

### 2.1 Automatic LSB Geometry Lock

The detector and the lock mechanism are deliberately simple.

**Detector.** An outward isophote is classified as "LSB-regime" when any
of the following hold:

- Its `stop_code == -1` (isophote failed to converge).
- `grad >= 0` (positive or flat radial gradient — not a galaxy profile).
- `|grad_error / grad| > lsb_auto_lock_maxgerr` (gradient relative error
  exceeds the threshold, default 0.3).

See `isoster/driver.py` → `_is_lsb_isophote(iso, maxgerr_thresh)`.

The earlier session used a second threshold
`lsb_auto_lock_grad_snr` (`|grad / grad_error| < 3.0`); it was dropped in
this branch because it tested the same ratio as `maxgerr` — two knobs
that are in fact one.

**Debounce.** A single isophote crossing the threshold is not enough: the
detector counts consecutive trips (`lsb_auto_lock_debounce`, default 2).
A single noisy isophote therefore cannot commit the lock. A gradient or
gradient error that is missing or non-finite, or a gradient error of
exactly zero, is treated by the detector itself as "cannot assess": that
isophote does not count as a trip and resets the streak.

**Lock commit.** When the debounce counter reaches its threshold, the
driver:

1. Walks back `debounce` isophotes to select the *anchor* — the last clean
   outward isophote before the LSB tail started.
2. Builds a locked `IsosterConfig` clone (`_build_locked_cfg`) with
   `fix_center/fix_eps/fix_pa=True` at the anchor geometry, and swaps the
   integrator to `lsb_auto_lock_integrator` (default `"median"`, more
   robust against contamination).
3. Re-runs the remaining outward schedule under the locked clone.
4. Marks each locked isophote with `lsb_locked=True`, and the
   *committing trigger* isophote — the last of the debounce streak,
   which was itself fit free — with both `lsb_locked=True` and
   `lsb_auto_lock_anchor=True`. The geometry anchor selected in step 1
   is not marked.

The three fix flags on the clone disable the geometry updates for the
locked tail, so the remaining isophotes are measured on a single frozen
ellipse. They still pass through the normal per-isophote loop, with the
usual gradient check, not through the forced-photometry routine. (In 1.8.0 rings reduced with the
median keep the Python iteration loop; only mean-integrator rings run the whole loop in one
compiled call.) The median integrator avoids one additional
failure mode: a bright pixel inside the locked ellipse dragging the mean
intensity upward.

### 2.2 Outer regularization

The rule is a step damping measured against the ring's own noise. On
every iteration of an outward ring, and for each of the centre, the
ellipticity and the position angle:

```
sigma_amp = 1-sigma error of a geometry harmonic amplitude on this ring
sigma_p   = |c_p| * sigma_amp      1-sigma uncertainty of parameter p
tau_p     = tolerance of p         (centre: a fraction of sma, times sma)
alpha_p   = lambda * (sigma_p / tau_p)^2
            / (1 + lambda * (sigma_p / tau_p)^2)
step_p    = (1 - alpha_p) * free step
```

`c_p` is the factor that turns a harmonic amplitude into a step of
parameter `p` (it contains 1 / gradient) and `lambda` is
`outer_reg_strength`. Where the data
fix a parameter much better than its tolerance, `alpha_p` is close to 0
and the ring moves freely. Where they do not, `alpha_p` approaches 1 and
the ring stays near the previous one. The full formula, with every
symbol, is in `docs/08-outer-regularization.md`, section 3.

Three design decisions are worth recording.

**Compare like with like.** Every quantity in `alpha_p` is a ratio of two
numbers in the same units, so the fit does not change when the image is
multiplied by a constant. The rule used up to 1.2.4 did not have this
property: the same strength damped harder on an image stored in small
flux units (a 0.20 px centre shift for a factor 1000 on a mock; a frozen
geometry far inside the onset radius on Legacy Survey images).

**Let the noise decide where the damping starts.** The earlier rule
needed an onset radius in pixels to protect the bright inner rings. In
the new rule a bright ring has a small `sigma_p` and is left alone at
any radius, so no radius has to be chosen
(`outer_reg_sma_onset = None` by default). A ramp in radius remains
available as an option:

```
lambda(sma) = outer_reg_strength / (1 + exp(−(sma − onset) / width))
```

**Damp steps; do not pull toward a reference.** Two mechanisms of the
earlier design pulled the outer rings toward one fixed geometry built
from the inner rings: a direct pull in the step (`outer_reg_mode="solver"`)
and a penalty in the choice of the recorded iteration. Real galaxies
change ellipticity and position angle with radius, and one fixed
reference contradicts that. On mocks with a known answer the pull made
the ellipticity errors 1.4 to 3.6 times those of the free fit, and the
iteration-choice penalty turned a faint-zone gain (0.80 of the free
fit's error) into a loss (1.21). Both were removed in 1.3.0, together
with `outer_reg_mode`, `outer_reg_ref_sma_factor` and the reference
result keys.

**All three parameters are damped by default**, in single-band and
multi-band fits. In the outskirts all four harmonic amplitudes are noise
of similar size; damping the centre alone only moves the random walk
into the ellipticity and the position angle. Set a tolerance to
`float("inf")` only when that parameter should intentionally stay
undamped.

**The tolerance is the only per-parameter setting.** Releases up to
1.2.x also had a per-parameter weight (`outer_reg_weights`). It was
removed in 1.3.0 because under the new rule a weight would only rescale
the tolerance: a weight `w` is the same as dividing that parameter's
tolerance by `sqrt(w)`.

**`geometry_convergence` is switched on.** A damped ring is not allowed
to chase its harmonic amplitudes below the usual convergence threshold,
so many outer rings would run to `maxit` with no change to the recorded
geometry. The config validator therefore sets
`geometry_convergence=True` whenever
`use_outer_center_regularization=True`, with a `UserWarning` whenever it
was `False`. Because `False` is the default, the warning also appears
when the user did not set the field at all; pass
`geometry_convergence=True` explicitly to silence it.

### 2.3 Inward-first loop ordering

The driver runs the *inward* loop before the outward loop. This is
unconditional. The order was introduced for the earlier design of the
outer regularization, which needed the inner rings first; nothing
depends on it any more, and it was kept because the inward loop does
not use any outward result and the returned list is assembled in
ascending `sma` either way.

See the note in `docs/04-architecture.md` ("Inward-first loop order").

## 3. Composition

The two features can be used together:

- **Before the lock** (`sma < transition_sma`): the outer regularization
  is active (when enabled) and damps the steps of each outward ring. The
  auto-lock is idle.
- **Lock commit** (one isophote): auto-lock walks back to the anchor, the
  last clean isophote before the trigger streak. The outer regularization
  does not touch the lock mechanism.
- **Locked tail** (`sma ≥ transition_sma`): geometry is frozen by the
  `_build_locked_cfg` clone. There is no geometry step left, so the
  regularization has nothing to damp.

Neither feature is aware of the other. One side effect to know: the
outer regularization switches on `geometry_convergence`, which also
applies to the rings before the lock; `lsb_auto_lock` on its own leaves
that setting as given.

## 4. Guards and limitations


### Forced photometry

Both features are wired into the regular-mode driver only. In template
forced-photometry mode (`_fit_image_template_forced`), geometry is
prescribed by the template and the features are no-ops.

To avoid silent no-ops, `fit_image` emits a `UserWarning` at
runtime, before it hands over to the forced-photo driver, if either `lsb_auto_lock=True` or
`use_outer_center_regularization=True` is set together with a template.
This is intentional: a user who flips the flag in a config and later
reuses that config in forced-photo mode should see a clear message.

### `fix_center=True`

The centre part of the outer regularization acts on the steps of
`(x0, y0)`; if those are fixed, it has nothing to do. The same holds for
`fix_eps` and `fix_pa`. No warning is emitted for these combinations.


The auto-lock cannot be combined with `fix_center=True` (or `fix_eps`,
`fix_pa`): the config validator raises a `ValueError`, because the lock
needs free geometry at the start of the outward growth.

### Sampling and harmonic modes

Neither feature touches the sampling path (`sampling.py`) or the harmonic
fits themselves (the coefficients `fitting.py` measures on each ring). The
outer regularization rescales the geometry step computed from those
coefficients (§2.2).

- `use_eccentric_anomaly=True` (more even sampling around elongated
  isophotes, recommended for high ε) — both features work unchanged.
- `simultaneous_harmonics=True` (ISOFIT mode, Ciambur 2015 joint fit) —
  the lock works unchanged, because the detector reads only gradient
  diagnostics. The outer regularization is **skipped** for the whole fit:
  the step damping is not connected to the joint fit (a `UserWarning`
  says so at config time).

### What the outer regularization does not do

- It does not stop a centre drift caused by bright neighbours. On nine
  HSC edge cases (isoster 1.7.0) the median drift was 17.82 px for the
  free fit and 15.55 px at the default strength, with more drift than
  the free fit on six of the nine
  (`docs/08-outer-regularization.md`, sections 6.5 and 7).
- Without a variance map its noise estimate includes whatever the
  harmonic model does not describe, so the first steps of a badly
  started ring are damped.

### Output keys

Both features only *add* new result-dict keys. They never modify the
per-isophote schema shape, so downstream consumers that don't know about
them keep working. New keys:


- `results["lsb_auto_lock"]` — `True` whenever the option was on. It does
  not say whether the lock fired; `lsb_auto_lock_sma` does.
- `results["lsb_auto_lock_sma"]` — commit sma, or None when the lock
  never fired.
- `results["lsb_auto_lock_anchor_sma"]` — sma of the true geometry
  anchor (the last clean isophote before the debounce streak, whose
  geometry the lock froze to), or None. The per-row
  `lsb_auto_lock_anchor` marker goes on the committing trigger instead.
- `results["lsb_auto_lock_count"]` — number of isophotes carrying
  `lsb_locked=True`: the locked tail plus the committing trigger, which
  was itself fit free.
- `results["use_outer_center_regularization"] = True` when the outer
  regularization was on. It adds no other key. (The reference keys
  `outer_reg_x0_ref`, `outer_reg_y0_ref`, `outer_reg_eps_ref` and
  `outer_reg_pa_ref` of 1.2.x were removed in 1.3.0.)
- Per-isophote: `iso["lsb_locked"]` and `iso["lsb_auto_lock_anchor"]`.

## 5. Empirical validation

### 5.1 Outer regularization

The evidence for the 1.3.0 rule (mocks with a known answer, 200
SGA-2020 galaxies, nine HSC edge cases, and the comparison with the
removed designs) is in `docs/08-outer-regularization.md`, section 6. The
tables that stood here before described the removed rule and were
deleted.

### 5.2 Automatic lock on the HSC edge cases

The benchmark is
`examples/example_hsc_edgecases/run_lsb_mode_sweep.py`, run on isoster 1.7.0
(2026-12-05) with `--arms baseline_std A_std A_ea A_isofit --no-qa --repeats 5`
(record `docs/publication/reference/2026-12-05-session-b-quick-items-1-7-0.md`).
It keeps the two arms that do not involve the outer regularization —
`baseline` (free fit) and `A` (`lsb_auto_lock=True`) — in three
sampling/harmonic modes (`std`, `ea`, `isofit`) over 6 HSC edge-case
galaxies. The script's `B` arms use options removed in 1.3.0 and are not run.
The tables that stood here before were measured before 1.3.0 and are replaced.

#### Pre-lock combined drift (pixels)

The largest centre offset, `sqrt(max|dx|² + max|dy|²)`, of the outward rings
from the ring at `sma0`, counted for the `A` arms on the rings inside the lock
radius (in brackets, pixels). The free fit has no lock, so its column counts all
outward rings.

| galaxy     | baseline | A_std         | A_ea           | A_isofit       |
|------------|---------:|--------------:|---------------:|---------------:|
| 10140088   |    12.77 |  3.27 [232.3] |   4.55 [255.5] |   4.90 [281.0] |
| 10140002   |    16.62 |  8.82 [281.0] |   4.36 [211.1] |  40.55 [309.1] |
| 10140006   |    39.48 |  7.84 [191.9] |  16.46 [255.5] |   6.72 [232.3] |
| 10140009   |    12.52 | 12.52 [211.1] |  10.91 [174.5] |  23.82 [211.1] |
| 10140056   |     6.82 |  1.63 [119.2] |   2.88 [108.3] |   4.97 [131.1] |
| 10140093   |     8.02 |  1.78 [144.2] |   1.60 [108.3] |   0.91 [119.2] |

Observations:

- **The lock does not change the fit before it.** Inside the lock radius the
  `A_std` rings equal the free fit's to the last bit on all six galaxies, so the
  `A_std` column is the free fit's drift up to the lock radius. The gap between
  the two columns is how far the free fit wanders beyond it: on five of the six
  galaxies the free fit's largest offset lies beyond the lock radius (for example
  39.48 px over all rings against 7.84 px inside the lock radius on `10140006`),
  and the lock removes it by freezing the geometry. On `10140009` the largest
  offset is inside the lock radius, where the lock cannot help.
- **In-loop ISOFIT is the regression case.** On `10140002` the drift before the
  lock is 40.55 px under `A_isofit` against 8.82 px under `A_std` (on code before
  1.3.0: 15.23 against 5.52 px); on `10140009` 23.82 against 12.52 px. The outer
  regularization cannot help here, because it is skipped under
  `simultaneous_harmonics=True`.
- Each mode locks at its own radius, so the windows of the three `A` columns
  differ.

#### Runtime (seconds, sum over the 6 galaxies)

Each galaxy's time is the median of 5 fits after one untimed fit per arm, on a
shared machine (load average about 12 on 20 cores).

| arm          | total (s) | per galaxy (s) | / baseline_std | / A_std |
|--------------|----------:|---------------:|---------------:|--------:|
| baseline_std |     1.260 |          0.210 |           1.00 |    1.13 |
| A_std        |     1.116 |          0.186 |           0.89 |    1.00 |
| A_ea         |     1.526 |          0.254 |           1.21 |    1.37 |
| A_isofit     |     1.874 |          0.312 |           1.49 |    1.68 |

Observations:

- With the lock the fit took 0.89 of the free fit's time (1.7.0): the rings beyond
  the lock radius are measured on one frozen ellipse, without geometry updates.
- On top of the lock, eccentric-anomaly sampling costs 1.37 times and in-loop
  ISOFIT 1.68 times the default sampling. Both forgo the compiled ring iteration
  of 1.4.1. The ratios of a bare fit on the timing fixture of the technical
  chapter are in `docs/technical/1.4.1-eccentric-anomaly-isofit.md` ("Compute
  overhead"), checked against `benchmarks/draft_timings/reference_timings.json`.
- The ratios in this table do not hold for 1.8.0 (rough new ones:
  `docs/publication/reference/2026-12-27-relative-costs-1-8-0.md`). The default
  rings now run their whole iteration loop in one compiled call. The locked rings (median integrator), eccentric-anomaly sampling
  and in-loop ISOFIT do not, so the last two costs are relatively larger than
  shown.

On code before 1.3.0 (version not recorded, timings not archived) this table
gave 2.0, 2.1, 2.2 and 2.3 s, and the lock, eccentric anomaly and ISOFIT were
said to add about 5 %, 5-10 % and 10-20 %; on isoster 1.1.0 the bare-fit ratios
of the technical chapter were 1.02 (eccentric anomaly) and 1.31 (in-loop
ISOFIT), archive at git `a8063d7`.

## 6. Implementation, file by file

### `isoster/config.py`

The "Outer Region Regularization" and "Automatic LSB Geometry
Lock" blocks define the config fields (sections 13 and 12 of
`docs/02-configuration-reference.md`, respectively; `config.py` itself
has no section numbers). Key pieces:

- Outer-regularization fields:
  - `use_outer_center_regularization: bool = False`
  - `outer_reg_strength: float = 3.0`
  - `outer_reg_tolerance: dict = {"center": 0.05, "eps": 0.05, "pa": 0.1}`
    — `center` as a fraction of sma, `eps` dimensionless, `pa` in
    radians. All three keys are required and must be positive. Set one
    to `float("inf")` only when that parameter should intentionally
    remain undamped.
  - `outer_reg_sma_onset: Optional[float] = None` — optional ramp in
    radius; `None` means no ramp.
  - `outer_reg_sma_width: Optional[float] = None` — width of that ramp;
    `None` means `0.4 * outer_reg_sma_onset`.
  - Removed in 1.3.0: `outer_reg_mode`, `outer_reg_ref_sma_factor` and
    `outer_reg_weights`. Passing any of them raises an error that says
    so.


- LSB auto-lock fields:
  - `lsb_auto_lock: bool = False`
  - `lsb_auto_lock_maxgerr: float = 0.3`
  - `lsb_auto_lock_debounce: int = 2`
  - `lsb_auto_lock_integrator: str = "median"`

- Validators for the two blocks:
  - `outer_reg_sma_onset < sma0` → warn.
  - `outer_reg_tolerance` with a missing key, an unknown key or a
    non-positive value → raises.
  - `use_outer_center_regularization=True` with `simultaneous_harmonics=True`
    → warn (the step damping is not connected to the joint ISOFIT fit, so
    the feature is skipped).
  - `use_outer_center_regularization=True` with `geometry_convergence=False`
    → flips `geometry_convergence=True` and warns (otherwise outer
    isophotes hit maxit with zero geometry change). `False` is the
    default, so this fires unless the user sets `True` explicitly.
  - `lsb_auto_lock=True` with any of `fix_center/fix_pa/fix_eps=True` →
    raises, since the lock would conflict with prescribed geometry.
  - `lsb_auto_lock=True` with `debug=False` → warns only. The config
    object keeps `debug=False`; `fit_image` then runs on a working copy
    with `debug=True`, because the detector needs the gradient
    diagnostics. `debug=True` also computes the aperture-photometry
    columns (`full_photometry`), which adds run time.

### `isoster/driver.py`

The driver owns the detector and the lock commit. It has no code for
the outer regularization beyond passing the config to the per-isophote
fitter and writing the result flag. Key symbols:

- `_is_lsb_isophote(iso, maxgerr_thresh)` — the detector.
- `_build_locked_cfg(cfg, anchor_iso, locked_integrator)` — clones the
  config and freezes geometry for the locked tail.
- `_mark_lsb_lock_state(iso, locked, is_anchor=False)` — single write site
  for `lsb_locked` / `lsb_auto_lock_anchor`, so future loop reorderings
  cannot accidentally mutate the anchor dict twice.

In `fit_image` (the regular-mode path is inline in the driver):

1. Initialize `lsb_state = {"locked": False, "consec": 0, "transition_sma": None,
   "anchor_index": None, "anchor_sma": None}`.
2. Mark the anchor with `_mark_lsb_lock_state(anchor_iso, locked=False)`.
3. In the outward loop, after each successful isophote:
   - `_mark_lsb_lock_state(next_iso, locked=lsb_state["locked"])`.
   - If not yet locked, run `_is_lsb_isophote`; increment or reset the
     debounce counter.
   - When the counter hits `lsb_auto_lock_debounce`, pick the anchor
     `debounce` isophotes back, build the locked clone, re-mark the trigger
     isophote with `locked=True, is_anchor=True`, switch the loop to the
     locked clone, and seed the next isophote from the anchor's geometry.
4. After the outward loop finishes, write result-dict keys:
   - `result["lsb_auto_lock"] = True`
   - `result["lsb_auto_lock_sma"] = lsb_state["transition_sma"]`
   - `result["lsb_auto_lock_anchor_sma"] = lsb_state["anchor_sma"]`
   - `result["lsb_auto_lock_count"] = sum(1 for iso in ... if iso.get("lsb_locked"))`
   - `result["use_outer_center_regularization"] = True` (when enabled)

With a template, `fit_image` emits a `UserWarning` when either feature
flag is set and then returns through the forced-photo driver
(`_fit_image_template_forced`) before any of the above.

### `isoster/fitting.py` and `isoster/_shared.py`

The per-isophote fitter owns the step damping.

- `_tikhonov_alpha(coeff, lambda_sma)` in `isoster/_shared.py`
  (the name is historical) returns the shrink fraction
  `alpha = lambda·coeff² / (1 + lambda·coeff²)` in `[0, 1)`, with
  `coeff = sigma_p / tau_p`. 0 leaves the step untouched; values near 1
  nearly freeze it. An infinite tolerance gives `coeff = 0` and so
  `alpha = 0`.

- `fit_isophote` reads the settings once per isophote: the
  tolerances (the centre's multiplied by `sma`) and the strength (times
  the optional ramp). The damping is on for outward rings only and is
  off under `simultaneous_harmonics=True`.

- On every iteration it computes the amplitude noise `sigma_amp`: the
  square root of the mean of the four geometry-harmonic variances. With
  a variance map these come from the exact covariance matrix; without
  one the matrix is scaled by the scatter of the ring about its harmonic
  model. The value is computed only when a regularization is on, so
  fits without one are unchanged.

- Each geometry update (both `geometry_update_mode` branches, all four
  harmonics) then shrinks its step:

  ```python
  if outer_damp_on:
      alpha = _tikhonov_alpha(coeff * sigma_amp / tolerance, strength)
      step = (1 - alpha) * step
  ```

  `step` already carries `geometry_damping` and the gradient
  signal-to-noise factor `clip(|grad/grad_error|/3, 0.1, 1)` that the
  fitter applies to every step, with or without this feature. Clipping
  (`clip_max_*`) is applied to the damped step. In
  `geometry_update_mode="simultaneous"` the center clip acts on the
  length of the shift vector, with limit
  `max(clip_max_shift, 0.05·sma)`.

- The amplitude that ranks the iterations of a ring,
  `effective_amp = abs(max_amp) + sigma_amp * central_penalty`, no longer
  contains any outer-regularization term. The remaining term belongs to
  the central regularization and is multiplied by `sigma_amp`, so it is
  in flux units for any calibration. The convergence criterion
  (`|max_amp| < conver·convergence_scale·rms`) uses the raw harmonic
  amplitude.

The multi-band fitter (`isoster/multiband/fitting_mb.py`) applies the
same rule, with `sigma_amp` read from the covariance of the four shared
geometry harmonics of the joint fit. It is skipped under
`multiband_higher_harmonics="simultaneous_in_loop"`.

### Tests

`tests/integration/test_lsb_auto_lock.py` covers the auto-lock: detector
trigger, debounce, anchor mutation, marker keys, result-dict keys,
forced-photo guard, compatibility with existing modes.
`tests/integration/test_outer_center_regularization.py` covers the outer
regularization: defaults, config warnings and errors, a fit with all
tolerances infinite equal to the free fit, reduced step scatter, the lock still
firing with the feature on, the forced-photo guard.
`tests/unit/test_regularization_scale_free.py` checks that the fit does
not change when the image is multiplied by a constant (outer and central
regularization, single- and multi-band, with and without a variance
map), that bright rings are not damped, and that the removed options
raise.

The full suite collects 2382 tests (5 deselected, 2377 selected) as of 2026-12-27 (isoster 1.8.0); regenerate with `uv run pytest tests/ --collect-only -q | tail -2` rather than trusting this figure.

## 7. Future work

- **Contamination-driven centre drift.** The 1.3.0 rule is for noise and
  leaves a drift toward bright neighbours in place. A rule that damps the
  ellipticity and position angle and pulls only the centre toward an
  inner reference was tried and not adopted (little gain for the
  machinery it brings back). A robust treatment probably belongs in the
  masking or in the lock.
- **The lock together with the regularization.** The two were measured
  separately in the 1.3.0 study; their combined effect on the anchor the
  lock commits to still needs a measurement.
- **A noise estimate free of model misfit without a variance map.** In
  an unweighted fit the amplitude noise includes real structure the
  harmonic model does not describe.
