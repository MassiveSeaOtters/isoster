# Algorithm walkthrough

How a single call to `fit_image` turns a 2-D galaxy image into a
list of fitted elliptical isophotes. This page is a *visual*
companion to the technical chapter — it summarizes the pipeline,
the per-isophote loop, and the major branches through Mermaid
flowcharts. The accompanying prose discussion lives in the
[technical chapter](../technical/1.0-overview.md).

## 1. Image-level pipeline

Regular mode of `fit_image` (`isoster/driver.py`) is a single
linear pipeline. There is exactly one mode switch at the top: if a
`template` is supplied, the call dispatches to template-based
forced photometry; otherwise the iterative pipeline runs.

```{mermaid}
flowchart TD
    Start([fit_image]) --> Mode{"template<br/>provided?"}
    Mode -- yes --> Forced["Template forced photometry<br/>(reuse each template geometry)"]
    Mode -- no --> Anchor["Anchor isophote at sma0<br/>(fit_isophote, retries,<br/>moment rescue)"]
    Anchor --> AnchorOK{"stop_code ∈<br/>{0, 1, 2}?"}
    AnchorOK -- no --> FailExit["Return only<br/>central pixel result<br/>(at the starting centre)"]
    AnchorOK -- yes --> Inward["Inward growth loop<br/>down to max(minsma, 0.5)"]
    Inward --> Central["fit_central_pixel (sma = 0)<br/>at the innermost accepted<br/>ring's centre"]
    Central --> Outward["Outward growth loop<br/>up to maxsma"]
    Outward --> CoGChk{"compute_cog?<br/>(regular only)"}
    CoGChk -- yes --> CoG[Attach curve of growth]
    CoGChk -- no --> Sort
    CoG --> Sort["Assemble results['isophotes']<br/>(sorted by ascending sma)"]
    Sort --> Done([Return results])
    Forced --> Done
```

*Figure 1 — Image-level pipeline. `template` takes priority over
regular mode; the inward loop unconditionally runs before the
outward loop; the result list is always assembled in ascending-SMA
order.*

:::{admonition} Inward-first execution order
:class: note

The inward loop runs before the outward loop in *every*
regular-mode fit. The order does not affect the output: the
inward loop uses no outward result, and consumers that iterate
`results['isophotes']` by index are unaffected because the list
is still assembled in SMA-sorted order. (The order was introduced
for an earlier design of the outer regularization, removed in
1.3.0, that built a reference geometry from the inner rings.)
:::

### Mode-selection priority

| Trigger | Mode | Driver function |
|---|---|---|
| `template` argument supplied | Template-based forced photometry | `_fit_image_template_forced` |
| Otherwise | Regular iterative fitting | inline in `fit_image` |

`template` accepts a results dict, a FITS path, or a list of
isophote dicts. `template_isophotes` is still accepted as a
deprecated alias.

## 2. Per-isophote fit loop

Each isophote — the anchor at `sma0` and every step of the inward
and outward loops — is fitted by `fit_isophote`
(`isoster/fitting.py`). The loop runs up to `maxit` iterations.
The dominant first / second harmonic amplitude is used both to
choose which geometry parameter to update and as the convergence
criterion. Convergence is declared only after at least `minit`
iterations.

Since 1.8.0 a default ring (mean integrator, polar-angle sampling,
no ISOFIT, no regularization) runs this whole loop in one compiled
call, `ring_loop.ring_loop`. The Python loop serves the other fits,
and the rings the compiled loop hands back (stop codes 1 and 3,
nearly degenerate fits). Both give the same numbers.

```{mermaid}
flowchart TD
    Iter([Iteration i = 0]) --> Sample["Sample intensities along ellipse<br/>n = max(64, 2π·sma)"]
    Sample --> Clip["Sigma-clip<br/>(sclip / sclip_low / sclip_high · nclip)"]
    Clip --> EarlyChk{Early exit?}
    EarlyChk -- "actual &lt; (1−fflag)·total" --> SC1[stop_code = 1]
    EarlyChk -- "&lt; 6 valid points" --> SC3[stop_code = 3]
    EarlyChk -- ok --> Harm["Fit 1st &amp; 2nd harmonics<br/>I₀, A₁, B₁, A₂, B₂"]
    Harm --> Grad["Compute / reuse radial gradient<br/>(lazy if use_lazy_gradient)"]
    Grad --> GradChk{"Gradient checks<br/>(outward only):<br/>|grad_err/grad| ≤ maxgerr,<br/>sign sane, 2-strike rule"}
    GradChk -- "2nd strike or grad=0" --> SCm1["stop_code = −1"]
    GradChk -- ok / inward --> Dom["Pick dominant<br/>max(|A₁|, |B₁|, |A₂|, |B₂|)<br/>→ parameter update target"]
    Dom --> Track["Track best geometry by<br/>effective_amp = |max_amp| + reg_penalty"]
    Track --> ConvChk{"|max_amp| &lt; conver · scale · effective_rms<br/>AND i ≥ minit?"}
    ConvChk -- yes --> SC0[stop_code = 0]
    ConvChk -- "no, i &lt; maxit" --> Update["Damped, clipped geometry update<br/>(geometry_damping, clip_max_*)"]
    Update --> Step([i = i + 1])
    Step --> Sample
    ConvChk -- "no, i = maxit" --> SC2["stop_code = 2<br/>(best-so-far)"]
    SC0 --> Attach["Optional attach blocks:<br/>parameter errors,<br/>higher-order harmonics,<br/>aperture metrics"]
    SC2 --> Attach
    Attach --> Return([Return isophote dict])
    SC1 --> Return
    SC3 --> Return
    SCm1 --> Return
```

*Figure 2 — Per-isophote fit loop. Stop codes carry semantics:
**0** ok, **1**–**2** caution, **3** and **−1** failure. See
[Section 8](#8-stop-codes) for the full table.*

:::{admonition} Convergence with a noise floor
:class: note

When `sigma_bg` is provided,
`effective_rms = max(rms, sigma_bg)` (since 1.6.0; before, the floor
was `sigma_bg / √N` with `N` the number of surviving samples, an
error of the mean that a per-sample scatter rarely fell below). This
stops the solver
from chasing noise-induced asymmetries in LSB regions where
`rms` can dip below the photon-noise limit.
:::

:::{admonition} Convergence scale factor
:class: note

`scale` in the convergence test is an SMA-dependent factor set
by `convergence_scaling`. The default `'sector_area'` uses
`scale = max(1, sma · Δsma · Δθ)` with `Δsma` the SMA step and
`Δθ = 2π/N` the angular sample spacing, so the threshold scales
roughly with the area of one sample sector; `'sqrt_sma'` uses
`max(1, √sma)` and `'none'` uses `1`.
:::

:::{admonition} Lazy gradient
:class: note

By default the radial gradient is evaluated once on iteration 0
and reused. If the geometry stops improving for three
consecutive iterations, after a failed gradient check, or when the
gradient has no error estimate, it is re-evaluated. The
gradient costs one extra sampling pass (a one-sided difference
reusing the current sample), so iterations that reuse the
cached gradient cost one sampling pass instead of two.

Since 1.4.0 the stored harmonics are not divided by this gradient.
Once the ring has settled, two more rings are read on the reported
ellipse, just inside and just outside `sma`, and their centred
difference normalizes `a_n` and `b_n` (see the algorithm notes,
"Gradient of the harmonic normalization").
:::

:::{admonition} Gradient-SNR damping
:class: note

If the local gradient is noisy (SNR < 3), `geometry_damping` is
dynamically reduced so the iteration cannot overfit the noise
floor.
:::

:::{admonition} Step clipping
:class: note

Hard caps `clip_max_shift`, `clip_max_pa`, `clip_max_eps` bound
the per-iteration update. This prevents runaway divergence when
a single iteration crosses an image defect or extreme noise
patch.
:::

## 3. Geometry update mapping

Step 7 of the fit loop picks *one* geometry parameter to correct
per iteration (in the default `geometry_update_mode='largest'`):
the parameter whose harmonic amplitude is largest. This is the same
coordinate-descent strategy used by `photutils.isophote` and IRAF
`Ellipse` (Jedrzejewski 1987). The `'simultaneous'` mode instead
updates all four parameters every iteration and pairs naturally
with a smaller `geometry_damping`.

| argmax index | Harmonic term | Basis | Updated parameter |
|---|---|---|---|
| 0 | `A₁` | sin(θ) | Center, minor-axis component |
| 1 | `B₁` | cos(θ) | Center, major-axis component |
| 2 | `A₂` | sin(2θ) | Position angle (PA) |
| 3 | `B₂` | cos(2θ) | Ellipticity, with bounds & wrap handling |

Constraint flags (`fix_center`, `fix_pa`, `fix_eps`) zero the
corresponding harmonic terms in the dominance selection so that
constrained axes simply do not enter the argmax. With `fix_pa` the
ellipticity stops at 0 instead of turning the position angle by
90° (1.8.0), and at `eps = 0` a `B₂` that asks for a negative
ellipticity is ignored too.

## 4. Sampling — φ vs eccentric anomaly

The ellipse is sampled at `n_samples = max(64, int(2·π·sma))`
points. A default fit reads them in compiled code (the image or its
spline coefficients); `scipy.ndimage.map_coordinates` through
`compute_ellipse_coords` is the reference read, used with
eccentric-anomaly sampling and by the other fits that cannot use the
compiled read. There are two angular conventions for the basis of the
harmonic fit:

```{mermaid}
flowchart LR
    subgraph phi["use_eccentric_anomaly = False  (default)"]
      P1[Sample uniform in φ<br/>position angle] --> P2[Harmonic basis: φ]
      P2 --> P3[Geometry corrections use<br/>φ-basis coefficients]
    end
    subgraph ea["use_eccentric_anomaly = True"]
      E1[Sample uniform in ψ<br/>eccentric anomaly] --> E2[Harmonic basis: ψ]
      E2 --> E3[Geometry corrections use<br/>ψ-basis coefficients directly]
    end
```

*Figure 3 — The two angular conventions for harmonic sampling.
Stepping ψ uniformly distributes samples more evenly around a highly
elliptical isophote than stepping φ — though not exactly uniformly in
arc length — which is one of the two motivations for Ciambur 2015. The
other, and the stronger one, is that the geometry corrections are
themselves derived in ψ.*

:::{admonition} When to switch on EA mode
:class: note

Recommended for ellipticity above ~0.3 and required for edge-on
disks and X-shaped / peanut bulges where uniform-in-φ sampling
under-samples along the major axis. The update consumes the fitted
ψ-basis coefficients directly; `x0`, `y0`, `eps`, and `pa` retain
their usual geometric meanings.
:::

## 5. Solver — OLS vs WLS

ISOSTER uses a single design-matrix solver internally. The only
difference between the two paths is the inner-product matrix.

```{mermaid}
flowchart TD
    VMChk{"variance_map<br/>provided?"}
    VMChk -- no --> OLS["OLS: min ‖y − Ax‖²<br/>cov = (AᵀA)⁻¹ · σ²_res<br/>(σ²_res from fit residuals)"]
    VMChk -- yes --> WLS["WLS: min ‖W^{½}(y − Ax)‖²<br/>W = diag(1 / σ²ᵢ)<br/>cov = (AᵀWA)⁻¹  (exact)"]
    OLS --> Same["Identical fitting loop, identical convergence rule.<br/>No variance map ⇒ plain OLS solve everywhere."]
    WLS --> Same
```

*Figure 4 — OLS / WLS branch. The WLS covariance needs no
residual-variance rescaling; it is exact only for independent
samples and a correct variance map.*

| Quantity | OLS | WLS |
|---|---|---|
| Normal equations | `AᵀA x = Aᵀy` | `AᵀWA x = AᵀWy` |
| Parameter covariance | `(AᵀA)⁻¹ · σ²_res` | `(AᵀWA)⁻¹` |
| Intensity error (`intens_err`) | `rms / √N` | `1/√Σ σᵢ⁻²`, the error of the weighted mean of the clipped samples (1.6.0; before, a free fit reported `√[(AᵀWA)⁻¹]₀₀` of the harmonic fit) |
| Gradient error | scatter-based | `√(Var(mean_c) + Var(mean_g)) / Δr` with `Var(mean) = 1/Σ σᵢ⁻²` |

:::{admonition} What WLS buys you
:class: note

Errors come directly from the per-pixel variance map rather
than from fit residuals; cosmic rays and hot pixels are
automatically down-weighted; gradient error is separated from
galaxy-structure scatter (arms, dust, bars). WLS composes with
all constraint and harmonic modes.
:::

## 6. Harmonics — post-hoc vs ISOFIT

All higher-order harmonics (`a₃, b₃, a₄, b₄, …` for orders in
`harmonic_orders`, default `[3, 4]`) are available, but how they
are *computed* differs along two axes: when they are fitted, and
which design matrix is used during iteration. The two paths
converge on the same output schema.

```{mermaid}
flowchart TD
    SH{"simultaneous_harmonics?"}
    SH -- "false (default)" --> Post["Inside loop: 5-param fit<br/>(I₀, A₁, B₁, A₂, B₂ only)"]
    Post --> PostFit["After convergence:<br/>fit harmonic_orders post-hoc<br/>on converged geometry"]
    SH -- true --> ModeChk{"isofit_mode"}
    ModeChk -- "'in_loop'" --> InLoop["Joint design matrix every iteration:<br/>[1, sin θ, cos θ, sin 2θ, cos 2θ,<br/>sin n₁θ, cos n₁θ, …]<br/>Cross-correlations between<br/>geometry &amp; higher harmonics"]
    ModeChk -- "'original'" --> Orig["5-param fit inside loop;<br/>one extended joint fit<br/>after convergence<br/>(Ciambur 2015 original)"]
    InLoop --> FBChk{"n_points &lt;<br/>2 · L + 5?<br/>(L = len(harmonic_orders))"}
    Orig --> FBChk
    FBChk -- yes --> Fallback["Fall back to 5-param fit<br/>(RuntimeWarning on first hit)"]
    FBChk -- no --> Done
    Fallback --> Done([a_n, b_n, errors in dict])
    PostFit --> Done
```

*Figure 5 — Harmonic-fit modes. `'in_loop'` is the most aggressive
variant and produces the cleanest RMS estimate, at about twice the
cost of the default post-hoc path in isoster 1.7.0 and roughly
ten times since 1.8.0, whose default fit is much faster.*

## 7. LSB outskirt strategies

Two independent features address geometry drift in the
low-surface-brightness outskirts. They can be used together:
the **outer regularization** is a *soft* step damping that runs
in every iteration of every outward ring and shrinks each
geometry step according to how well that ring's own data can
measure the parameter; the **automatic LSB lock** is a *hard*
one-way switch that, when triggered, freezes geometry for the
remainder of outward growth.

```{mermaid}
flowchart TD
    Outward([Outward growth iteration]) --> OR{"use_outer_center<br/>_regularization?"}
    OR -- yes --> Ramp["Per iteration, per parameter p:<br/>σ_p = 1σ uncertainty of p on this ring<br/>(from the noise of the harmonic amplitudes)<br/>s = σ_p / tolerance_p<br/>step × 1 / (1 + strength · s²)"]
    Ramp --> AL
    OR -- no --> AL
    AL{"lsb_auto_lock?"}
    AL -- yes --> Detect["Each new outward iso:<br/>trigger if grad_r_error &gt; lsb_auto_lock_maxgerr<br/>OR grad ≥ 0 OR stop_code = −1"]
    Detect --> Streak{"debounce streak<br/>≥ lsb_auto_lock_debounce?"}
    Streak -- "no (clean iso resets)" --> Free[Continue free fit]
    Streak -- yes --> Commit["Commit lock to isophote<br/>immediately BEFORE the streak<br/>(known clean anchor)"]
    Commit --> Locked["Locked clone:<br/>fix_center = fix_pa = fix_eps = True<br/>integrator = lsb_auto_lock_integrator (median)<br/>continue outward growth"]
    AL -- no --> Free
    Free --> Next([next sma step])
    Locked --> Next
```

*Figure 6 — LSB outskirt strategies. The two mechanisms are
independent and can be combined: soft damping before the lock,
hard freeze after it.*

### Soft regularization details

- The 1-sigma uncertainty of a parameter on a ring is the
  step-per-amplitude factor of the method (it contains
  1 / gradient) times the 1-sigma error of the geometry harmonic
  amplitudes. With a variance map that error comes from the exact
  covariance of the harmonic fit; without one, from the scatter of
  the ring about its harmonic model.
- The tolerances (`outer_reg_tolerance`) default to 0.05 of the
  semi-major axis for the center, 0.05 for the ellipticity and
  0.1 rad for the position angle. A ring that measures a parameter
  much better than its tolerance moves freely; a ring lost in the
  noise stays near the previous ring.
- Uncertainty and tolerance have the same units, so the fit does
  not change when the image is multiplied by a constant.
- The damping is applied in the geometry-update equations (after
  the harmonic fit, before the `clip_max_*` caps), on outward
  rings only. It is skipped under `simultaneous_harmonics=True`.
- The tolerance is set per parameter (`"center"`, `"eps"`, `"pa"`).
  A smaller tolerance damps that parameter more; a tolerance of
  `float("inf")` leaves it free.
- There is no reference geometry and no onset radius by default
  (`outer_reg_sma_onset=None`). The pull toward an inner reference
  of 1.2.x (`outer_reg_mode="solver"`) was removed in 1.3.0.
- It is a tool against noise. A center drift caused by bright
  neighbours is reported by the data with high confidence and is
  not damped; use a mask, `fix_center` or the lock for that. See
  [Outer regularization](../08-outer-regularization.md).

### Hard auto-lock details

- The detector reads `grad`, `grad_error`, and `grad_r_error` from
  each outward isophote, so `debug=True` is required and is
  silently turned on with a `UserWarning` if the caller left it
  off.
- `lsb_auto_lock_maxgerr` defaults to `0.3`, strictly more
  sensitive than `maxgerr=0.5`, so the lock commits *before* a
  gradient failure would have.
- The lock anchor is the isophote *immediately before* the trigger
  streak, not the trigger isophote itself, whose geometry may
  already have drifted.
- The transition is one-way per fit. Inward growth and the central
  pixel are unaffected.
- Auto-lock conflicts with `fix_center`, `fix_pa`, or `fix_eps` at
  validation time. With `template` mode, the feature is silently
  inactive and a warning is emitted.

:::{admonition} Default behaviour
:class: note

Both features are *disabled* by default. Existing fits are
byte-identical unless the user explicitly opts in. The soft
feature is still under validation on a broader range of
surveys; it is a tool against noise in deep imaging, not against
contamination.
:::

## 8. Stop codes

| Code | Meaning | Trigger | Action |
|---|---|---|---|
| **0** | Success | Converged: `|max_amp| < conver · scale · effective_rms` with `i ≥ minit` (or stable geometry with `geometry_convergence=True`) | Keep |
| **1** | Too many flagged samples | `actual_points < total_points · (1 − fflag)` | Inspect mask / clipping; treat with caution |
| **2** | Max-iter fallback | Reached `maxit` without convergence; best-so-far geometry returned | Keep with caution |
| **3** | Too few points | Fewer than 6 valid samples, or a singular harmonic solve (1.6.0) | Discard this radius |
| **−1** | Gradient failure | Outward-only two-strike rule: gradient checks fail twice, or `grad = 0` | Treat as boundary / failure |

In regular-mode growth, codes `0`, `1`, and `2` are considered
acceptable for continued propagation (constant
`ACCEPTABLE_STOP_CODES`). Codes `3` and `−1` are unacceptable: the
failed isophote's geometry is not propagated to the next SMA step
(in the default strict mode), but growth continues to the
configured radius limit (`max(minsma, 0.5)` inward, `maxsma`
outward) — a stop code never terminates a growth loop early.

## 9. References

- Jedrzejewski, R. I. 1987, *MNRAS*, 226, 747 — original
  Fourier-harmonic ellipse-fit algorithm; the basis of all later
  Ellipse-family implementations.
- Ciambur, B. C. 2015, *ApJ*, 810, 120 — IRAF `Isofit` / `Cmodel`;
  introduces the eccentric-anomaly sampling that ISOSTER's
  `use_eccentric_anomaly` mode reproduces. arXiv:1507.02691.
- Stone, C. J., Arora, N., Courteau, S., & Cuillandre, J.-C. 2021,
  *MNRAS*, 508, 1870 — `AutoProf`; modern Python pipeline with
  ML-style fit stabilization, the most directly comparable tool to
  ISOSTER. arXiv:2106.13809.

---

*Source files referenced in this walkthrough: `isoster/driver.py`,
`isoster/fitting.py`, `isoster/ring_loop.py`, `isoster/sampling.py`, `isoster/config.py`.
See [the algorithmic foundation](../technical/1.1-algorithmic-foundation.md)
in the technical chapter for the prose discussion this page
summarizes visually.*
