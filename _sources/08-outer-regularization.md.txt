# Outer Regularization: Noise-Scaled Step Damping

This page is the full reference for the outer regularization
(`use_outer_center_regularization`). It describes the rule used since
version 1.3.0. The rule of 1.2.x and earlier was replaced; see
[section 2](#2-the-flaw-of-the-rule-used-up-to-124) for why and
[section 9](#9-migrating-from-12x) for what to change in an old
configuration.

In one sentence: on every outward ring, each change of the centre, the
ellipticity and the position angle is shrunk by an amount that depends
on how well that ring's own data can measure the parameter. A bright
ring moves freely. A ring lost in the noise stays close to the ring
before it.

The feature is off by default. Fits that do not switch it on are
unchanged.

## 1. Motivation: geometry that wanders in the faint outskirts

An isophote fit adjusts the ellipse of each ring (centre `x0, y0`,
ellipticity `eps`, position angle `pa`) until the first and second
harmonics of the intensity around the ring vanish. Each harmonic
amplitude is turned into a geometry step by dividing by the radial
intensity gradient.

In the faint outskirts both ingredients fail together. The harmonic
amplitudes are mostly noise, and the gradient is small, so a noise
fluctuation is turned into a large step. The result is a geometry
profile that wanders: the centre drifts by many pixels, and the
ellipticity and position angle jump from ring to ring by amounts no
real galaxy shows. The fit already has two guards (a step reduction
when the gradient itself is noisy, and a hard cap on each step,
`clip_max_shift`, `clip_max_pa`, `clip_max_eps`), but neither asks the
key question: *can this ring measure this parameter at all?*

The outer regularization asks that question directly, for each
parameter and each ring.

Two other tools address the same region in a different way and are
often the better choice (see [section 7](#7-limitations)):

- `fix_center`, `fix_eps`, `fix_pa` hold a parameter fixed for the
  whole fit.
- `lsb_auto_lock` (the automatic LSB lock, `docs/07-lsb-features.md`)
  freezes the whole geometry once the gradient becomes unreliable.

The outer regularization never freezes anything. It only slows the
geometry down where the data are weak.

## 2. The flaw of the rule used up to 1.2.4

Up to 1.2.4 each step was multiplied by `1 - alpha` with

```
alpha = lambda * w * c^2 / (1 + lambda * w * c^2)
```

where `c` is the factor that turns a harmonic amplitude into a geometry
step. That factor is proportional to 1 / gradient, in the flux units of
the image. The product `lambda * w * c^2` therefore carried units of
1 / flux². The same `outer_reg_strength` damped harder on an image
stored in small flux units than on the same image stored in large ones.

Measured consequences (design study of 2026-12-01, run at experiment
commit `31f5f82`, where the 1.2.4 rule was kept behind a switch; see
the status note at the top of [section 6](#6-evidence)):

- **Mock image.** On an exponential mock, multiplying the image by 1000
  moved the fitted centre by 0.20 px with the feature on. With the
  feature off the fit does not move: the largest change of any
  geometry value is 5.7e-14 on 1.7.0 ([section 6.1](#61-the-fit-does-not-change-when-the-image-is-rescaled)).
- **Real data.** On SGA-2020 galaxies (Legacy Survey images, in
  nanomaggies) the default setting froze the geometry far inside the
  onset radius. The model image built from the regularized fit matched
  the data worse than the free fit's in the inner zone on 98 % of 200
  galaxies.

Two further parts of the old design had problems of their own:

- **A pull toward a fixed inner reference** (`outer_reg_mode="solver"`).
  The fit built one reference geometry from the inner rings and pulled
  every outer ring toward it. Real galaxies change ellipticity and
  position angle with radius, and one fixed reference contradicts that.
  On mocks with a known answer the pull made the ellipticity errors of
  the faint zone 1.7 to 3.6 times those of the free fit, and in no zone
  and no variant tried were they smaller than the free fit's
  (experiment commit `31f5f82`;
  [section 6.2](#62-mocks-with-a-known-answer)).
- **A penalty in the choice of the recorded iteration.** Among the
  iterations of a ring, the fit recorded the one that scored best, and
  the score included the squared distance from the same inner
  reference. This is the same pull by another route, and it added a
  quantity in px² or rad² to a quantity in flux units. With it, the
  ellipticity errors in the faint zone were 1.21 times the free fit's;
  without it, 0.80 (both at experiment commit `31f5f82`).

All three were removed in 1.3.0. What remains is a step damping that
compares two numbers in the same units.

## 3. The rule

On every iteration of an outward ring (the first ring at `sma0` and all
rings beyond it), for each free parameter $p$ (centre, `eps`, `pa`):

$$
\sigma_p = |c_p| \, \sigma_{\rm amp}
$$

$$
s_p = \frac{\sigma_p}{\tau_p}
$$

$$
\alpha_p = \frac{\lambda \, s_p^2}{1 + \lambda \, s_p^2}
$$

$$
\Delta p = (1 - \alpha_p) \, \Delta p_{\rm free}
= \frac{\Delta p_{\rm free}}{1 + \lambda \, s_p^2}
$$

The symbols:

| symbol | meaning | units |
|---|---|---|
| $\sigma_{\rm amp}$ | 1-sigma error of a geometry harmonic amplitude on this ring: the square root of the mean of the four variances of the first- and second-harmonic amplitudes | image flux |
| $c_p$ | the factor that turns a harmonic amplitude into a step of parameter $p$ (it contains 1 / gradient) | px / flux for the centre, 1 / flux for `eps`, rad / flux for `pa` |
| $\sigma_p$ | 1-sigma uncertainty of parameter $p$ on this ring | px, dimensionless, rad |
| $\tau_p$ | tolerance of parameter $p$ (`outer_reg_tolerance`): the change the data must be able to detect before the ring moves freely. For the centre it is a fraction of the semi-major axis, multiplied by the semi-major axis. An infinite tolerance gives $s_p = 0$ and leaves the parameter undamped | px, dimensionless, rad |
| $s_p$ | uncertainty in units of the tolerance | none |
| $\lambda$ | `outer_reg_strength`, optionally multiplied by a ramp in radius ([section 4](#4-why-noise-scaling-replaces-the-onset-radius)) | none |
| $\Delta p_{\rm free}$ | the step the fit would take without the feature | px, dimensionless, rad |

The step factors $c_p$ are the standard ones of the method, with $g$ the
radial intensity gradient and $a$ the semi-major axis:

| parameter | $c_p$ |
|---|---|
| centre, along the minor axis | $(1 - \epsilon) / g$ |
| centre, along the major axis | $1 / g$ |
| ellipticity | $2 (1 - \epsilon) / (a \, g)$ |
| position angle | $2 (1 - \epsilon) / \left(a \, g \, [(1 - \epsilon)^2 - 1]\right)$ |

**Where the amplitude noise comes from.** With a variance map (weighted
fit) $\sigma_{\rm amp}$ is read from the exact covariance matrix of the
harmonic fit. Without one (ordinary least squares) it is the same
matrix scaled by the scatter of the ring about its fitted harmonic
model.

**Why the fit no longer depends on the flux units.** Multiply the image
by a constant $k$. The amplitude noise grows by $k$ and the gradient
grows by $k$, so $c_p$ shrinks by $k$ and $\sigma_p$ does not change.
The tolerance has no flux units. Every quantity in $\alpha_p$ is a
ratio of two numbers in the same units.

**How to read the numbers.** The step is multiplied by
$1 / (1 + \lambda s_p^2)$:

| $s_p$ (uncertainty / tolerance) | step factor, strength 3 | step factor, strength 10 |
|---:|---:|---:|
| 0.1 | 0.97 | 0.91 |
| 0.3 | 0.79 | 0.53 |
| 1 | 0.25 | 0.09 |
| 3 | 0.04 | 0.01 |

A ring that measures a parameter ten times better than the tolerance is
almost untouched. A ring whose uncertainty equals the tolerance has
that step cut to a quarter at the default strength. The transition
follows the noise of the data, ring by ring and parameter by parameter.

**Order of operations.** The damping acts on the step after the usual
`geometry_damping` factor and the reduction for a noisy gradient, and
before the hard caps (`clip_max_*`). It acts on outward rings only;
inward rings are never damped. Both ways of updating the geometry
(`geometry_update_mode="largest"` and `"simultaneous"`) use it.

**How a damped ring ends.** A damped ring often does not bring its
harmonic amplitudes under the usual convergence threshold, because it
is not allowed to chase them. Switching the feature on therefore also
switches on `geometry_convergence=True`: a ring is accepted once its
geometry has stopped changing. A `UserWarning` says so when
`geometry_convergence` was left at `False`; set it to `True` yourself
to silence the warning.

## 4. Why noise scaling replaces the onset radius

The old rule needed a radius at which to switch on
(`outer_reg_sma_onset`, default 50 px), because nothing else protected
the bright inner rings. That radius was in pixels and was tuned on one
survey. It sat inside the body of a typical nearby galaxy.

In the new rule the noise does this job. A bright ring has a small
$\sigma_p$, so $s_p \ll 1$ and the step is free at any radius. No
radius has to be chosen, and the default is
`outer_reg_sma_onset = None`.

The measurements support this. A rule that is independent of the flux
units but blind to the noise (the "radius" rule of
[section 6.3](#63-comparison-with-a-rule-that-ignores-the-noise))
cannot tell a bright ring from a faint one. A strength that helps its
faint zone damages its bright zone unless a fixed onset radius protects
it. The noise rule does no harm in the bright zone at any strength from
3 to 30 without an onset (its ellipticity and position-angle errors stay
within 1.00 to 1.01 of the free fit's on the S4G mocks).

The onset is still available as an option. When
`outer_reg_sma_onset` is set, the strength is multiplied by

$$
\frac{1}{1 + \exp\left(-(a - a_{\rm onset}) / a_{\rm width}\right)}
$$

with $a_{\rm width}$ = `outer_reg_sma_width` (default
0.4 × onset). Use it only when you want the inner rings to be exactly
those of the free fit.

## 5. Configuration

| field | default | meaning |
|---|---|---|
| `use_outer_center_regularization` | `False` | Switch the feature on. The name is historical; the centre, `eps` and `pa` are all damped. |
| `outer_reg_strength` | `3.0` | $\lambda$ in [section 3](#3-the-rule). `10` is the stronger setting. `0` damps nothing. |
| `outer_reg_tolerance` | `{"center": 0.05, "eps": 0.05, "pa": 0.1}` | $\tau_p$: `center` as a fraction of the semi-major axis, `eps` dimensionless, `pa` in radians. All three keys are required and must be positive. A smaller value damps that parameter more; `float("inf")` (`.inf` in YAML) leaves it undamped. |
| `outer_reg_sma_onset` | `None` | Optional radius (pixels) of a ramp on the strength. `None` means no ramp. |
| `outer_reg_sma_width` | `None` | Width (pixels) of that ramp; `None` means 0.4 × onset. Used only when the onset is set. |

The multi-band configuration (`IsosterConfigMB`) has the same fields
with the same defaults.

**Result.** The top-level result gains one key,
`result["use_outer_center_regularization"] = True`. No per-ring column
is added.

**Warnings issued when the configuration is built:**

- `outer_reg_sma_onset < sma0`: the ramp is already past its midpoint
  on the first ring;
- `simultaneous_harmonics=True`: the damping is skipped
  ([section 7](#7-limitations));
- `geometry_convergence=False`: it is switched on (section 3).

**How it combines with other options:**

- *Automatic LSB lock* (`lsb_auto_lock`). The two can be used together.
  The regularization smooths the rings before the lock fires; after the
  lock the geometry is fixed and there is nothing left to damp.
- *Central regularization* (`use_central_regularization`). It acts on
  the innermost rings and fades within a few pixels; the two do not
  meet. It was put on the same noise scale in 1.3.0
  (`docs/02-configuration-reference.md`, section 9).
- *Forced photometry* (`template=`). The geometry is prescribed, so the
  feature is ignored, with a `UserWarning`.
- *Eccentric-anomaly sampling* (`use_eccentric_anomaly`). No
  interaction.

## 6. Evidence

The design study of 2026-12-01
(`docs/specs/2026-12-01-scale-free-regularization.md`) chose the rule.
Every number of the rule of this page was measured again on isoster 1.7.0
on 2026-12-05; the record, with the commands and the old values next to
the new ones, is
`docs/publication/reference/2026-12-05-outer-regularization-1-7-0.md`.

:::{admonition} Status of the numbers (2026-12-05)
:class: note

Rows and values without a label were measured on isoster 1.7.0 (package
code at git `7f72433`). Rows and values labelled `31f5f82` describe the
rules removed in 1.3.0 (the 1.2.4 rule, the pull toward an inner
reference, the penalty in the choice of the recorded iteration, the
"radius" rule and the centre anchor); they are kept as the design study
recorded them on 2026-12-01. They cannot be re-run on 1.7.0, because the
switches that select those rules exist only at the experiment commit
`31f5f82`. Each of them was measured against the free fit of that commit,
and the free fit has changed since (1.4.0 to 1.7.0), so compare them with
the 1.7.0 rows only roughly. The old values of the rescaling test
(section 6.1) and the old HSC values (sections 6.5 and 7) have no kept
printout; the old mock and SGA-2020 values are re-printed in the record
from the kept result tables of the study.
:::

In the tables,
"noise sN" is the rule of this page at strength N with the default
tolerances and no onset; "legacy default" is the 1.2.4 rule at its
defaults.

### 6.1 The fit does not change when the image is rescaled

Exponential mock, image multiplied by 0.001 and by 1000; largest
change of any geometry value against the unscaled fit
(`benchmarks/outer_regularization/flux_scale_dependence.py`):

| rule | largest geometry change |
|---|---|
| legacy (1.2.4), `31f5f82` | 0.203 |
| feature off, 1.7.0 | 5.7e-14 |
| noise, 1.7.0, no variance map | 5.7e-14 |
| noise, 1.7.0, with a variance map | 8.5e-14 |

On the unscaled image the noise rule moves the centre of this fit by up
to 0.00616 px from the free fit (0.00868 px with the variance map), so
the test is not empty: the regularization acts, and it acts the same way
at every flux scale. The changes left are rounding.

The central regularization had the same flaw (image × 0.001 changed
the ellipticity by 0.17, `31f5f82`) and received the same cure. At its
defaults it does not change the fit of this mock at all; the test that
shows the cure is `tests/unit/test_regularization_scale_free.py`, which
uses a noisier mock and a strong penalty and passes on 1.7.0.

### 6.2 Mocks with a known answer

For each mock galaxy the noiseless image is fitted freely, and that fit
is taken as the truth. The noisy image is then fitted freely and with
each setting. Each entry is the median over galaxies of

(rms error of the setting) / (rms error of the free fit on the same
noisy image),

so a value below 1 is an improvement and a value above 1 is damage.
Rings are grouped by the true intensity in units of the pixel noise:
*bright* ≥ 1, *faint* 0.1 to 1, *noise* < 0.1.

**Huang2013 mocks, 93 galaxies, "wide" depth with the pixel noise
multiplied by 5:**

| setting | zone | centre | eps | PA | intensity |
|---|---|---:|---:|---:|---:|
| noise s3 | bright | 0.90 | 0.94 | 1.00 | 0.93 |
| noise s3 | faint | 0.68 | 0.64 | 0.56 | 0.85 |
| noise s3 | noise (23 galaxies) | 0.76 | 0.58 | 0.37 | 1.07 |
| noise s10 | bright | 0.79 | 0.90 | 0.99 | 0.87 |
| noise s10 | faint | 0.52 | 0.48 | 0.43 | 0.90 |
| noise s10 | noise | 0.44 | 0.56 | 0.54 | 1.28 |
| automatic LSB lock | faint | 0.96 | 1.00 | 1.00 | 1.01 |
| legacy default, `31f5f82` | bright | 0.08 | 1.05 | 0.99 | 1.05 |
| legacy default, `31f5f82` | faint | 0.01 | 0.74 | 0.45 | 0.92 |
| legacy default, `31f5f82` | noise | 0.01 | 1.23 | 1.08 | 1.04 |

The components of these mocks share one centre, so any rule that
freezes the centre wins the centre column trivially. The legacy
default's 0.01 to 0.08 there is that effect and not a merit.

At the default strength the errors of the ellipticity and position
angle in the faint zone fall to about 0.6 of the free fit's (0.64 and
0.56), and the bright zone is no worse (0.90 to 1.00). In the noise
zone the intensity error grows: 1.07 times the free fit's at strength
3 and 1.28 at strength 10.

**The removed parts, on the same mocks (all at `31f5f82`):**

| setting | zone | centre | eps | PA | intensity |
|---|---|---:|---:|---:|---:|
| pull to inner reference, s3 | bright | 0.31 | 3.40 | 1.29 | 2.80 |
| pull to inner reference, s3 | faint | 0.17 | 3.61 | 1.53 | 1.60 |
| pull to inner reference, s0.3 | faint | 0.84 | 1.74 | 1.19 | 1.21 |
| noise s1 with the iteration-choice penalty, onset 50 px | bright | 0.84 | 1.05 | 1.00 | 1.19 |
| noise s1 with the iteration-choice penalty, onset 50 px | faint | 0.58 | 1.21 | 1.02 | 1.06 |
| noise s1 without it, no ramp | faint | 0.90 | 0.80 | 0.63 | 0.92 |

The pull damages the ellipticity and the intensity profile at every
strength tried. The penalty in the choice of the recorded iteration
turns a gain in the faint-zone ellipticity (0.80) into a loss (1.21).
The last row is the rule of this page at strength 1; on 1.7.0 it gives
0.84, 0.78, 0.70 and 0.98 in the faint zone.

### 6.3 Comparison with a rule that ignores the noise

The "radius" rule is the natural alternative: normalize the harmonic
amplitude by semi-major axis × gradient and the centre offset by the
semi-major axis. It is also independent of the flux units
(largest change below 1e-13 in the test of section 6.1, with or
without a variance map, `31f5f82`), but it does not look at the noise.

S4G disk mocks, 100 galaxies, "wide" depth. The bright zone is shown at
the original noise, where a regularization must do no harm. The faint
zone is shown with the noise multiplied by 5.

| setting | bright: eps | bright: PA | bright: intensity | faint: eps | faint: PA | faint: intensity |
|---|---:|---:|---:|---:|---:|---:|
| noise s3 | 1.00 | 1.00 | 1.00 | 0.46 | 0.62 | 0.82 |
| noise s10 | 1.00 | 1.00 | 0.95 | 0.50 | 0.51 | 0.90 |
| noise s30 | 1.01 | 1.00 | 1.01 | 0.31 | 0.45 | 0.80 |
| noise s100 | 1.05 | 1.06 | 1.07 | 0.28 | 0.34 | 0.88 |
| radius s0.5, no ramp, `31f5f82` | 1.59 | 2.02 | 1.15 | 0.94 | 0.49 | 1.01 |
| radius s2, no ramp, `31f5f82` | 3.87 | 4.88 | 1.96 | 0.63 | 0.88 | 0.82 |
| radius s2, onset 50 px, `31f5f82` | 1.31 | 1.49 | 0.99 | 0.49 | 0.48 | 0.84 |

The radius rule damaged the bright zone (ellipticity errors 1.3 to 3.9
times the free fit's) whenever it was strong enough to help the faint
zone, even with an onset radius. The noise rule leaves the bright zone
within 1.00 to 1.01 of the free fit in ellipticity and position angle
from strength 3 to 30; at strength 100 the bright zone loses a little
(1.05 to 1.07).

### 6.4 Real galaxies: SGA-2020

200 galaxies of batch 01 of the SGA-2020 benchmark (Legacy Survey
images with variance maps). Two kinds of measure:

- *Residual, win / loss.* The residual is the mean of
  |data − model| / noise in a radial zone, with the model image built
  from the fitted rings. The table gives the percentage of galaxies on
  which the setting's residual is better / worse than the free fit's.
  A difference counts only when it exceeds what two fits that should
  agree already show (the "null" row). The thresholds (inner 4.3 %,
  mid 3.2 %, outer 0.8 %) are fixed inputs of the script, taken from the
  null comparison of the SGA-2020 campaign analysis of 2026-11-30; they
  were not measured again here. The SGA-2020 re-fit on 1.7.0 measured
  them as 1.8 / 1.4 / 0.7 %, so the win / loss columns are not directly
  comparable with the tables of that re-fit.
- *Outer wander.* The median over galaxies of the largest change of
  the centre, the ellipticity and the position angle in the outer
  rings.

| setting | inner win / loss | mid win / loss | outer win / loss | centre (px) | eps | PA (deg) |
|---|---|---|---|---:|---:|---:|
| free fit | - | - | - | 5.76 | 0.083 | 9.33 |
| null (lazy gradient off; should agree with the free fit) | 1.5 / 1.5 | 0.5 / 0.5 | 3.0 / 2.0 | 5.53 | 0.079 | 8.12 |
| **noise s3 (default)** | 0.0 / 2.5 | 1.5 / 2.0 | 2.0 / 2.5 | 4.66 | 0.056 | 5.67 |
| noise s10 | 1.5 / 4.5 | 0.5 / 3.0 | 1.0 / 4.0 | 3.35 | 0.046 | 3.80 |
| noise s30 | 1.5 / 13.5 | 1.5 / 13.5 | 1.0 / 7.0 | 1.97 | 0.035 | 2.87 |
| noise s10, onset 50 px | 0.0 / 1.5 | 1.5 / 2.0 | 1.0 / 5.5 | 3.49 | 0.047 | 4.70 |
| automatic LSB lock | 0.0 / 0.0 | 0.0 / 0.0 | 0.5 / 2.0 | 4.62 | 0.066 | 7.05 |
| legacy default, `31f5f82` | 0.0 / 98.0 | 0.5 / 87.5 | 1.5 / 23.5 | 0.00 | 0.000 | 0.00 |
| radius s2, onset 50 px, `31f5f82` | 4.5 / 44.5 | 0.5 / 27.0 | 2.5 / 3.5 | 3.97 | 0.055 | 3.20 |

The two rows labelled `31f5f82` were compared with the free fit of that
commit (wander 6.47 px, 0.082, 9.11 deg).

Strength 3 changes the residual about as little as the null row does
(its inner-zone loss is 2.5 % against 1.5 % for the null). It cuts the
outer wander of the ellipticity and the position angle by about a third
or more (0.056 against 0.083, 5.67 against 9.33 deg) and that of the
centre by about a fifth (4.66 against 5.76 px). That is why it is the
default. Strength 10 roughly halves the wander (3.35 px, 0.046,
3.80 deg) at a small cost in the residual (inner-zone loss on 4.5 % of
galaxies). Strength 30 costs more (inner-zone loss on 13.5 % of
galaxies).

### 6.5 Real galaxies: nine HSC edge cases

Nine HSC images with bright neighbours, haloes and blends: six mock
edge cases and three real cluster centrals, each fitted with its
variance map and mask (`benchmarks/outer_regularization/hsc_edge_cases.py`,
which takes the galaxies, loaders and fit settings of
`examples/run_cross_galaxy_outer_reg_sweep.py`). All columns use the
rings from 10 px outward. The first three are medians over the nine:
the centre drift (the largest x offset and the largest y offset from
the ring at 10 px, added in quadrature), and the largest ring-to-ring
change of the position angle and of the ellipticity. The last column is
the total over the nine galaxies of ring-to-ring changes of at least
90 % of the per-iteration step cap (`clip_max_pa`, `clip_max_eps`).

| setting | drift (px) | PA step (deg) | eps step | capped steps (PA, eps) |
|---|---:|---:|---:|---|
| free fit | 17.82 | 8.80 | 0.073 | 2, 5 |
| noise s3 | 15.55 | 4.70 | 0.046 | 0, 0 |
| noise s10 | 7.89 | 3.91 | 0.037 | 0, 0 |
| automatic LSB lock | 14.06 | 4.54 | 0.043 | 0, 3 |
| free fit, `31f5f82` | 19.18 | 5.79 | 0.074 | 2, 5 |
| legacy default, `31f5f82` | 0.13 | 2.81 | 0.021 | 0, 0 |

The new rule smooths the ellipticity and position-angle profiles: at
strength 3 the median largest step falls from 8.80 to 4.70 deg in
position angle and from 0.073 to 0.046 in ellipticity, and no
ring-to-ring change comes within 10 % of the cap. It does **not** stop
the centre drift at the default strength: the median drift falls only
from 17.82 to 15.55 px, and on six of the nine galaxies the drift is
larger than the free fit's. At
strength 10 the median drift is 7.89 px, larger than the free fit's on
three of the nine (the three real cluster centrals). This is the main
limitation and is discussed next.

## 7. Limitations

**Centre drift caused by contamination is not handled.** On the HSC
edge cases the 1.2.4 rule froze the centre (drift 0.13 px, `31f5f82`).
The new rule leaves most of the drift at strength 3 (median 15.55 px
against 17.82 px for the free fit, and more drift than the free fit on
six of the nine galaxies). The reason is that this drift is driven by
bright neighbours and their haloes, and the data report it with high
confidence. A rule scaled by the noise treats a confident measurement
as real. The regularization is for noise. For contamination use one of:

- a better mask of the neighbours;
- `fix_center=True` when the centre is known;
- `lsb_auto_lock=True`, which freezes the geometry once the gradient
  becomes unreliable.

A mixed rule that damps `eps` and `pa` and pulls only the centre toward
an inner reference was tried at experiment commit `31f5f82`. It gave an
HSC drift of 20.43 px at strength 3 and 6.09 px at strength 10 (no
printout kept), with an SGA inner-zone loss on 5.0 % and 10.0 % of
galaxies. It was not adopted.

**Without a variance map, the noise estimate includes model misfit.**
In an unweighted fit $\sigma_{\rm amp}$ comes from the scatter of the
ring about its fitted harmonic model. That scatter contains everything
the model does not describe: real structure such as spiral arms, and
the misfit of an ellipse that starts far from the right shape. Such a
ring looks noisier than it is, so the first steps of a badly started
ring are damped. With a variance map the noise comes from the map and
this does not happen. A good starting geometry also avoids it.

**Very large strengths overshoot at very low signal-to-noise.** On the
Huang2013 mocks with the pixel noise multiplied by 20, strength 100
made the ellipticity errors worse than the free fit's (1.16 in the
faint zone, 1.53 in the noise zone), and strength 30 made them a little
worse in the noise zone (1.09). Strengths 3 and 10 did not (at most
1.00). At this noise level every strength from 3 to 100 made the
faint-zone intensity error a little worse (1.04 at strength 3, 1.10 at
10, 1.07 at 30, 1.19 at 100). Stay within 3 to 30, and nearer 3 to 10
when the outskirts are this faint.

**Skipped when the harmonics are fitted jointly with the geometry.**
The damping is not connected to the joint fit of the higher harmonics.
With `simultaneous_harmonics=True` (single-band) or
`multiband_higher_harmonics="simultaneous_in_loop"` (multi-band) the
feature is skipped for the whole fit. The single-band configuration
warns about it.

**The multi-band fit has only been run on two galaxies.** The joint
multi-band fit uses the same rule, and the flux-unit tests cover it, but
there is no multi-band sample with a known answer. The two demonstration
scripts (`benchmarks/multiband/run_outer_reg_damping_pgc.py` and
`run_outer_reg_damping_asteris.py`) were rerun on 1.7.0 on 2026-12-05.
Their damped arm uses the default tolerances (all three parameters
damped) but strength 2 and an onset radius (40 px for PGC 006669, 80 px
for the Asteris galaxy), not the defaults. They report the scatter
(median absolute deviation) of `eps` and `pa` over the last 20 rings,
which measures smoothness, not correctness:

| galaxy | arm | `eps` scatter | `pa` scatter (rad) |
|---|---|---:|---:|
| PGC 006669 (g, r, z) | free fit | 0.157 | 0.181 |
| PGC 006669 | all three damped, strength 2, onset 40 px | 0.194 | 0.102 |
| Asteris 37484563299062823 (g, r, i, z, y) | free fit | 0.000 | 0.129 |
| Asteris 37484563299062823 | all three damped, strength 2, onset 80 px | 0.007 | 0.128 |

The position angle is steadier on PGC 006669 and unchanged on the
Asteris galaxy; the ellipticity is less steady on both. The measure is
weak: 4 to 7 of the last 20 rings of each fit failed (stop code -1) and
carry the geometry of an earlier ring, so the scatter says more about
where the outer rings fail than about the damping; the free fit of the
Asteris galaxy has a scatter of 0.000 because 11 of its last 20 rings
repeat one ellipticity. Two galaxies do not validate the
rule for multi-band work. On the Asteris galaxy the damped fit took
1.04 times as long as the undamped one under 1.3.0 on 2026-12-01
(`benchmarks/multiband/bench_outer_reg_damping_asteris.py`, median of
three runs; not timed again).

**It costs run time (1.8.0).** A default fit runs the whole iteration
loop of a ring in one compiled call. With this option the outward rings
keep the slower Python loop.

**It slows wander; it does not remove it.** At the default strength the
outer wander on SGA-2020 falls by a fifth (centre) to two fifths
(position angle), not to zero. If you need one fixed geometry in the
outskirts, fix it or use the lock.

## 8. Usage

**Default.** One switch:

```python
from isoster import fit_image
from isoster.config import IsosterConfig

config = IsosterConfig(
    x0=x0, y0=y0, sma0=10.0, eps=0.2, pa=0.5,
    use_outer_center_regularization=True,
    geometry_convergence=True,  # switched on anyway; stating it avoids the warning
)
result = fit_image(image, mask=mask, config=config, variance_map=variance)
```

**Stronger.** When the outskirts still wander and a small cost in the
inner residual is acceptable (section 6.4):

```python
config = IsosterConfig(
    x0=x0, y0=y0, sma0=10.0, eps=0.2, pa=0.5,
    use_outer_center_regularization=True,
    outer_reg_strength=10.0,
    geometry_convergence=True,
)
```

**Leaving one parameter free**, for example the position angle of a
galaxy with a real outer twist:

```python
config = IsosterConfig(
    x0=x0, y0=y0, sma0=10.0, eps=0.2, pa=0.5,
    use_outer_center_regularization=True,
    outer_reg_tolerance={"center": 0.05, "eps": 0.05, "pa": float("inf")},
    geometry_convergence=True,
)
```

An infinite tolerance means no change of that parameter is ever
"too small to measure", so its steps are never shrunk. The other two
keys keep their default values here.

**Changing a tolerance.** A smaller tolerance damps that parameter
earlier (at higher signal-to-noise); a larger one damps it later. All
three keys must be given:

```python
config = IsosterConfig(
    x0=x0, y0=y0, sma0=10.0, eps=0.2, pa=0.5,
    use_outer_center_regularization=True,
    outer_reg_tolerance={"center": 0.05, "eps": 0.03, "pa": 0.1},
    geometry_convergence=True,
)
```

**Optional onset**, to keep the rings inside a chosen radius exactly as
in the free fit:

```python
config = IsosterConfig(
    x0=x0, y0=y0, sma0=10.0, eps=0.2, pa=0.5,
    use_outer_center_regularization=True,
    outer_reg_strength=10.0,
    outer_reg_sma_onset=50.0,   # pixels
    geometry_convergence=True,
)
```

**Together with the automatic LSB lock**, when both noise and
contamination are present:

```python
config = IsosterConfig(
    x0=x0, y0=y0, sma0=10.0, eps=0.2, pa=0.5,
    use_outer_center_regularization=True,
    geometry_convergence=True,
    lsb_auto_lock=True,
    debug=True,                 # the lock needs the gradient diagnostics
)
```

A variance map is recommended whenever one exists (section 7).

## 9. Migrating from 1.2.x

| 1.2.x | 1.3.0 | what to do |
|---|---|---|
| `outer_reg_mode` (`"damping"` or `"solver"`) | removed | Delete it. Passing it raises an error that says "removed in 1.3.0". |
| `outer_reg_ref_sma_factor` | removed | Delete it. Same error. |
| result keys `outer_reg_x0_ref`, `outer_reg_y0_ref`, `outer_reg_eps_ref`, `outer_reg_pa_ref` | removed | There is no inner reference any more. Remove code that reads them. |
| `outer_reg_strength` default `2.0` | default `3.0`, new meaning | An old value does not carry over. Start from the default. |
| `outer_reg_sma_onset` default `50.0` | default `None` | Drop it unless you want the ramp. |
| `outer_reg_weights` (single-band default `{1, 1, 1}`, multi-band default `{1, 0, 0}`) | removed | Delete it. Passing it raises an error that says "removed in 1.3.0". All three parameters are damped by default, in single-band and multi-band. See the note below the table for the equivalent tolerance. |
| no tolerance | `outer_reg_tolerance` | Keep the default to start. |

**Replacing `outer_reg_weights`.** The weights were removed because
under the 1.3.0 rule they would duplicate the tolerances: only the
combination strength × weight / tolerance² would enter the rule. A weight $w$ on a
parameter with tolerance $\tau$ is the same as a tolerance
$\tau / \sqrt{w}$ with no weight:

- weight `1`: keep the tolerance;
- weight `0` (parameter left undamped): set that tolerance to
  `float("inf")` (`.inf` in a YAML file);
- weight above 1 (damp that parameter more): lower the tolerance;
- weight between 0 and 1 (damp it less): raise the tolerance.

This equivalence is about the form of the 1.3.0 rule only. The
strength itself changed meaning in 1.3.0, so a 1.2.x configuration
does not carry over number for number in any case.

If you used `outer_reg_mode="solver"` to hold the outer rings to the
inner shape, use `fix_center` / `fix_eps` / `fix_pa`, the automatic LSB
lock, or forced photometry on a template geometry.

If you relied on the old default to keep the centre from drifting
toward a neighbour, see the first limitation in section 7.

Result files written by 1.2.x can still be read: the FITS reader keeps
only the configuration fields it knows.

The central regularization kept its options. Its penalty is now
multiplied by the ring's amplitude noise, so its results change for
fits that use it (it is off by default).

## 10. How to reproduce

The flux-unit test needs nothing but the package and takes a few
seconds:

```bash
uv run python benchmarks/outer_regularization/flux_scale_dependence.py
```

It fits an exponential mock at three flux scales with the feature off,
on, and on with a variance map. On 1.7.0 every scaled fit differs from
the unscaled one by at most 8.5e-14.

The comparison against a known answer:

```bash
uv run python benchmarks/outer_regularization/mock_truth.py ARMS.json OUT.csv \
    --sample huang2013 --depth wide --noise-boost 5
```

`ARMS.json` maps a name to configuration overrides, for example

```json
{
  "noise_s3": {"use_outer_center_regularization": true},
  "noise_s10": {"use_outer_center_regularization": true, "outer_reg_strength": 10.0}
}
```

The arms of sections 6.2, 6.3 and 7 are in
`benchmarks/outer_regularization/mock_arms_current_rule.json`; section
6.3 uses `--sample s4g --n 100` (noise unchanged, then `--noise-boost 5`),
and the last limitation `--noise-boost 20`. The free fit always runs. The
script reads the round-2 mock images from an external disk (the path is
at the top of the script), so it runs only where those images are
available.

The HSC edge cases (section 6.5) take a few seconds:

```bash
uv run python benchmarks/outer_regularization/hsc_edge_cases.py
```

The SGA-2020 harness is tracked in the `sga_isoster` repository as
`scripts/onetime/_qa_scale_free_regularization.py`; the arms of section
6.4 are in `benchmarks/outer_regularization/sga_arms_current_rule.json`
of this repository. The exact commands of the 1.7.0 runs are in the
record named at the top of section 6.

The rows for the legacy, radius and pull rules, the iteration-choice
penalty and the centre anchor cannot be reproduced on 1.7.0: the
switches they need exist only at commit `31f5f82`. The arm files,
result tables and harnesses of the study are in
`outputs/benchmark_outer_regularization/experiment_2026_12_01/` (not
tracked).

## 11. Where the code lives

| what | where |
|---|---|
| configuration fields and warnings | `isoster/config.py`, `isoster/multiband/config_mb.py` |
| shrink fraction $\alpha_p$ | `isoster/_shared.py`, `_tikhonov_alpha` (the name is historical) |
| amplitude noise and the damped steps | `isoster/fitting.py`, `fit_isophote`; `isoster/multiband/fitting_mb.py` |
| tests | `tests/unit/test_regularization_scale_free.py`, `tests/integration/test_outer_center_regularization.py` |

## References

- Jedrzejewski, R. I. 1987, MNRAS, 226, 747 (the isophote-fitting
  method).
- Ciambur, B. C. 2015, ApJ, 810, 120 (joint fit of the higher
  harmonics).
