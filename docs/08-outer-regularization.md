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

Measured consequences:

- **Mock image.** On an exponential mock, multiplying the image by 1000
  moved the fitted centre by 0.20 px with the feature on. With the
  feature off the largest change of any geometry value was 4e-14.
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
  On mocks with a known answer the pull made the ellipticity errors 1.4
  to 3.6 times those of the free fit, in every zone and every variant
  tried ([section 6.2](#62-mocks-with-a-known-answer)).
- **A penalty in the choice of the recorded iteration.** Among the
  iterations of a ring, the fit recorded the one that scored best, and
  the score included the squared distance from the same inner
  reference. This is the same pull by another route, and it added a
  quantity in px² or rad² to a quantity in flux units. With it, the
  ellipticity errors in the faint zone were 1.21 times the free fit's;
  without it, 0.80.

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
3 to 30 without an onset.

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

All numbers in this section come from the design study of 2026-12-01
(`docs/specs/2026-12-01-scale-free-regularization.md`).

:::{admonition} Status of the numbers (2026-12-04)
:class: note

The pre-drafting review of 2026-12-03 checked these numbers. The mock
tables were run on the experiment commit `31f5f82`, not on a release, and
the SGA-2020 fractions with the 1.3.0 harmonics (1.4.0 changed how
harmonics are normalized). The rescaling test (6.1) re-runs on 1.5.3 with
a largest change of 5.0e-14. The legacy-rule value 0.203 in 6.1 and the
nine-galaxy HSC table in 6.5 have no kept printout, and the HSC script
(`hsc9.py`) uses switches that no longer exist, so neither can be
reproduced; treat them as recorded, not reproducible. All of them are to
be re-measured on 1.6.0 before the paper uses them.
:::

In the tables,
"noise sN" is the rule of this page at strength N with the default
tolerances and no onset; "legacy default" is the 1.2.4 rule at its
defaults.

### 6.1 The fit does not change when the image is rescaled

Exponential mock, image multiplied by 0.001 and by 1000; largest
change of any geometry value against the unscaled fit:

| rule | largest geometry change |
|---|---|
| legacy (1.2.4) | 0.203 |
| noise (1.3.0) | below 1e-13 with or without a variance map |

The central regularization had the same flaw (image × 0.001 changed
the ellipticity by 0.17) and received the same cure.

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
| noise s3 | bright | 0.90 | 0.94 | 0.98 | 0.91 |
| noise s3 | faint | 0.73 | 0.62 | 0.56 | 0.90 |
| noise s3 | noise (23 galaxies) | 0.66 | 0.45 | 0.67 | 0.82 |
| noise s10 | bright | 0.82 | 0.92 | 0.95 | 0.88 |
| noise s10 | faint | 0.48 | 0.43 | 0.39 | 0.86 |
| noise s10 | noise | 0.47 | 0.40 | 0.44 | 1.04 |
| automatic LSB lock | faint | 0.99 | 1.00 | 1.00 | 1.00 |
| legacy default | bright | 0.08 | 1.05 | 0.99 | 1.05 |
| legacy default | faint | 0.01 | 0.74 | 0.45 | 0.92 |
| legacy default | noise | 0.01 | 1.23 | 1.08 | 1.04 |

The components of these mocks share one centre, so any rule that
freezes the centre wins the centre column trivially. The legacy
default's 0.01 to 0.08 there is that effect and not a merit.

At the default strength the errors of the ellipticity and position
angle in the faint zone fall to about 0.6 of the free fit's, and the
bright zone is slightly better as well.

**The removed parts, on the same mocks:**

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

### 6.3 Comparison with a rule that ignores the noise

The "radius" rule is the natural alternative: normalize the harmonic
amplitude by semi-major axis × gradient and the centre offset by the
semi-major axis. It is also independent of the flux units
(largest change below 1e-13 in the test of section 6.1, with or
without a variance map), but it does not look at the noise.

S4G disk mocks, 100 galaxies, "wide" depth. The bright zone is shown at
the original noise, where a regularization must do no harm. The faint
zone is shown with the noise multiplied by 5.

| setting | bright: eps | bright: PA | bright: intensity | faint: eps | faint: PA | faint: intensity |
|---|---:|---:|---:|---:|---:|---:|
| noise s3 | 1.00 | 1.00 | 0.99 | 0.61 | 0.56 | 0.86 |
| noise s10 | 1.00 | 1.00 | 0.96 | 0.42 | 0.52 | 0.83 |
| noise s30 | 1.00 | 1.00 | 0.94 | 0.39 | 0.48 | 0.83 |
| noise s100 | 1.02 | 1.03 | 0.94 | 0.38 | 0.42 | 0.83 |
| radius s0.5, no ramp | 1.59 | 2.02 | 1.15 | 0.94 | 0.49 | 1.01 |
| radius s2, no ramp | 3.87 | 4.88 | 1.96 | 0.63 | 0.88 | 0.82 |
| radius s2, onset 50 px | 1.31 | 1.49 | 0.99 | 0.49 | 0.48 | 0.84 |

The radius rule damages the bright zone (ellipticity errors 1.3 to 3.9
times the free fit's) whenever it is strong enough to help the faint
zone, even with an onset radius. The noise rule leaves the bright zone
at 1.00 from strength 3 to 30.

### 6.4 Real galaxies: SGA-2020

200 galaxies of batch 01 of the SGA-2020 benchmark (Legacy Survey
images with variance maps). Two kinds of measure:

- *Residual, win / loss.* The residual is the mean of
  |data − model| / noise in a radial zone, with the model image built
  from the fitted rings. The table gives the percentage of galaxies on
  which the setting's residual is better / worse than the free fit's.
  A difference counts only when it exceeds what two fits that should
  agree already show (the "null" row; thresholds inner 4.3 %,
  mid 3.2 %, outer 0.8 %).
- *Outer wander.* The median over galaxies of the largest change of
  the centre, the ellipticity and the position angle in the outer
  rings.

| setting | inner win / loss | mid win / loss | outer win / loss | centre (px) | eps | PA (deg) |
|---|---|---|---|---:|---:|---:|
| free fit | - | - | - | 6.47 | 0.082 | 9.11 |
| null (lazy gradient off; should agree with the free fit) | 4.5 / 2.0 | 5.5 / 2.0 | 3.0 / 2.5 | 5.68 | 0.087 | 8.55 |
| legacy default | 0.0 / 98.0 | 0.5 / 87.5 | 1.5 / 23.5 | 0.00 | 0.000 | 0.00 |
| **noise s3 (default)** | 1.0 / 3.0 | 1.5 / 3.0 | 3.0 / 3.5 | 4.67 | 0.059 | 6.17 |
| noise s10 | 0.5 / 6.5 | 2.0 / 5.5 | 2.5 / 5.0 | 3.48 | 0.048 | 3.80 |
| noise s30 | 3.0 / 15.5 | 2.0 / 14.0 | 3.0 / 5.0 | 1.99 | 0.034 | 2.67 |
| noise s10, onset 50 px | 1.5 / 2.0 | 1.5 / 5.0 | 1.5 / 4.0 | 3.59 | 0.048 | 4.34 |
| radius s2, onset 50 px | 4.5 / 44.5 | 0.5 / 27.0 | 2.5 / 3.5 | 3.97 | 0.055 | 3.20 |
| automatic LSB lock | 0.0 / 0.0 | 0.5 / 0.0 | 0.5 / 2.0 | 4.95 | 0.071 | 7.42 |

The rows for strength 3 and 10 were measured with the released 1.3.0
code (2026-12-01). The other rows come from the experiment code of the
design study, which gave 1.0 / 2.0 (inner) at strength 3 and
1.0 / 6.5, 2.0 / 5.5, 2.5 / 4.0 with wander 3.46 px, 0.047, 3.80 deg at
strength 10: the cleaned-up code differs from the experiment code on a
few galaxies.

Strength 3 changes the residual about as little as the null row does
(its inner-zone loss is 3.0 % against 2.0 % for the null) and
cuts the outer wander by about a third. That is why it is the default.
Strength 10 roughly halves the wander at a small cost in the residual.
Strength 30 costs more (inner-zone loss on 15.5 % of galaxies).

### 6.5 Real galaxies: nine HSC edge cases

No printout of this table was kept and its script no longer runs (see
the status note at the top of section 6).

Nine HSC images with bright neighbours, haloes and blends (the galaxy
loaders of `examples/run_cross_galaxy_outer_reg_sweep.py`). The first
three columns are medians over the nine: the largest centre offset of
any ring beyond 10 px from the first such ring, and the largest
ring-to-ring step of the position angle and of the ellipticity. The last
column is the total over the nine galaxies of ring-to-ring steps within
10 % of the per-iteration step cap (`clip_max_pa`, `clip_max_eps`).

| setting | drift (px) | PA step (deg) | eps step | capped steps (PA, eps) |
|---|---:|---:|---:|---|
| free fit | 19.18 | 5.79 | 0.074 | 2, 5 |
| legacy default | 0.13 | 2.81 | 0.021 | 0, 0 |
| noise s3 | 18.78 | 4.52 | 0.047 | 0, 1 |
| noise s10 | 8.88 | 3.44 | 0.035 | 0, 0 |
| automatic LSB lock | 14.18 | 5.79 | 0.054 | 0, 5 |

The new rule smooths the ellipticity and position-angle profiles. It
does **not** stop the centre drift at the default strength. This is the
main limitation and is discussed next.

## 7. Limitations

**Centre drift caused by contamination is not handled.** On the HSC
edge cases the 1.2.4 rule froze the centre (drift 0.13 px). The new
rule leaves most of the drift at strength 3 (18.78 px against 19.18 px
for the free fit). The reason is that this drift is driven by bright
neighbours and their haloes, and the data report it with high
confidence. A rule scaled by the noise treats a confident measurement
as real. The regularization is for noise. For contamination use one of:

- a better mask of the neighbours;
- `fix_center=True` when the centre is known;
- `lsb_auto_lock=True`, which freezes the geometry once the gradient
  becomes unreliable.

A mixed rule that damps `eps` and `pa` and pulls only the centre toward
an inner reference was tried. It gave an HSC drift of 20.43 px at
strength 3 and 6.09 px at strength 10, with an SGA inner-zone loss on
5.0 % and 10.0 % of galaxies. It was not adopted.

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
made the ellipticity errors worse than the free fit's (1.19 in the
faint zone, 1.26 in the noise zone). Strengths 3 to 30 did not. Stay
within 3 to 30.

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
`run_outer_reg_damping_asteris.py`) were rerun under 1.3.0 on
2026-12-01. They report the scatter (median absolute deviation) of
`eps` and `pa` over the last 20 rings, which measures smoothness, not
correctness:

| galaxy | arm | `eps` scatter | `pa` scatter (rad) |
|---|---|---:|---:|
| PGC 006669 (g, r, z) | free fit | 0.157 | 0.702 |
| PGC 006669 | default (all three damped) | 0.196 | 0.139 |
| Asteris 37484563299062823 (g, r, i, z, y) | free fit | 0.123 | 0.172 |
| Asteris 37484563299062823 | default (all three damped) | 0.115 | 0.134 |

The position angle is steadier in both; the ellipticity is steadier in
one and less steady in the other. Two galaxies do not validate the
default for multi-band work. On the Asteris galaxy the damped fit took
1.04 times as long as the undamped one
(`benchmarks/multiband/bench_outer_reg_damping_asteris.py`, median of
three runs).

**It slows wander; it does not remove it.** At the default strength the
outer wander on SGA-2020 falls by about a third, not to zero. If you
need one fixed geometry in the outskirts, fix it or use the lock.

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

It fits an exponential mock at three flux scales with the feature off
and on. With 1.3.0 every line reports changes of order 1e-14.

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

The free fit always runs. The script reads the round-2 mock images from
an external disk (the path is at the top of the script), so it runs
only where those images are available.

The rows for the legacy, radius and pull rules cannot be reproduced
with 1.3.0: the switches they need exist only at commit `31f5f82`. The
arm files, result tables and the HSC harness of the study are
in `outputs/benchmark_outer_regularization/experiment_2026_12_01/`
(not tracked). The SGA-2020 harness is tracked in the `sga_isoster`
repository as `scripts/onetime/_qa_scale_free_regularization.py`, with
the two arms of the released code next to it.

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
