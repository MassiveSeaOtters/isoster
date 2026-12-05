# Why isophote fitting fails on flat (edge-on) galaxies, and how to make it stable

Date: 2026-12-04. Code studied: a frozen copy of isoster 1.6.0.dev41, whose fitting
code is identical to 1.5.3, at
`/private/tmp/claude-501/-Users-shuang-Library-CloudStorage-Dropbox-work-project-otters-isoster/ff4d24be-f572-4bfe-9f2e-7646df9aed4b/scratchpad/res_edge_on`.
Comparison code: photutils 2.3.0. Every number in sections 1–10 was printed by a script
in `outputs/research_edge_on/` (not tracked; "this folder" below); the log that holds it
is named in brackets, for example [exp02]. Line numbers refer to the unmodified 1.5.3
files `isoster/fitting.py` and `isoster/driver.py`. The frozen copy lived in a session
scratch folder; it is 1.5.3 plus `outputs/research_edge_on/prototype_changes.diff`.

Sections 1–10 are the study on 1.5.3, unchanged except for file paths and four values in
sections 3.5 and 6 corrected to what the logs print (2026-12-04; listed in
`2026-12-04-prepaper-fixes-evidence.md`, "The edge-on study"). The section
"On 1.6.0 (branch prepaper-fixes)" after the terms records what 1.6.0 adopted and the
numbers measured again on the branch.

Terms used throughout:

- **first ring**: the first isophote, fitted at `sma0` (10 px by default). Every
  other ring starts from the geometry of its neighbour, so if the first ring fails,
  the whole fit fails ("FIRST-ISOPHOTE FAILURE").
- **gradient**: dI/da, the change of the ring's mean intensity with semi-major axis
  a, measured from the current ring and a ring at a(1 + astep), astep = 0.1.
- **relative gradient error**: the uncertainty of that gradient divided by its size.
  When it exceeds `maxgerr` = 0.5 twice, or the gradient is not negative, the fit
  stops with **stop code −1**.
- **q = b/a = 1 − ε**: the axis ratio. **ln q** is its logarithm.
- **polar angle φ** and **eccentric anomaly E**: two ways to place samples on an
  ellipse. A point is (a cos E, b sin E) in the ellipse's own frame; φ is the ordinary
  angle of that point seen from the centre. isoster samples uniformly in φ by default.
- **additive** change: runs only after today's procedure has already failed, so every
  fit that works today is unchanged, bit for bit. **altering** change: changes every
  fit.

## On 1.6.0 (branch prepaper-fixes), 2026-12-04

Scripts and logs: `outputs/benchmark_prepaper_fixes/u5/` (not tracked); every number in
this section is printed in the log named after it. **Before** is the branch at commit
`1fdb31c` (1.6.0 with work units U1–U4, without the rescue), run from a copy; **after**
adds the rescue and the thin-ring flag (U5). Each log's first line names the code it
imported.

### What 1.6.0 took from the study

| study item | on 1.6.0 |
|---|---|
| B8, clip both gradient rings the same way (section 8, altering 1) | adopted in U3a |
| default centre at ((w − 1)/2, (h − 1)/2) (altering 3) | adopted in U3b |
| A2, moment rescue (additive 1) | added, single-band and multi-band |
| flag rings with sma(1 − ε) < 1 px (additive 3) | added: `minor_axis_below_one_pixel` on every row |
| B9, gradient error from the pixel noise (altering 2) | declined: it changes every fit made without a variance map |
| eccentric-anomaly sampling for thin rings (altering 4) | recommended for edge-ons in the user guide; not the default |
| major- and minor-axis cuts (section 7) | described in the user guide as a complement; not added |
| A4b, `min_minor_axis` | not added |

The rescue as built (`isoster/_shared.py`: `_second_moment_shape`,
`_first_isophote_moment_rescue`) differs from the prototype in these ways:

- circle samples that fall outside the image are dropped (the prototype moved them to
  the edge pixel);
- the region is 8-connected (the prototype's was 4-connected), so a disk thinner than a
  pixel at 45° stays one region;
- masked and non-finite pixels connect the region instead of cutting it (the prototype
  found no region when the centre pixel was masked), and a masked pixel counts in the
  moments where its point reflection about the centre is in the region, which restores
  a masked tip or side of the galaxy. The unit test for that fails without the
  reflection (`breakage.log`, breakage 3);
- the attempt at 2·sma0 is skipped beyond `maxsma`;
- it runs only when `max_retry_first_isophote > 0`, records each attempt in
  `first_isophote_retry_log` with `method="second_moments"`, sets
  `first_isophote_moment_rescue` and emits a `FIRST_ISOPHOTE_MOMENT_RESCUE` warning;
- multi-band takes the moments from the reference band and refits the joint ring
  (section 9: multi-band was checked, not prototyped).

### Synthetic suite, single band (`suite_summary_flat.log`, `suite_summary_normal.log`)

The exp08 cases (288 flat, 240 normal) with the same seeds; variants default, W
(variance map), D (default centre) and EA (eccentric anomaly). Good fit as in section
6.2. References are noise-free fits from the truth with the after code; 16 bulge+disk
references needed the rescue themselves (`suite_references_flat.log`).

| flat, 288 | failures before → after | good before → after |
|---|---|---|
| default | 208 → 0 | 77 → 284 |
| W | 0 → 0 | 284 → 284 |
| D | 208 → 0 | 77 → 284 |
| EA | 211 → 0 | 51 → 241 |

- Before, the default failures by ε (9, 37, 42, 44, 40, 36) are the study's B8 row
  exactly (`outputs/research_edge_on/summary_suite_flat.txt`): U3a is B8. W has no
  failure, as the study's B8 + W row.
- D equals default: the 1.6.0 default centre is the mocks' true centre.
- Every fit that worked before is identical ring for ring after (default 80 of 80, W
  288 of 288, EA 77 of 77), and no fit fails that did not fail before.
- One rescued default fit is not good: bulge+disk, ε 0.9, PA 0.3, no PSF, S/N 200
  (|Δε| 0.161). With EA, 21 of 211 rescued fits are not good, all bulge+disk at
  ε ≥ 0.8 (|Δε| 0.114–0.297): the references are φ fits, which E sampling of a
  non-elliptical isophote is not expected to match (section 7).
- Over good fits, default after: median |Δε| 0.0027, median |ΔPA| 0.15°.
- Normal galaxies: no failures in any variant; 240 of 240 identical ring for ring in
  each.

### Synthetic suite, two bands (`suite_summary_flat_mb.log`, `suite_summary_normal_mb.log`)

`multiband_suite.py`: band g is the exp08 image, band r is twice the noise-free image
plus independent noise of 2σ; reference band g; true centre.

| flat, 288 | failures before → after | good before → after |
|---|---|---|
| default | 165 → 0 | 120 → 285 |
| W (variance maps) | 0 → 0 | 286 → 286 |

All 165 rescued fits are good; the 123 flat fits that worked before and all 240 normal
fits are identical ring for ring.

### The reviewer's probe (`reviewer_probe.log`)

Section 6.5's cases. Single band, default: before, first-isophote failures at true ε
0.7, 0.8, 0.85 and 0.9; after, all rescued, outer ε 0.700, 0.800, 0.853 and 0.922 (with
a variance map 0.700, 0.800, 0.853, 0.923). Two bands, default and with the true centre:
before, failures at 0.8 and 0.9; after, rescued, 0.800 and 0.922.

### Real galaxies (`real_edge_on_{before,after}.log`, `sga_flat_{before,after}.log`, `real_compare.log`)

Eight edge-on disks (exp10 cutouts; median ε and PA at 0.3–0.7 a25 against the
catalogue):

| run | failures before → after | median \|ε − catalogue\| after (n) |
|---|---|---|
| default | 4 → 0 | 0.096 (8) |
| constant variance map | 0 → 0 | 0.096 (8) |
| catalogue start | 1 → 0 | 0.095 (8) |
| EA | 5 → 0 | 0.025 (8) |
| EA, variance map | 0 → 0 | 0.027 (8) |

The 20 flattest SGA-2020 galaxies (exp09 set): failures default 3 → 0, sma0 = 30
1 → 0, pipeline variance map 1 → 0, catalogue start 2 → 1. The remaining failure is
PGC018729 started from the catalogue shape, which the study already noted (section 8,
user side); both rescue attempts fail as well (`sga_flat_after.json`, five retry-log
entries), while the default start fits it.

All 30 edge-on fits and 73 SGA fits that ran before are identical after. Flagged as
`minor_axis_below_one_pixel`: 646 of 2283 edge-on rings, none beyond sma 6.21 px; 873
of 3879 SGA rings, none beyond sma 2.39 px.

### Thin rings (`thin_ring_bias.log`)

Exp11 part 1 on 1.6.0 (exponential disks fitted from the truth): the same biases as
section 7, −0.210 to −0.258 below a minor axis of 0.5 px and −0.014 to −0.042 at
0.5–1 px with φ sampling. Rings the flag marks are biased by a median −0.159 to −0.174
(φ); the unflagged rings by at most 0.014.

### Regression harness (`outputs/benchmark_prepaper_fixes/after_u5/compare_stdout.log`)

`run_fit_sets.py` and `compare.py` against `after_u4`: 8 sets, identical inputs; every
ring identical except for the added column `minor_axis_below_one_pixel`, with one
exception. `sb_mock` case `n4_eps0.5__mask_half` (Sérsic n 4, ε 0.5, PA 1.2, right half
of the image masked) failed at the first isophote on 1.5.3 and after U4 and is now
rescued: 54 usable rings, median ε 0.477, median PA 1.209 (`u5/harness_rescued_case.log`).
Its central-pixel row moved by 6e-5 px with it.

## 1. Short answer

1. **The fit does not walk to the wrong answer; it is stopped before it gets
   anywhere.** With the default start (ε 0.2, PA 0), the first ring of a galaxy with
   ε ≥ 0.7 ends with stop code −1 after **two iterations**. With that one test switched
   off, the same update walks to the true shape (0.694 for true 0.7, 0.792 for 0.8)
   [exp03].
2. **The test measures how wrong the trial ellipse is, not how noisy the image is.**
   isoster (like photutils) estimates the gradient error from the scatter of the
   ring's own samples. On a trial ellipse that is much rounder than the galaxy, the
   samples cross bright disk and faint sky, and that scatter is geometry, not noise:
   47.69 counts on an image whose pixel noise is 0.5 [exp01]. To first order the test
   passes only if a "shape distance" between trial and true ellipse is below
   2·maxgerr·astep·√N = 0.8 (N = 64 samples), which means
   |ln(q_start/q_true)| ≲ 0.8 and a PA error ≲ 0.8 q/(1 − q²) radians. This basin does
   not grow with S/N, and its PA width shrinks in proportion to q (Figure 1).
3. **A second, independent fault appears at ε ≥ 0.9.** The current ring is sigma
   clipped but the comparison ring is not. On a round trial ring over a thin disk,
   clipping removes the two bright disk crossings, so the gradient comes out
   **positive** (+1.766 instead of −3.394 at true ε 0.9) [exp04]. That stops the fit
   even when the gradient error is computed from noise.
4. **The cheapest safe fix is a moment-based rescue.** It is additive. When today's
   retries fail, it estimates ε and PA from the second moments of the bright region
   around the centre and refits. On 288 synthetic flat galaxies, first-ring failures
   fall from 217 to 0 and good fits rise from 66 to 277. On 8 real edge-on disks
   failures fall from 4 to 0, and on 20 flat SGA galaxies from 3 to 0. Normal galaxies
   are unchanged: 240 of 240 fits are identical [exp08, exp10, exp09].
5. **The principled fix is altering.** It computes the gradient error from the pixel
   noise, estimated from the image when no variance map is given, and clips both rings
   the same way. On the synthetic set it gives 0 failures and 283 good fits, and on
   the real sets 0 of 8 and 0 of 20 failures. Every fit changes slightly, but accuracy
   on normal galaxies does not get worse [exp08, exp17].
6. **Not the cause of the failure:** pixel reuse, the ε/PA parameterisation, polar-
   angle sampling, the PSF and boxy shapes. Each of them does matter for *accuracy* on
   edge-ons, though. On real edge-on disks, sampling in E instead of φ moves the median
   |ε − catalogue| from 0.097 to 0.025 [exp18]. That is the largest accuracy effect
   found here (section 7).

## 2. What happens on the first ring

`fit_isophote` (fitting.py:1321) repeats the following steps:

- Sample the ring (64 samples minimum, uniform in φ). Sigma-clip them once at 3σ
  (fitting.py:1560–1571; default `nclip` = 1).
- Fit I(t) = I0 + A1 sin t + B1 cos t + A2 sin 2t + B2 cos 2t.
- Measure the gradient and its error with `compute_gradient` (fitting.py:892).
- Apply the gradient test (fitting.py:1689–1707): if the relative error exceeds
  maxgerr (0.5) or the gradient is ≥ 0, set a flag; if this happens again while the
  flag is set, stop with code −1. The gradient is reused for later iterations ("lazy
  gradient") unless the flag is set or three iterations bring no improvement
  (fitting.py:1658).
- Otherwise correct the one parameter with the largest harmonic (Jedrzejewski 1987):
  - ε: −B2·2(1−ε)/(a·g), clipped to ±0.1 per iteration and capped at 0.95;
  - PA: A2·2(1−ε)/(a·g·((1−ε)²−1)), clipped to ±0.5 rad;
  - centre: from A1 and B1.

  The step is multiplied by `geometry_damping` = 0.7 and by an "SNR damping",
  clip(|g/g_err|/3, 0.1, 1), which uses the same gradient error (fitting.py:1904–1912).

The driver (driver.py) puts the centre at (w/2, h/2) when none is given
(driver.py:501–502). If the first ring fails, it retries with
(sma×0.8, same shape), (sma×1.3, same shape) and (sma×0.6, ε 0.05), and probes nearby
radii (driver.py:21–48, 519–592).

In the gradient error (fitting.py:968, 996, 1004), each ring's mean has variance
σ²/N, where σ is the **raw scatter of the ring's samples** about their mean. With a
variance map, it is instead the propagated pixel variance Σv/N², which is noise only.

## 3. The mechanisms, with evidence

### 3.1 Main cause: the gradient test fires on a mis-shaped trial ring

Mock: the reviewer's Sersic galaxy (n 1.5, r_e 15 px, noise 0.5 = S/N 200 at r_e),
first ring at sma 10.

- **Iteration trace** [exp01], true ε 0.8, start ε 0.2 at the true PA. Iteration 0
  has relative error 1.601 and iteration 1 has 1.299, so the fit stops with code −1.
  The ring's raw scatter is 47.69 counts and its harmonic residual rms 29.25, against
  a pixel noise of 0.5. All the retries also stop after 2 iterations, with relative
  errors 0.955–1.870. Starting from the true ε but PA 0 also fails: 0.842 then 0.709.
  The one step taken there is a PA step of only 3.08°, because the SNR damping uses
  |g/g_err| = 21.36/17.98.
- **Anatomy of the error** [exp02], start (0.2, true PA):

  | true ε | raw relative error | from scatter about the 5-term fit | at the true geometry (raw) |
  |---|---|---|---|
  | 0.6 | 0.461 | 0.1652 | 0.008 |
  | 0.7 | 0.684 | 0.3189 | 0.014 |
  | 0.8 | 1.070 | 0.6541 | 0.032 |
  | 0.9 | 1.946 | 1.5626 | 0.116 |

  - The error computed from pixel noise alone is 0.0851 counts per pixel of radius in
    every case. The raw error is 6.624–8.257, about two orders of magnitude larger.
  - At the true geometry the test passes easily (last column). The test therefore
    measures distance from the truth.
  - Even the scatter about the fitted harmonics stays above 0.5 at ε ≥ 0.8. A thin
    disk crossed by a round ring is not a two-harmonic signal.
- **The update itself works** [exp03, Figure 2]. With the test skipped, the same
  first ring converges: 0.694 (true 0.7) in 13 iterations and 0.792 (true 0.8) in 19.
  It needs many iterations because ε moves at most 0.1 per step. The test allows two
  bad iterations.
- **Basin map** [Figure 1, `make_figures.py`].
  - The map shows the first-iteration relative error over the starting (ε, PA offset),
    with the measured 0.5 contour and the analytic boundary of section 4.5.
  - The reviewer's start lies on the edge of the basin for true ε 0.6 and far outside
    it for 0.8 and 0.9.
  - At ε 0.9 the basin is a narrow strip next to the true ε.

### 3.2 Second cause, at ε ≥ 0.9: clipping only one of the two rings

`compute_gradient` uses the clipped current ring but extracts the comparison ring
fresh, without clipping (fitting.py:976–996). On a round trial ring over a thin disk,
the only bright samples are the few where the ring crosses the disk. Those are exactly
the samples a 3σ clip removes [exp04]:

| true ε, trial (0.2, 0) | clipped | mean of current ring (clipped) | comparison ring | gradient | gradient, neither ring clipped |
|---|---|---|---|---|---|
| 0.9 | 2 of 64 | 19.769 → 14.609 | 16.375 | **+1.766** | −3.394 |
| 0.95 | 2 of 64 | 9.824 → 5.024 | 8.092 | **+3.068** | −1.732 |

- A positive gradient fails the test outright. It also flips the sign of the ε step,
  so the first step goes the wrong way (0.2 → 0.1; Figure 2, black).
- With clipping on and the test skipped, the walk stalls at ε 0.65 and the PA flips
  between 0° and 29° for 50 iterations [exp03].
- Without clipping it reaches 0.894 [exp04].
- With a variance map, which removes cause 3.1, the remaining failures are exactly
  this one [exp13]. Default start, true centre, 6 cases each:

  | galaxy, true ε | nclip 1 | nclip 0 |
  |---|---|---|
  | Sersic, 0.9 | 6 of 6 fail | 0 of 6 |
  | Sersic, 0.95 | 6 of 6 fail | 0 of 6 |
  | disk, 0.9 | 4 of 6 fail | 0 of 6 |
  | disk, 0.95 | 6 of 6 fail | 0 of 6 |

### 3.3 Contributing: the default centre is half a pixel off

- `w/2` is 0.5 px from the centre of a 201-px image, whose middle pixel is 100. On a
  thin ring the minor axis b is about 1 px at sma 10, so 0.5 px is half of b.
- In exp05 isoster was given the true centre. Starting from the true ε at PA 0, it
  then succeeds at ε 0.8, 0.9 and 0.95 (54, 51 and 44 rings) [exp05]. With the default
  centre, the same start fails at 0.8 [exp01].
- In the synthetic suite the default centre adds 3 failures (220 against 217) and
  turns 5 fits that work into failures [exp08].

### 3.4 Contributing: small steps

- The ε clip of 0.1 per iteration means a walk from 0.2 to 0.9 needs at least 7
  iterations. Damping (0.7, times an SNR damping as low as 0.1) makes steps shorter
  still.
- None of this matters for normal galaxies, where the start is inside the basin. For
  flat galaxies it guarantees that the test sees several bad iterations.

### 3.5 Hypotheses that are not the cause of the failure

- **(a) Pixel reuse.**
  - At ε 0.9 and sma 10, 64 φ samples land on 26 distinct nearest pixels; E
    sampling gives 40, and photutils takes 18 samples on 15 pixels. At ε 0.95, φ gives
    17 [exp07].
  - Only 9% of φ samples fall on the outer half of the major axis; for E it is 66%
    [exp07, Figure 3].
  - Reuse does not cause the failure: the fit succeeds from the true geometry at the
    same radius. It does bias rings whose minor axis is below 1 px (section 7).
- **(c) Parameterisation.**
  - The ε step is the first-order form of a step in ln q (section 4.2), so a true
    ln q step changes little near the answer. It does take bigger steps far away: a
    first step from 0.2 to 0.51 [exp03].
  - Used everywhere (B2), it does not fix the failures: 209 against 217 [exp08].
    Inside a rescue it adds nothing over turning clipping off (A4c 58 failures against
    A4b 11).
- **(d) Polar angle against eccentric anomaly.**
  - In φ the first-order step is attenuated by k(q): 0.889 at q 0.5, 0.331 at q 0.1
    and 0.181 at q 0.05 [exp06]. Convergence is therefore slower, but the fixed point
    is the same.
  - E sampling alone (B5) fixes no failure overall: 217 of 288 fail, the default's
    total, though per ellipticity it fails 7 and 39 of 48 at ε 0.6 and 0.7 against the
    default's 9 and 37 [exp08]. It does
    change accuracy (section 7).
- **(e) PSF.**
  - The PSF rounds the inner isophotes. This *helps* the default start: default good
    fits rise from 11 of 72 without PSF to 23 of 72 with a 3-px PSF, at S/N 200
    [exp08].
  - It biases the inner ε, which is real physics rather than a fitting error
    (section 7).
- **(f) Boxy and disky shapes.** They do not cause failures. In the suite, boxy
  galaxies fail at the default as often as pure disks do (7 against 10 good fits of
  72), and every rescue fixes them [exp08]. Their reported ε depends on the sampling
  weights (section 7).
- **(g) Stop criteria.** This is the cause (3.1), together with the clipping
  asymmetry (3.2).

## 4. The mathematics

### 4.1 Ring expansion

- Take a galaxy with elliptical isophotes, I = f(m), where m is the elliptical radius
  in the true frame (q₀, θ₀).
- Sample a trial ring of semi-major axis a at points (a cos E, q a sin E), rotated by
  the trial θ.
- To first order in the offsets, I(E) = f(a) + f′(a)·a·μ(E), where μ(E) = m/a − 1 is
  the fractional mismatch of the elliptical radius around the ring.
- Jedrzejewski (1987) reads the offsets off the first and second harmonics of I and
  divides by the gradient g = f′.

### 4.2 Shape: the ε step is a linearised ln q step

Write the trial axis ratio as q = q₀e^{δη}, with η = ln q. Then

- μ(E) = δη sin²E = δη/2 − (δη/2) cos 2E,
- so B2 = −f′·a·δη/2.
- The Jedrzejewski correction gives Δε = −2B2(1−ε)/(a g) = q·δη.
- Because dε = −q dη, this is exactly the first-order step back in ln q.

So the ε form already *is* the ln q update, linearised. ln q is the natural
coordinate: a 10% error in q gives the same harmonic signal at any q. In exp06, on a
noise-free exponential disk, E sampling recovers 1.00–1.03 of the ln q offset for
|δη| ≤ 0.5, 0.92 at +1.0 and 0.59 at +2.5, whatever q is [exp06].

### 4.3 Position angle: the 1/q amplification

For a PA offset δθ:

- μ(E) = (δθ/2)(q − 1/q) sin 2E,
- so A2 = f′·a·(δθ/2)(q² − 1)/q.

The harmonic signal of a PA error is multiplied by (1 − q²)/q = 2 sinh|ln q|. At
q 0.1 that factor is 9.9, against 1.5 at q 0.5. This is the geometry of ellipse shapes
(a hyperbolic plane in the coordinates ln q and PA): the same angular error is a much
larger change of shape for a thin ellipse. The Jedrzejewski PA step is the exact
first-order inverse.

### 4.4 Centre

A shift δ along the minor axis gives μ ≈ −(δ/b) sin E. Along the major axis it gives
μ ≈ −(δ/a) cos E. A centre error therefore counts in units of the minor axis b, which
is about 1 px for a thin first ring.

### 4.5 The gradient test is a distance test

- Collect the mismatch in one number:

  D = sqrt(δη² + (2 sinh|η|·δθ)² + (2δ_minor/b)² + (2δ_major/a)²).

- The rms of f′aμ(E) around the ring is about |f′|·a·D/(2√2).
- Both rings carry this scatter, so the gradient error is about
  |f′|·D/(2·astep·√N).
- Hence **relative error ≈ D/(2·astep·√N)**. The pixel noise does not enter.
- The test passes when **D < 2·maxgerr·astep·√N**. With N = 64 at sma 10 this is
  0.8.
- Consequences:
  - |ln(q_start/q_true)| < 0.8;
  - PA error < 0.8q/(1 − q²) rad, which is 4.6° at q 0.1 and 22° at q 0.4;
  - minor-axis centre error < 0.4 b.
- On the noise-free exponential disk, the relative error is 0.32–0.33 at |δη| 0.5 and
  0.60–0.66 at 1.0 [exp06]. The boundary therefore sits at |δη| ≈ 0.8, as predicted.
- The reviewer's start (q 0.8) is |δη| = ln(0.8/0.3) = 0.98 from a q 0.3 galaxy, so
  it is outside.
- Raw rel_err follows 0.625|δη| at small offsets and rises above it at large ones
  [exp02].
- The threshold grows as √N. A larger first radius widens the basin a little, but
  sma0 = 30 on SGA galaxies fails as often as sma0 = 10 (3 of 20), on different
  galaxies [exp09].

### 4.6 Sampling in φ instead of E

- With uniform-φ samples, the least-squares harmonic fit sees μ(E(φ)), not μ(E).
- The second Fourier coefficient of sin²E(φ) and of sinE·cosE(φ), relative to the E
  case, is k(q): 0.988 (q 0.8), 0.889 (0.5), 0.710 (0.3), 0.556 (0.2), 0.331 (0.1),
  0.181 (0.05) [exp06].
- First-order steps are multiplied by k(q). The fixed point (all harmonics zero) is
  unchanged for a true ellipse.
- This is why φ sampling converges slowly on thin rings. It is not why the fit stops.

### 4.7 Pixels

- With bilinear interpolation, a ring whose minor axis b is below about 1 px cannot
  resolve the profile across the disk. The samples near the minor axis then average
  disk and sky, and the fit is pulled round.
- The bias is −0.21 to −0.26 in ε for b < 0.5 px and −0.014 to −0.042 for b 0.5–1 px
  [exp11].

## 5. What photutils does

photutils 2.3 uses:

- the same Jedrzejewski correctors, with ε capped at 0.95;
- the same raw-scatter gradient error and maxgerr test;
- no clipping by default (nclip 0);
- at least 10 iterations, doubled on the first ring;
- no damping and no step clip;
- samples along the path in polar angle with step min(1/r, 0.5).

When the first ring fails, it returns an empty list ("No meaningful fit was possible").

On the reviewer's mock with the true centre [exp05]:

- photutils fails for the default start at every ε ≥ 0.7 (no isophotes at all);
- it fails even from the truth at ε 0.95, where isoster gives 47 rings;
- from (true ε, PA 0) it fails at 0.9 and 0.95, where isoster gives 51 and 44.

On real galaxies, photutils from its default start fails on 12 of 20 SGA galaxies and
6 of 8 edge-ons [exp09, exp10]. photutils therefore has the same weakness, in a
slightly worse form. Its undamped steps do not save it, because the test still fires
first.

## 6. Options tested

### 6.1 Test bench [exp08]

- **Flat set**: true ε 0.6–0.95 (six values).
  - Four galaxy kinds: Sersic n 1.5; exponential disk; bulge + disk (bulge ε 0.2);
    boxy disk (c0 = 1).
  - Three PAs (0.3, 1.0, 2.2 rad), PSF FWHM 0 or 3 px, S/N 50 or 200 at r_e: 288
    cases.
- **Normal set**: ε 0.1–0.5 with the same grid: 240 cases.
- Every fit uses the true centre, sma0 10 and maxsma 80.
- **Success** means: no failure; at least 20 usable rings; and, at sma ≥ 20, median
  |ε − ε_ref| < 0.05 and |ΔPA| < 5°.
  - ε_ref is a noise-free fit started from the truth. Where that fails (20 bulge+disk
    cases, whose sma 10 isophote is much rounder than the disk), the reference is the
    noise-free moment-started fit.
- A fit takes 0.027–0.058 s on average, depending on the variant.
- Variant definitions are in `suite_variants.py`. The first-ring fix used in A3–A5
  and B7 is: defer the gradient test for 10 iterations, nclip 0 on the first ring, and
  a ln q step.

### 6.2 Flat galaxies (288 cases)

| variant | kind | first-ring failures | good fits |
|---|---|---|---|
| default | today | 217 | 66 |
| A1 flat grid: retry ε 0.5/0.7/0.85/0.93 × PA in 45° steps | additive | 50 | 226 |
| A2 moment rescue at sma0, then at 2·sma0 | additive | **0** | **277** |
| A3 = A2 with the first-ring fix | additive | 0 | 273 |
| A4 configured start with the first-ring fix | additive | 18 | 263 |
| A4b configured start, test deferred, nclip 0 | additive | 11 | 270 |
| A5 = A3 plus the flat grid | additive | 0 | 273 |
| B1 start every fit from moments | altering | 4 | 271 |
| B2 ln q step everywhere | altering | 209 | 75 |
| B3 gradient error from scatter about the 5-term fit | altering | 128 | 158 |
| B4 defer the test for 7 iterations everywhere | altering | 45 | 227 |
| B5 eccentric-anomaly sampling | altering | 217 | 50 |
| B6 no clipping | altering | 217 | 56 |
| B7 moments plus the first-ring fix, every fit | altering | 0 | 275 |
| B8 clip both rings the same way | altering | 208 | 76 |
| **B9 noise-based gradient error (σ from the image) + B8** | altering | **0** | **283** |
| W variance map (true σ) | user side | 29 | 251 |
| W + nclip 0 | user side | 0 | 251 |
| B8 + W | user side + altering | 0 | 285 |
| D default centre (not the true one) | user side | 220 | 63 |
| D + A3 | additive | 0 | 274 |

Default failures by ε are 9, 37, 42, 44, 43 and 42 of 48 at 0.6, 0.7, 0.8, 0.85, 0.9
and 0.95. At ε 0.6 they occur only at PA 1.0 and 2.2, the starts furthest from the
truth.

Where the variants fall short:

- **A2.** The 11 non-successes are bulge+disk cases at ε ≥ 0.85, where the fit runs
  but misses the reference by more than 0.05.
- **Moment estimate** at sma 10 [exp08b]. Its accuracy depends on the galaxy:
  - single components without PSF: ε within −0.040 to +0.016, PA within 1.08°;
  - single components with the 3-px PSF: median ε offset −0.044 to −0.056;
  - bulge+disk: median −0.125 (no PSF) and −0.223 (PSF), as low as −0.395.

  The moment start only needs to land inside the basin; the fit then corrects it.
- **W + nclip 0.** It fails bulge+disk accuracy (35 of 72 good). Turning clipping off
  everywhere hurts that kind, which is why B8, clipping both rings, is the better
  repair.

Figure 4: `outputs/research_edge_on/fig4_suite_variants.png` (not tracked).

### 6.3 Normal galaxies (240 cases): what each option changes

- Every variant has 0 failures and 240 of 240 good fits, except B4 (239 of 240 good).
- **Additive variants.** A1–A5 and A4a–c are identical to the default on all 240
  cases, and on the 71 flat cases where the default works.
- **Altering variants.** The table gives the largest |Δε| over a galaxy's rings,
  compared with the default, as median / 95th percentile / maximum over the 240
  galaxies. The second column restricts this to sma ≤ 40, which leaves out the
  outermost rings where the stopping point moves. The last column is the median
  |ε − ε_ref| over good fits [summary_suite_normal.txt].

| variant | all rings | sma ≤ 40 | accuracy (default 0.0024) |
|---|---|---|---|
| B1 moment start | 0.00039 / 0.0016 / 0.094 | same | 0.0024 |
| B7 | 0.00045 / 0.0021 / 0.16 | same | 0.0024 |
| B2 ln q | 0.025 / 0.23 / 0.33 | 0.00045 / 0.23 / 0.33 | 0.0024 |
| B5 eccentric anomaly | 0.037 / 0.14 / 0.65 | 0.0071 / 0.11 / 0.65 | 0.0044 |
| B6 nclip 0 | 0.021 / 0.19 / 0.25 | 0.00087 / 0.19 / 0.25 | 0.0023 |
| B8 symmetric clipping | 0.011 / 0.11 / 0.22 | 1.4e-05 / 0.043 / 0.22 | 0.0025 |
| B9 noise error + B8 | 0.014 / 0.096 / 0.23 | 6.3e-05 / 0.059 / 0.23 | 0.0023 |
| W variance map | 0.00032 / 0.11 / 0.25 | 1.4e-05 / 0.068 / 0.25 | 0.0023 |

Two caveats on the B5 row:

- The 0.0044 accuracy for E sampling is measured against a reference fitted in φ.
- On exact ellipses φ and E should agree, so part of that number may come from the
  reference.

### 6.4 Real galaxies

**SGA-2020, 20 flattest galaxies in the local campaign folders** (catalogue ε
0.61–0.69; these folders hold no true edge-ons). Pipeline image, mask and
inverse-variance map [exp09, exp17]:

| run | first-ring failures (of 20) |
|---|---|
| default | 3 (PGC1937359, PGC2367012, PGC047484) |
| sma0 = 30 | 3 (different galaxies) |
| variance map (WLS, weighted least squares) | 1 |
| catalogue start | 2 (including PGC018729, where the default works) |
| A2 moment rescue | **0** |
| B1 moment start | 2 |
| B9 noise error + symmetric clipping | **0** |
| B8 + pipeline variance map | 1 |
| photutils, default start | 12 |
| photutils, catalogue start | 3 |

- Median |ε_outer − catalogue| is 0.038 for both the default and B9, and 0.025 for
  B8 + variance map [exp17].
- PA convention: image-frame PA = (90 + catalogue PA) mod 180.

**Eight real edge-on disks**:

- Selection: SGA-2020 catalogue BA 0.116–0.209 (ε 0.79–0.88).
- Images: Legacy Survey DR9 r-band 512-px cutouts at 0.262″ from the public viewer,
  logged in `cutouts/download_log.txt`.
- Mask: segmentation of other sources.
- σ: from sigma-clipped sky.

[exp10, exp17]:

| run | first-ring failures (of 8) | median \|ε at 0.3–0.7 a25 − catalogue\| |
|---|---|---|
| default | 4 | 0.106 |
| variance map (constant σ) | 0 | 0.096 |
| catalogue start | 1 | 0.091 |
| A2, A3, A5, A4b, B7 | 0 each | 0.097 |
| B1 | 1 | 0.089 |
| B8 alone | 4 | 0.104 |
| B9 | 0 | 0.096 |
| photutils, default start | 6 | 0.065 (2 fits) |
| photutils, catalogue start | 1 | 0.043 |

The noise estimated from pixel differences is 0.78–0.88 of the sky σ on the edge-on
cutouts. That is expected for coadds, whose noise is correlated between neighbouring
pixels. Against the SGA variance maps, the ratio is 0.77–0.93 for 12 galaxies but
0.30–0.34 for 8 [exp17]. I did not resolve this. B9 still worked on all 20.

### 6.5 The reviewer's probe, rerun

The reviewer's cases exactly (default centre, start ε 0.2 / PA 0) [exp15]:

| true ε | default | A2 | A3 |
|---|---|---|---|
| 0.6 | 53 rings, ε 0.599 | same, identical | same, identical |
| 0.7 | FIRST-ISOPHOTE FAILURE | 53 rings, 0.700 | 53 rings, 0.700 |
| 0.8 | failure | 53, 0.800 | 53, 0.800 |
| 0.85 | failure | 53, 0.850 | 53, 0.850 |
| 0.9 | failure | 50, 0.922 | 50, 0.922 |

The ε columns are the median ε at sma ≥ 20.

**Multi-band** [exp12]:

- The default fails at ε 0.8 and 0.9, also with the true centre.
- With variance maps it gives 53 rings at 0.7, 0.8 and 0.9.

The multi-band first ring evidently has the same mechanism; the rescue was not
prototyped there.

## 7. Other findings that matter for edge-ons (accuracy, not failure)

**Sampling weights decide "the" ellipticity of a non-elliptical isophote.**

- Real edge-on isophotes are bulge + thin disk superpositions and are not ellipses.
- Uniform-φ samples crowd onto the minor axis (9% on the outer half of the major axis
  at ε 0.9), so the φ fit is dominated by the rounder inner light.
- Synthetic q 0.2 disks with a boxy/disky term, fitted from the truth [exp11]:

  | shape | φ | E | photutils |
  |---|---|---|---|
  | boxy, c0 = +1 | 0.844 | 0.800 | 0.820 |
  | pure ellipse | 0.799 | 0.800 | 0.798 |
  | disky, c0 = −0.5 | 0.758 | 0.799 | 0.776 |

  For the shaped cases, b4 is −0.013 (φ) against −0.057 (E) for boxy, and +0.027
  against +0.052 for disky. φ dilutes the b4 signal.
- On the 8 real edge-ons [exp18]:

  | run (all with the A2 rescue) | median \|ε − catalogue\| | median (isoster − photutils) |
  |---|---|---|
  | default | 0.097 | −0.031 |
  | nclip 0 | 0.071 | −0.013 |
  | E sampling | **0.025** | +0.035 |
  | photutils | 0.043 | — |

  E sampling raises ε by up to about 0.19 (UGC10738, 0.687 → 0.880).
- Which answer is "right" depends on what one wants the ellipse to describe. For
  thin disks, the E answer tracks the disk's extent along the axes and the catalogue
  shape. The size of this effect should be stated wherever isoster ellipticities of
  edge-ons are used.

**Thin inner rings** [exp11, Figure 3]:

- Rings with minor axis b < 0.5 px are biased round by −0.210 to −0.258 with isoster's
  φ sampling (E: −0.207 to −0.238, but −0.066 at ε 0.95) and by −0.135 to −0.221 with
  photutils. Rings with b 0.5–1 px are biased by −0.014 to −0.042 (isoster).
- E sampling is clean (|bias| ≤ 0.007) for b ≥ 1 px.
- φ sampling at ε 0.9 shows +0.032 and +0.040 at b 1.5–3 px. These rings converge
  (stop code 0) along a slow drift that E does not show (0.940 at sma 21–26, against
  0.899–0.900 with E) [exp11b].
- Holding the geometry fixed inward once b < 2 px (prototype `min_minor_axis`)
  removes the inner bias at ε 0.7–0.9 (about 0.001 left); at ε 0.95, −0.033 remains
  in the b < 0.5 px bin.

**PSF** [exp12]:

- A 3-px PSF makes a noise-free ε 0.9 disk read 0.762, 0.800, 0.837, 0.870 and 0.881
  at sma 5, 10, 20, 40 and 60.
- At ε 0.95 it reads 0.791 to 0.911 over the same radii.
- This is the image, not the fitter; it only means the inner ε of edge-ons is not the
  disk's ε.

**Major- and minor-axis cuts** (prototype `axis_cuts.py`) [exp14]:

- The method averages strips along the fitted PA and reports ε_axes = 1 − r_minor/r_major
  at the isophote's intensity. It needs no iteration and cannot fail.
- On synthetic pure disks it agrees with the isophote ε within 0.02 at sma 40–60.
  At sma 20 without PSF it reads lower: 0.879 against 0.917 at true ε 0.9, and 0.906
  against 0.950 at 0.95.
- On boxy disks it reports the axis ratio: 0.797 at sma 40 against the isophote's
  0.844 for true 0.8.
- On the real edge-ons it sits close to the catalogue. For example, UGC05426 reads
  0.866 and 0.878 against the isophote's 0.788 and 0.802 (catalogue 0.88).
- At the outermost level (0.7 a25) the prototype found no crossing in 5 of 8
  galaxies (reported as nan).
- It is a useful extra output for edge-ons, not a replacement.

## 8. Recommendation, ranked

### Additive: fits that work today stay identical

1. **Moment rescue (A2).** After today's retries fail:
   - estimate (ε, PA) from the second moments of the connected region above the
     intensity found on a circle of radius sma0 (90th percentile), minus the 1/12 px²
     pixel term;
   - refit the first ring from it at sma0, then at 2·sma0;
   - record the attempt in `first_isophote_retry_log`.

   Results:
   - synthetic flat galaxies: 217 → 0 failures, 66 → 277 good;
   - real edge-ons: 4 → 0 failures; SGA: 3 → 0;
   - normal galaxies: 240 of 240 identical.

   The prototype is `_moments_geometry` plus the `rescue` loop in the copy's
   `driver.py`, part of 119 added lines that also carry the other study switches. Do not add
   the first-ring fix (A3) or the grid (A5): they score no better (273).
2. **Fallback if moments are not wanted (A4b).** Retry from the configured start
   with the gradient test deferred for 10 iterations and no clipping on that ring.
   It gives 11 failures and 270 good, also additive.
3. **Flag thin rings.** Add a quality flag when sma(1 − ε) < 1 px. This is additive
   if it is only a flag.

### Altering: for a release that may change results

1. **Clip both rings the same way (B8).** This is a correctness fix: the gradient is
   now a clipped mean minus an unclipped mean. Alone it barely helps (208 failures),
   because 3.1 dominates. It is required for item 2 to work at ε ≥ 0.9.
2. **Compute the gradient error from noise, not from scatter (B9 = this + B8).**
   - Use the variance map when given (today's WLS path already does). Otherwise
     estimate a constant σ from the image, for example 1.4826·MAD of neighbouring-pixel
     differences / √2. In the mocks that came within 1.017–1.045 of the true σ
     [exp16].
   - Results: 0 failures and 283 good fits on synthetic flat galaxies, 0 of 8 and 0 of
     20 on the real sets.
   - On normal galaxies accuracy is unchanged (0.0023 against 0.0024), but every fit
     moves a little: median of the largest |Δε| 0.014, mostly in the outermost rings
     where the stopping point changes.
   - This makes the test do what its name says: stop when the gradient is too noisy
     to steer the fit.
   - Correlated noise makes the estimate low (section 6.4), which would make the test
     slightly too permissive.
3. **Default centre at ((w−1)/2, (h−1)/2).** This is the pixel-centre convention. It
   is a small effect here (3 more failures) but a wrong convention.
4. **Eccentric-anomaly sampling for thin rings** (for example q < 0.3). It fixes no
   failure, but it is the largest accuracy lever on real edge-ons (0.097 → 0.025) and
   on b4. It changes normal fits too much to be a global default (median 0.037).
5. **Not recommended:**
   - ln q step everywhere (B2): 209 failures;
   - nclip 0 everywhere (B6): 217 failures, and it hurts bulge+disk accuracy;
   - scatter about the fitted harmonics as the error (B3): 128;
   - a global test deferral (B4): 45, and it changes 196 of 240 normal fits;
   - a moment start for every fit (B1/B7): A2 gets the same without touching normal
     fits.

### User side: works today, no code change

- Pass a variance map. Synthetic: 29 failures; real edge-ons: 0 of 8; multi-band:
  works at ε 0.8 and 0.9.
- Pass a good centre.
- Pass a starting ε and PA close to the truth (catalogue or moments). This misfires
  when the sma0 isophote is bulge-dominated (UGC08783, PGC018729).

## 9. Limits of this study

- The synthetic set has one noise realisation per case, single-component bulges, no
  dust lanes, no warps and no truncations.
- Success is judged against noise-free reference fits that use the same fitter in φ.
- The "B" variants were prototyped only in the largest-harmonic update mode. The
  simultaneous mode is not patched.
- Multi-band behaviour was checked, not prototyped.
- The 0.30–0.34 noise ratio on 8 SGA galaxies is unexplained.
- Real-galaxy "truth" is the catalogue BA, which itself depends on the method.

## 10. Reproducing

**Environment.** From `outputs/research_edge_on/` (the copy `P` was a session scratch
folder; rebuild it from 1.5.3 and `prototype_changes.diff`):

```bash
P=/private/tmp/claude-501/-Users-shuang-Library-CloudStorage-Dropbox-work-project-otters-isoster/ff4d24be-f572-4bfe-9f2e-7646df9aed4b/scratchpad/res_edge_on
uv run --project $P --extra dev python exp08_suite.py flat      # likewise: normal
uv run --project $P --extra dev python summarize_suite.py flat > summary_suite_flat.txt
uv run --project $P --extra dev python make_figures.py
```

Every `expNN_*.py` runs the same way and writes `expNN_*.log`. `edge_common.py`
asserts that isoster is imported from the copy. SGA data are read through
`SGA_ISOSTER_ROOT` (read-only).

**Modifications to the copy.** The full diff against 1.5.3 is in
`prototype_changes.diff`. Other files are unchanged; `config.py`, `numba_kernels.py`,
`sampling.py` and `_shared.py` were verified identical. All switches default to off,
so with empty `RESEARCH` dicts the copy behaves as 1.5.3.

- `fitting.py`:
  - module globals `ITERATION_TRACE` (per-iteration trace) and `RESEARCH`;
  - `skip_grad_test` and `grad_test_burn_in` (defer the test);
  - `no_snr_damping`;
  - `eps_update = "logq"` with `logq_clip`, `q_min` and `eps_cap` (largest-harmonic
    mode only), and the helper `_research_logq_update`;
  - `grad_err_mode = "residual"` with the helper `_research_residual_var_of_mean`;
  - `clip_gradient_rings` (clip the comparison rings, with or without a variance
    map);
  - an `nclip` override.
- `driver.py`:
  - `RESEARCH` and `_moments_geometry`;
  - `start = "moments"`;
  - `first_ring_fitting` (temporary fitting switches for the standard first-ring
    attempts);
  - `rescue` (a list of attempts with sma factor, ε/PA source and fitting switches,
    logged to `RESEARCH["rescue_log"]`, run before `first_isophote_failure` is set);
  - `min_minor_axis` (hold the geometry inward when b < b_min).

**Files in this folder.**

| file | content |
|---|---|
| `edge_common.py` | mock maker (Sersic, disk, bulge+disk, boxy; PSF; noise) and fit wrapper |
| `exp01`–`exp07` | trace, error anatomy, walk without the test, clipping, photutils, linear response, pixel reuse |
| `exp08_suite.py`, `suite_variants.py`, `summarize_suite.py`, `exp08b_moment_accuracy.py` | synthetic suite; `exp08_suite_*.jsonl`, `summary_suite_*.txt`; moment accuracy |
| `exp09_sga.py`, `sga_load.py` | SGA flattest 20 |
| `exp10_edgeon_real.py`, `cutouts/` | 8 real edge-ons |
| `exp11`, `exp11b`, `exp12` | inner rings and shapes, PSF and multi-band |
| `exp13`, `exp15`, `exp16`, `exp17`, `exp18` | clipping under variance maps, reviewer probe, noise estimate, B9 on real data, φ against E on real data |
| `axis_cuts.py`, `exp14_axis_cuts.py` | axis-cut prototype |
| `make_figures.py`, `fig1`–`fig4` | figures |

Figures (not tracked, in `outputs/research_edge_on/`): `fig1_gradient_test_basin.png`
(Figure 1), `fig2_iteration_paths.png` (Figure 2), `fig3_sampling_and_pixels.png`
(Figure 3), `fig4_suite_variants.png` (Figure 4).

Reference: Jedrzejewski, R. I. 1987, MNRAS 226, 747.
