# Round-2 rescore: log-linear renderer with harmonics, isoster 1.2.1 (2026-10-22)

> Scored with isoster 1.2.1, whose renderer solved pixel radii to 0.1 px. isoster 1.2.2
> solves them to 1e-4 px (GitHub issue 1). On 8 galaxies per sample the `samp_cubic_ea`
> `log_on` full-aperture median moved from 0.588 to 0.540 % (S4G) and from 0.609 to 0.542 %
> (Huang2013); see `docs/03-algorithm.md`, "Current Caveats". Full rescore:
> [2026-11-29 record](2026-11-29-round2-rescore-1-2-2.md); where the numbers differ, that record holds.
>
> **Superseded on 2026-12-05** for the headline numbers by
> [Round-2 mock accuracy on isoster 1.7.0](2026-12-05-round2-mock-accuracy-1-7-0.md),
> which re-fits the isoster arms with isoster 1.7.0. The numbers here are those of the
> isoster 1.0.0 fits, whose `ref_default` arm read the image bilinearly.

The round-2 Huang2013 and S4G records were scored with the isoster 1.1.0 renderer, and
their renderer set had log-linear radial interpolation or harmonics, never both. Since
then the renderer and the stored harmonics changed four times:

- 1.1.1: odd harmonics follow the unwrapped position angle (≤ 0.003 percentage points on
  the mocks);
- 1.1.2: in-loop ISOFIT stores no harmonics on failed rings;
- 1.2.0: a ring stores harmonics only with a measured gradient, and the renderer draws an
  order only at S/N ≥ 2;
- 1.2.1: the per-pixel radius solve is bisected where the geometry twists.

This record rescores both campaigns once under all of them, adds the log-linear
harmonics-on renderer (`log_on`), and supersedes the numbers of the
[Huang2013](2026-10-10-round2-huang2013-full-campaign.md),
[S4G](2026-10-11-round2-s4g-full-campaign.md) and
[combined](2026-10-11-round2-combined-summary.md) records where they differ.

## What was run

- `benchmarks/exhausted/analysis/round2_small_sample.py` at `221baf1`, with the same fits
  as before (no refits). The truth image was regenerated and matched the campaign image
  exactly in all 837 + 1800 inputs. Zones, inner cut and paired win fractions are as
  before.
- `log_on` is `build_isoster_model(interp_kind="log_linear", use_harmonics=True)` with the
  default S/N cut. It draws every tool's profile.
- Isoster's harmonics-on renders (`native`, `log_on`) first zero the harmonics that 1.2
  would not store: a stop code other than 0 or 2, or a relative gradient error above the
  arm's `maxgerr`. That threshold is 0.5 in all 2,637 isoster arm records. 144 refits
  showed this rule reproduces a 1.2 fit exactly
  ([noise-harmonics record](2026-10-21-noise-harmonics-withholding.md)).
- The round-2 AutoProf profiles carry no harmonics (`not_reported_by_tool`), so its
  `log_on` equals its `log_off` on every input.
- Each tool's best model is the cross-tool reference:
  - **AutoProf:** `log_off` on its profile. It beats AutoProf's own model on 78 %
    (Huang2013) and 72 % (S4G) of inputs.
  - **Photutils:** `log_on` on its profile. It beats photutils' painted model on 99 % and
    83 % of inputs.
- The common pixel support of each input now also requires the `log_on` models to be
  finite, which changes the pixel set slightly.
- Outputs: `/Volumes/galaxy/isophote/publication_single_band_round2_2026_10_10/analysis/{huang2013_full_2026_10_22,s4g_full_2026_10_22}/`
  (`fit_metrics.csv`, `summary.md`, `provenance.json`). The two runs went in parallel with
  8 workers each and took about 25 minutes each.

## Change from the earlier scoring (same renderer)

Median ratio of new to old full-aperture truth RMS, paired per input:

| model | Huang2013 `log_off` | Huang2013 `native` | S4G `log_off` | S4G `native` |
|---|---:|---:|---:|---:|
| isoster `ref_default` | 1.000 | 0.990 | 0.983 | 0.976 |
| isoster `samp_cubic` | 1.000 | 0.955 | 0.960 | 0.917 |
| isoster `samp_cubic_ea` | 1.000 | 0.949 | 0.910 | 0.868 |
| isoster `samp_cubic_snr200` | 1.000 | 0.965 | 0.961 | 0.928 |
| photutils `baseline_median` | 1.000 | 1.000 | 0.987 | 1.000 |
| AutoProf `baseline` | 1.000 | 1.000 | 0.995 | 1.000 |

- **Ellipticals:** the isophotes do not twist, so the harmonic-off renders are unchanged.
  The native renders gain 1-5 % from the 1.2 harmonic rules.
- **Disks:** the 1.2.1 radius solve lowers every render of isoster's renderer, harmonics
  on or off. Photutils' painted (`native`) model and AutoProf's own model are unchanged.
- **The cubic-read claims:** the barred-disk gain of cubic over bilinear reads becomes
  23 % (`log_off` median 1.452 → 1.119 %; was 1.601 → 1.310). Ellipticals stay at half
  (1.265 → 0.635 %). Inputs where cubic is more than 20 % worse fall to 1 of 837 and 4 of
  1800 (was 3 and 17). All five are on the wide (noisiest) images, four of them worst in
  the outer zone.

## Headline: full aperture

Median and 90th-percentile truth RMS in percent. The win fractions are paired against
each other tool's best model: AutoProf `baseline` `log_off`, photutils `baseline_median`
`log_on`.

| model | Huang2013 median | p90 | beats AutoProf | beats photutils | S4G median | p90 | beats AutoProf | beats photutils |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| isoster `ref_default` `log_on` | 1.238 | 2.45 | 0.33 | 0.75 | 1.109 | 2.01 | 0.74 | 0.86 |
| isoster `samp_cubic` `log_on` | 0.596 | 2.36 | 0.74 | 0.91 | 0.567 | 1.77 | 0.94 | 0.95 |
| isoster `samp_cubic_ea` `log_on` | 0.580 | 2.27 | 0.75 | 0.92 | 0.516 | 1.45 | 0.95 | 0.97 |
| isoster `samp_cubic_snr200` `log_on` | 0.573 | 2.26 | 0.76 | 0.94 | 0.563 | 1.78 | 0.95 | 0.96 |
| photutils `baseline_median` `log_on` | 1.377 | 2.58 | 0.30 | – | 1.266 | 3.47 | 0.60 | – |
| photutils `baseline_median` own model | 2.293 | 4.13 | 0.08 | | 1.923 | 3.65 | 0.33 | |
| AutoProf `baseline` `log_off` | 1.152 | 2.39 | – | 0.70 | 1.555 | 4.63 | – | 0.40 |
| AutoProf `baseline` own model | 1.219 | 2.62 | 0.22 | 0.66 | 1.743 | 5.42 | 0.28 | 0.36 |

Counts:
- Isoster: 837 and 1800 inputs per arm.
- photutils `baseline_median`: 806 and 1658.
- AutoProf `baseline`: 820 and 1773.

On the disks the cubic isoster arms drawn with `log_on` beat the best AutoProf model on
94-95 % of inputs and the best photutils model on 95-97 %. Their median error is about a
third of AutoProf's (0.52-0.57 against 1.56 %) and less than half of photutils'
(1.27 %). On the ellipticals the cubic arms beat AutoProf on 74-76 % of inputs and
photutils on 91-94 %. Their median error is about half of AutoProf's (0.57-0.60 against
1.15 %) and below half of photutils' (1.38 %).

## By zone

Median truth RMS in percent:

| sample, zone | renderer | `ref_default` | `samp_cubic` | `samp_cubic_ea` | `samp_cubic_snr200` | photutils `baseline_median` | AutoProf `baseline` |
|---|---|---:|---:|---:|---:|---:|---:|
| Huang2013, all | `log_off` | 1.265 | 0.635 | 0.630 | 0.610 | 1.387 | 1.152 |
| | `native` | 1.310 | 0.639 | 0.636 | 0.623 | 2.293 | 1.219 |
| | `log_on` | 1.238 | 0.596 | 0.580 | 0.573 | 1.377 | (= `log_off`) |
| Huang2013, inner | `log_off` | 1.097 | 0.239 | 0.238 | 0.238 | 1.174 | 0.780 |
| | `log_on` | 1.083 | 0.203 | 0.191 | 0.203 | 1.179 | |
| Huang2013, mid | `log_off` | 1.336 | 0.868 | 0.850 | 0.858 | 1.414 | 1.066 |
| | `log_on` | 1.202 | 0.715 | 0.681 | 0.704 | 1.291 | |
| Huang2013, outer | `log_off` | 3.543 | 3.828 | 3.663 | 3.438 | 4.022 | 3.999 |
| | `native` | 4.126 | 4.430 | 4.308 | 4.047 | 4.905 | 4.298 |
| | `log_on` | 3.930 | 4.319 | 4.203 | 3.933 | 4.236 | |
| S4G, all | `log_off` | 1.452 | 1.119 | 1.044 | 1.111 | 1.657 | 1.555 |
| | `native` | 1.156 | 0.621 | 0.563 | 0.617 | 1.923 | 1.743 |
| | `log_on` | 1.109 | 0.567 | 0.516 | 0.563 | 1.266 | (= `log_off`) |
| S4G, inner | `log_off` | 1.244 | 0.619 | 0.604 | 0.621 | 1.324 | 1.207 |
| | `log_on` | 1.022 | 0.302 | 0.248 | 0.303 | 1.146 | |
| S4G, mid | `log_off` | 1.598 | 1.374 | 1.277 | 1.372 | 1.640 | 1.467 |
| | `log_on` | 0.943 | 0.768 | 0.673 | 0.774 | 1.086 | |
| S4G, outer | `log_off` | 0.660 | 0.723 | 0.704 | 0.686 | 1.023 | 1.097 |
| | `native` | 1.485 | 1.430 | 1.427 | 1.425 | 1.249 | 1.191 |
| | `log_on` | 0.795 | 0.852 | 0.850 | 0.833 | 1.090 | |

`log_on` is the best of the three renderers in the inner and mid zones of both samples.
In the outer zone it removes most of the linear-interpolation loss of `native` (S4G
1.43 → 0.85 % for `samp_cubic_ea`), but it stays above `log_off` (0.70 %).

## When the harmonics help

Paired ratio `log_on` / `log_off` over the full aperture, median, and the fraction of
inputs worse by more than 2 %:

| sample | depth | z | `ref_default` | `samp_cubic_ea` | `samp_cubic_ea` worse |
|---|---|---:|---:|---:|---:|
| Huang2013 | noiseless | 0.05 | 0.941 | 0.446 | 0 % |
| | deep | 0.05 / 0.20 / 0.35 / 0.50 | 0.942 / 0.989 / 1.020 / 1.070 | 0.529 / 0.915 / 1.169 / 1.220 | 15 / 40 / 77 / 91 % |
| | wide | 0.05 / 0.20 / 0.35 / 0.50 | 0.956 / 1.030 / 1.111 / 1.176 | 0.764 / 1.169 / 1.221 / 1.246 | 31 / 81 / 97 / 100 % |
| | all | | 1.006 | 1.118 | 59 % |
| S4G | noiseless | 0.05 / 0.10 | 0.700 / 0.727 | 0.500 / 0.396 | 0 / 0 % |
| | deep | 0.05 / 0.10 | 0.712 / 0.764 | 0.535 / 0.492 | 2 / 13 % |
| | wide | 0.05 / 0.10 | 0.751 / 0.810 | 0.588 / 0.628 | 11 / 28 % |
| | all | | 0.742 | 0.516 | 9 % |

Outer zone only, the four isoster arms pooled, `log_on` / `log_off`:

| depth | Huang2013 median | worse | S4G median | worse |
|---|---:|---:|---:|---:|
| noiseless | 0.840 | 2 % | 1.000 | 1 % |
| deep | 1.234 | 83 % | 1.277 | 89 % |
| wide | 1.230 | 89 % | 1.307 | 92 % |

On the disks the harmonics are signal almost everywhere: the bar and the bulge-disk twist
are not ellipses. On the ellipticals they are signal on large, bright images (z = 0.05,
any depth). On small, noisy images (z ≥ 0.35, deep or wide) they make the model worse in
most inputs, even after the 1.2 cuts. In the outer zone of the noisy images of both
samples, the drawn harmonics cost 23-31 % at the median. Only the noiseless images are
free of this cost.

Huang2013 has no noiseless image beyond z = 0.05. The round-2 design therefore cannot say
whether the loss on small ellipticals is noise that passes the S/N ≥ 2 cut, or harmonics
measured on isophotes that the PSF has rounded.

## For the paper

- **S4G (disks):** `log_on` is the headline renderer. It is the best renderer in the
  full aperture and in the inner and mid zones. For `samp_cubic_ea` it is worse than
  `log_off` by more than 2 % on only 9 % of the inputs. Its outer-zone cost on noisy
  images is stated next to it.
- **Huang2013 (ellipticals):** the full-aperture median prefers `log_on` (0.580 against
  0.630 %), but the paired comparison prefers `log_off` on 59 % of the inputs. Decision
  (2026-11-29): `log_on` is the headline for both samples, with the redshift table above
  shown next to it, so the loss on small, noisy ellipticals is stated.
- **Cross-tool claims:** use each tool's best model.
  - Isoster's best is `log_on`.
  - AutoProf's best is isoster's `log_off` drawing of its profile, not AutoProf's own
    model: 1.152 against 1.219 % on Huang2013 and 1.555 against 1.743 % on S4G.
  - Photutils' best is `log_on` on its profile, not its own painted model.
