# ISOSTER User Guide

This guide covers installation, configuration, common workflows, and stop-code interpretation.

## Installation

Use `uv` for environment and dependency workflow in this repository.

```bash
uv sync --extra dev --extra docs
uv run isoster --help
```

### Speed and numba

Since 1.4.1 each iteration of a ring fit is one compiled routine, which made the default fit
about twice as fast (median time ratio 0.51 against 1.4.0, speed review record). Since 1.8.0 the
whole iteration loop of a default ring is one compiled call (mean integrator, polar-angle
sampling, no ISOFIT, no regularization). Eccentric-anomaly sampling and in-loop ISOFIT iterate
in Python; so do the median and adaptive integrators, `isofit_mode='original'` and regularized
rings, though they still use the compiled iteration. A ring that ends with stop code 1 or 3, or
meets another case the loop does not handle, is fitted again by the Python loop, with the same
numbers. numba keeps the compiled code on disk, so the first fit after an installation or a
change of the source takes longer (7 s for single-band and 13 s for
multi-band in one rough measurement). The fast path needs numba,
a core dependency since that release; where numba cannot be imported, or with
`NUMBA_DISABLE_JIT=1`, the fit still runs, more slowly: 3.58 times the time per fit in steady
state on the compact timing fixture of the technical chapter (isoster 1.7.0, §1.6.5, which also
gives the compilation cost and the number of fits at which the fallback stops paying off; the
factor was not re-measured for 1.8.0, whose compiled fit is faster). The compiled routines
need a boolean mask (or none); since 1.6.0 `fit_image` converts an integer or float mask itself
(non-zero = bad), so only a direct call of `fit_isophote` needs `mask.astype(bool)`. With
`sampling_interpolation="bilinear"` it also needs a float64 image in the machine's own byte
order (`image.astype(np.float64)` for float32 data or an array read straight from a FITS file);
the default cubic read takes any image. With and without numba the fit keeps the same samples and
clips them by the same rule, but solves the ring's linear fit in a different order, so the two
agree to rounding (about 1e-13 of the reported errors) on rings that converge, not bit for bit.
A ring that never converges (stop code 2, or a gradient failure) amplifies that difference: it
can report a quite different value with and without numba, and so can the rings fitted after
it from its geometry. On a half-masked test image the first such ring (sma 4.24, stop code 2
after 50 iterations) read 486.34 with numba and 485.28 without, and a ring at sma 1.35 read
696.5680 with numba, 696.5295 without, and 696.5436 with numba on the image multiplied by
1 + 1e-13 (all measured with 1.6.0; `outputs/benchmark_prepaper_fixes/u7/fix8/`). Set `NUMBA_DISABLE_JIT=1` to reproduce the
no-numba numbers.

The multi-band fit has the same kind of compiled iteration since 1.5.1, and since 1.8.0 a
compiled loop for its default rings. A joint fit of two or three bands was faster than fitting
the bands separately (about half the time for g, r, z with 1.5.2). In a rough
1.8.0 measurement it still is, by less: 0.6 to 0.9 of the time of separate fits.
The compiled iteration applies with one mask, per-band masks and, since 1.5.3,
`loose_validity=True`; the 1.8.0 loop does not cover loose validity.
See `docs/10-multiband.md`, "Joint fit against separate single-band fits".

## What changes in 1.8.0

Release 1.8.0 makes the default fits faster and corrects two errors. No option, column or
default changes.

- **Faster fits.** The whole iteration loop of a default ring now runs in one compiled call. On
  SGA-2020 cutouts the default single-band fit takes about a quarter of its 1.7.0 time (0.28 with
  a variance map), and a joint fit of two or three bands a bit more than a third. These ratios
  were measured on a laptop in use, so they are rough. The speed figures elsewhere in these
  pages were measured with the version they name and are not updated. Fits with loose validity, the
  median, the reference-band mode, regularization, eccentric-anomaly sampling or ISOFIT gain
  less, from the faster parts only.
- **`fix_pa=True` holds the position angle.** Up to 1.7.0 a ring whose ellipticity stepped
  below zero had its PA turned by 90° in spite of `fix_pa`, with stop code 0. Now the
  ellipticity stops at 0. On a round galaxy about half of the rings report `eps = 0`, and their
  `eps_err` does not describe a value on this limit. Refit if you used `fix_pa=True` with a free
  ellipticity.
- **Central regularization and the PA.** The penalty now takes 179° and 1° as 2° apart, not
  178°. The option is off by default.
- **Other results agree with 1.7.0 to rounding**, except on rings that never settle (stop code 2 or
  a gradient failure). There the iterations amplify rounding, and a ring can end elsewhere, as
  it does in 1.7.0 when the image is changed in its 13th digit.
- **Python 3.10 or newer is required.** Up to 1.7.0 the package claimed to support 3.9, but
  `isoster.multiband` could not be imported there, and a new installation could end up with an
  astropy that does not work with its NumPy.
- **Known limit, now documented.** The errors of the harmonics, and on rings of about 6 to 8 px
  those of the geometry, are smaller than the actual scatter; see "The harmonic errors are too
  small" below. The columns are not corrected.

## What changes in 1.7.0

Release 1.7.0 changes multi-band fits only; single-band fits are unchanged.

- **Multi-band fits no longer depend on each band's flux units.** Up to 1.6.0, multiplying one
  band's image by a constant moved the joint geometry (on five two-band mocks by up to 8.01e-02
  in ellipticity and 6.89 px in centre without variance maps, 2.81e-02 and 5.49 px with them).
  `fit_image_multiband` now divides each band by its own noise before the fit and multiplies
  the columns in that band's flux units back afterwards (`band_noise_normalization=True`,
  the default). The noise comes from the variance map when given, else from the image (a
  robust estimate from differences of pixels two apart), or from the new `band_noise`
  option; the result records it in `band_noise_scales` and `band_noise_sources`, which are
  saved to FITS and ASDF. Without variance maps the bands are now weighted by the
  signal-to-noise of their gradients, as with maps: where the bands' noise differs, the fit
  without maps is now as accurate as the fit with them. `band_noise_normalization=False`
  reproduces 1.6.0 (to rounding since 1.8.0); it is a temporary switch. See
  [Fits independent of each band's flux units](10-multiband.md#fits-independent-of-each-bands-flux-units-170).
- **Pooled multi-band columns are dimensionless.** `rms` and the debug `grad` and
  `grad_error` of a multi-band row add numbers of different bands; they are now in units of
  each band's noise. The per-band columns (`intens_<b>`, `rms_<b>`, `grad_<b>`, ...) keep
  their band's flux units.
- **Also normalized, and not.** Forced photometry and `harmonic_combination='ref'` are
  normalized like a free fit (their per-band values change only by rounding, except `rms_<b>`
  of the non-reference bands under `ref`, which depended on the reference band's units). A
  one-band call and a direct call of `fitting_mb.fit_isophote_mb` are not. The warning of
  `geometry_parameterized_solve=False` about intensities differing by more than a factor of 30
  now compares signal-to-noise, so bands that differ only in units no longer trigger it.
- **`band_weights` stay a relative preference.** If you set them to `1/σ²` by hand to make up
  for different noise, set them back to 1: the noise is now counted already.
- **`sigma_bg` per band.** `IsosterConfigMB.sigma_bg` accepts one value per band (a list or a
  `{band: value}` dict, each in its band's units); a single number keeps its meaning, the same
  raw value in every band.
- **`simultaneous_*` harmonics.** The one amplitude these experimental modes share is fitted in
  noise units, so its raw columns now differ between bands (each band's noise scale times the
  amplitude) instead of being identical. See [Output schema](10-multiband.md#output-schema-schema-1).
- **Zero-filled areas no longer bias the noise estimate.** Without variance maps, an unmasked
  area filled with zeros (off a survey footprint) or any constant used to pull a band's
  noise estimate down (to 0.390 of the true noise with 39.7 % of a band zero-filled). Such
  blank runs are now left out, with a warning naming the band when they exceed 10 % of the
  image; masking them, or passing variance maps, is still better. A noise-free mock is
  read through its profile's curvature, not as noise-free: pass `band_noise` for it. See
  [Blank areas](10-multiband.md#fits-independent-of-each-bands-flux-units-170).
- **Results saved by 1.6.0 load as the fit that ran.** A multi-band FITS or ASDF result
  written before 1.7.0 loads with `band_noise_normalization=False`, so refitting from its
  config reproduces it. Your own YAML config without the key gets the new default, `True`.

## What changes in 1.6.0

Release 1.6.0 changes some reported numbers and adds columns. Each item links to the
section that gives the details.

- **Intensity of a partial ring.** `intens` is now the average of the samples that survive
  clipping (weighted by the inverse variance with a variance map; the median with
  `integrator='median'`), as photutils reports it. Before, it was the constant term of the
  harmonic fit, which on a ring that is partly masked or off the image extrapolates the fit
  over the missing part. On a complete ring the two agree. The old value is kept in the
  debug output as `intens_fit_intercept`. This is single-band only: a multi-band fit still
  reports each band's intercept of the joint fit by default (`fit_per_band_intens_jointly=True`),
  so on a partial ring the two report different quantities; `fit_per_band_intens_jointly=False`
  gives the ring average. See [Per-isophote fields](#per-isophote-fields-always-present) and
  [Per-band intercept mode](10-multiband.md#per-band-intercept-mode).
- **New columns.** `usable_fraction` is the share of the ring behind `intens`.
  `intens_err_with_geometry` is an intensity error that also counts the pixels shared by
  neighbouring samples and the refit of the ellipse to the same noise; use it for error bars
  on a profile (see [Which intensity error to use](#which-intensity-error-to-use)).
  `minor_axis_below_one_pixel` marks rings too thin to resolve the light across their minor
  axis, whose ellipticity is biased low (see [Very flat galaxies](#very-flat-edge-on-galaxies)).
  `flag_cog_interpolated` marks curve-of-growth rows where a ring without a finite intensity
  was interpolated; before, one such ring made every later `cog` value `NaN` (see
  [Curve of growth](#per-isophote-fields-curve-of-growth)). Multi-band
  rows carry `usable_fraction_<b>`, `flag_cog_interpolated_<b>` and
  `minor_axis_below_one_pixel`, but no `intens_err_with_geometry`.
- **Default centre.** When `x0` and `y0` are not given, the fit starts at the middle of the
  pixel grid, `((w - 1) / 2, (h - 1) / 2)`, half a pixel from the earlier `(w / 2, h / 2)`.
  See [Geometry initialization](02-configuration-reference.md#1-geometry-initialization).
- **Central pixel.** The `sma = 0` row is read at the centre of the innermost accepted ring
  (stop code 0, 1 or 2; any ring with `permissive_geometry=True`), the ring the inward growth
  would seed the next one from, not at the starting centre (which can be pixels away); with
  `fix_center=True`, or when no ring was usable, at the starting centre. See [Pipeline overview](03-algorithm.md#pipeline-overview).
- **Gradient rings.** Both rings used to measure the radial intensity gradient are now
  sigma-clipped like the fitted ring (before, only the fitted ring was, and multi-band clipped
  neither). On very flat galaxies the unclipped ring could give the gradient the wrong sign.
  See [Per-isophote fitting loop](03-algorithm.md#per-isophote-fitting-loop).
- **Multi-band errors.** Each band's error now comes from that band's own noise (its variance
  map, or the scatter about its own harmonic fit), not from one value pooled over the bands.
  Band weights are relative: multiplying them all by one factor changes no error, and
  `per_band_count` normalization no longer inflates the errors. With `loose_validity=True`
  and no variance maps the intensity errors are no longer zero. A band that loose validity
  drops from a ring's solve no longer enters the pooled gradient, so it no longer moves the
  geometry step, the `maxgerr` test or the LSB lock on that ring. See
  [Error model](10-multiband.md#error-model-160) and
  [Joint gradient weighting](10-multiband.md#joint-gradient-weighting).
- **Multi-band rings with a fixed shape.** When the centre, ellipticity and position angle are
  all fixed (by the user or by the automatic LSB lock), each band reports what a single-band
  fit of that band reports on the same ellipse. The opt-in raw-units solve
  (`geometry_parameterized_solve=False`) now warns when the bands' intensities at the first
  accepted ring differ by more than a factor of 30. See
  [Rings whose shape is fully fixed](10-multiband.md#rings-whose-shape-is-fully-fixed-160-decision-4).
- **The `sigma_bg` floor.** When `sigma_bg` is set (it is off by default), the ring's scatter
  is floored at `sigma_bg` in the convergence test (before, at `sigma_bg / sqrt(N)`, which a
  ring's scatter rarely fell below). Without a variance map the floor now also applies to
  `intens_err`, `intens_err_with_geometry`, the geometry errors and the higher-harmonic
  errors of in-loop ISOFIT; the default higher-harmonic errors (`a3_err`, `b4_err`, ...) are
  not floored. See [Fitting control](02-configuration-reference.md#3-fitting-control).
- **Stricter configuration.** An unknown option name is an error (a misspelt option used to be
  dropped without a word), and setting a field after construction is checked like passing it
  to the constructor. Harmonic orders must be unique, and `x0`, `y0`, `pa`, `minsma` and
  `maxsma` must be finite (an infinite `maxsma` never ended the outward growth). The fit checks its configuration again when it starts, so a value set
  through `model_copy(update=...)`, which skips every check, is refused like any other. Files
  written by older versions still load; a saved configuration that no longer validates loads
  as `config=None` with a `UserWarning` (it was only logged). See
  [Configuration overview](02-configuration-reference.md#overview).
- **Input checks.** `+inf` and `-inf` pixels are treated as bad pixels like `NaN`; integer
  images are fitted as float64; a boolean image is refused (it is a mask), and so is anything
  but a 2-D image (a list of images, a cube); any non-zero mask value marks a bad pixel (a float mask of 0.3 used to count as good); a NumPy masked array
  brings its own mask. See [Basic fit workflow](#basic-fit-workflow).
- **Masked pixels.** The values under the mask no longer enter the fit: a masked pixel is read
  as a `NaN` pixel, and a sample is dropped when any pixel of its 2 x 2 bilinear footprint is
  masked (single-band tested the nearest pixel only). Before, a cubic read was built over the
  masked values, so a saturated star under the mask still pulled nearby rings. Every fit with
  a mask changes slightly near the mask edges; fits without a mask are unchanged. A fit with
  a mask takes longer, mostly for the fill under the mask, which picks the nearest unmasked
  pixel by city-block distance: 15 % on 12 masked SGA-2020 cutouts with the default cubic
  read, 5 % with bilinear reads and 24 % for the two-band SGA fits (median of five
  alternating runs against the code before this change,
  `outputs/benchmark_prepaper_fixes/u7/timing_taxicab_summary.out`). See
  [Basic fit workflow](#basic-fit-workflow).
- **Forced photometry.** A ring needs at least 6 usable samples (stop code 3 and
  `valid=False` otherwise), reports the same average as a free fit, clips with `sclip_low` and
  `sclip_high` like a free fit, and `integrator='adaptive'` now warns that it is treated as
  the mean. In multi-band forced photometry a band with fewer than 6 samples on a ring is
  `NaN` there while the other bands are measured. The debug column `nflag` of a forced row
  counts the samples clipping removed (it was always 0), and multi-band forced rows carry
  `ndata` and `nflag` without `debug=True`. See
  [Template-based forced photometry](#template-based-forced-photometry).
- **Moment rescue.** When every start of the first ring has failed, the fit tries once more
  from the shape of the image's second moments. It rescues very flat galaxies; a fit that
  succeeds without it is unchanged. Like the retries, it keeps a fixed ellipticity or position
  angle (before 1.6.0 the retries perturbed them). See
  [First isophote robustness](#first-isophote-robustness).
- **Multi-band first iteration.** The first iteration of every ring now solves for geometry
  steps, as the later ones do. It solved for one harmonic amplitude in raw flux units shared
  by all bands, which on a clipped ring leaked a bright band's harmonics into a much fainter
  band's intensity whenever that iteration was the one reported (394 times the truth at a
  flux ratio of 10^6 in the review's test). On a 57-ring two-band fit it costs 1.6 % without
  variance maps and 10.2 % with them (one extra gradient measurement per ring). See
  [Geometry-parameterised solve](10-multiband.md#geometry-parameterised-solve-default-since-2026-08-15).
- **Rings that are not measurements.** A ring whose harmonic solve is singular now ends with
  stop code 3, single- and multi-band; before, its placeholder zero harmonics passed the
  convergence test and the ring was reported as converged. A singular in-loop ISOFIT solve
  falls back to the five-term fit for that iteration. See
  [Stop codes](#stop-codes-canonical-reference).
- **Geometry errors in small flux units.** The errors of `x0`, `y0`, `eps` and `pa` are no
  longer set to zero when the image is in very small flux units: they were withheld below a
  fixed gradient of `1e-10` (in image units per pixel), which an image scaled down far enough
  reaches on real rings. Now only a zero or non-finite gradient withholds them. See
  [Per-isophote fields](#per-isophote-fields-always-present).
- **Aperture sums.** `tflux_e`, `tflux_c`, `npix_e` and `npix_c` leave out pixels that are
  not finite, as they leave out masked ones. See
  [Photometry outputs](#photometry-outputs).
- **Saved multi-band results and plots.** `harmonics_shared` is saved with a multi-band
  result and read back from the file, and forced multi-band photometry saves `False`.
  Before, a forced result reloaded from a file could be read as shared, and the QA plot then
  normalized its already normalized harmonics a second time. `plot_qa_summary_mb` refuses
  `sb_zeropoint` without `pixel_scale_arcsec` and the reverse, as the single-band plotters
  do. See [Output schema](10-multiband.md#output-schema-schema-1).
- **Small fixes.** The command line accepts an empty YAML configuration file together with
  options such as `--x0`. The multi-band central row reports `NaN` aperture sums and zero
  pixel counts under `full_photometry=True`, like every ring row. A one-band
  `IsosterConfigMB` accepts the median integrator and the median LSB lock (a one-band call
  is fitted by single-band isoster); with two or more bands they are still refused. See
  [Command line](#command-line) and [Multi-band](10-multiband.md).

## Basic Fit Workflow

```python
from astropy.io import fits
from isoster import fit_image, isophote_results_to_fits
from isoster.config import IsosterConfig

image = fits.getdata("data/m51/M51.fits")

config = IsosterConfig(
    sma0=10.0,
    minsma=0.0,
    maxsma=120.0,
    full_photometry=True,
)

results = fit_image(image, mask=None, config=config)
isophote_results_to_fits(results, "outputs/m51_isophotes.fits")
```

What `fit_image` and `fit_image_multiband` accept (1.6.0):

- The image must be 2-D. A list is read as an array; integer pixels are fitted as
  float64 (off-image samples of an integer image used to read as 0). `+inf` and `-inf`
  pixels are bad pixels, like `NaN`. The caller's array is never changed.
- The mask must have the image's shape. Any non-zero value is a bad pixel, in boolean,
  integer and float masks alike (a float mask of 0.3 used to count as good).
- A NumPy masked array brings its mask: it is merged with `mask`.
- A boolean image is refused with a `TypeError`: it is almost always a mask passed in the
  image's place. Use `.astype(float)` if 0/1 pixel values are really meant.
- Pixel values under the mask enter no part of the fit (1.6.0). A masked pixel is read as a
  `NaN` pixel: the cubic read is built with it replaced by its nearest unmasked neighbour,
  and a sample is dropped when any of the 2 x 2 pixels a bilinear read would blend at its
  position is masked, in single-band and multi-band alike. Before, a cubic read was built
  over the masked values themselves (a saturated star under the mask moved a nearby ring by
  658 error bars in the review's test) and a bilinear read blended them into samples whose
  nearest pixel was good; a masked array's default fill value of 1e20 made the fit fail.
  Variance-map values under the mask are not read either: they are set to `NaN` without a
  check, so a negative or `NaN` variance there no longer triggers the invalid-variance
  warning.

### Command Line

```bash
uv run isoster image.fits --config config.yaml --output isophotes.fits
```

- `image`: input FITS image (primary HDU, or extension 1 when the primary is empty).
- `--mask`: FITS mask, non-zero = bad pixel.
- `--config`: YAML file; accepts any `IsosterConfig` field.
- `--output`: output table, default `isophotes.csv`. A `.fits` or `.asdf` name writes the
  full results file; any other name writes the isophote table alone.
- `--x0`, `--y0`, `--sma0`, `--fix_center`, `--fix_eps`, `--fix_pa`: override the YAML values.
- `--template`: saved results file whose geometry is applied (forced photometry).

There is no flag for a variance map; use the Python API for weighted fits. The multi-band
fitter has its own entry point, `isoster-mb` (see `docs/10-multiband.md`).

## Mode Selection

`fit_image` mode priority:

1. `template` provided -> template-based forced photometry.
2. Otherwise -> regular iterative fitting.

### Template-Based Forced Photometry

Forced photometry (multiband analysis) is performed by passing the `template` argument. It accepts a results dict, a path to a saved FITS or ASDF results file, or a list of isophote dicts.

```python
from isoster import fit_image
from isoster.config import IsosterConfig

config = IsosterConfig()

# Fit reference band (geometry discovery)
results_g = fit_image(image_g, mask=mask_g, config=config)

# Apply g-band geometry to r-band (forced photometry)
results_r = fit_image(
    image_r,
    mask=mask_r,
    config=config,
    template=results_g,
)
```

To perform forced photometry with a fixed geometry at specific SMAs, provide a list of dicts to `template`:

```python
template = [
    {'sma': s, 'x0': 128.0, 'y0': 128.0, 'eps': 0.3, 'pa': 0.2}
    for s in [5, 10, 20, 40, 80]
]
results = fit_image(image, mask=mask, config=config, template=template)
```

Forced mode treats `integrator='adaptive'` as `'mean'` (with a warning since 1.6.0) and
ignores `fflag`. It clips the samples as a free fit does, `sclip_low`/`sclip_high`
included (1.6.0; before, forced mode applied the symmetric `sclip` to both sides, so with
asymmetric thresholds forced and free fits of the same ellipse differed), counts the clipped
samples in the debug column `nflag` (it was always 0), and reports the same average of the
clipped samples as a free fit (1.6.0; before, with a variance map, the inverse-variance
weighted mean whatever the integrator). A ring with fewer than 6 samples gets stop code 3
and `valid=False`. In multi-band forced photometry a band with fewer than 6 samples on a
ring is reported as `NaN` on that ring while the other bands are measured; when every band
is short the ring gets stop code 3 (see `docs/10-multiband.md`).

#### Higher harmonics in forced mode

With `compute_deviations=True`, forced photometry measures `a_n` / `b_n` on
each fixed ring, exactly as regular fitting does after convergence. The
geometry is not fitted, but the harmonic solve and its Bender normalization by
`sma * |dI/da|` are the same, so forced and regular values are directly
comparable. Since 1.4.0 both divide by the centred gradient `grad_harmonic`,
measured once on the reported ellipse, so the lazy gradient no longer enters:
on a Sersic mock with a planted `b4` (57 rings, 1.6.0) free and forced values
agree to 8.6e-12 relative with the default `use_lazy_gradient=True` and to
8.3e-12 with `False`. (The 0.7 % difference quoted here before belonged to
1.3.x, when the regular fit normalized by a gradient that the lazy update could
have reused from an earlier iteration.) One rule differs: a regular fit stores 0.0 for the
harmonics of a ring whose stop code is not 0 or 2, or whose relative gradient
error exceeds `maxgerr`; forced mode does not apply that rule and reports the
measured value.

In forced mode a harmonic is reported only when everything it depends on was measured.
`NaN` is returned — never `0.0` — whenever:

- the ring falls outside the image, or is fully masked;
- no comparison ring is available, so the radial gradient could not be
  measured and a fallback value was substituted;
- the harmonic solve is singular or has too few samples for its three
  parameters.

Zero is the correct measured answer for a perfect ellipse, so forced mode never
uses it as a placeholder for a missing one. `NaN` also propagates, instead of
quietly biasing any average taken along a profile. (Regular fitting does store
0.0 on unmeasured rings; there a zero error column marks the placeholder.)

`simultaneous_harmonics=True` does not apply in forced mode: the simultaneous
solve fits the geometry harmonics and the higher orders as one system during
the iteration, and forced mode imposes the geometry rather than fitting it.
`fit_image` emits a `UserWarning` and measures the higher orders independently
per order. Use `compute_deviations=True` to request that explicitly.

:::{admonition} Fixed before the 1.0.0 release
:class: note

During development, forced photometry emitted `a_n = b_n = 0.0` for every
isophote — the columns were written but the harmonic solve never ran. If
you produced forced-mode harmonics from a pre-release checkout, they are
fabricated zeros and should be recomputed. See `docs/04-architecture.md`
for the exact contract.
:::

### Automatic LSB Geometry Lock

`fit_image` can be run in a mode that starts with free geometry and automatically switches to fixed geometry once the outward fit enters the low-surface-brightness regime. It combines the strengths of free fitting (true isophotal shapes in the high-S/N region) with fixed-geometry fitting (no centroid drift in the LSB outskirts) in a single pass — no post-hoc stitching.

```python
from isoster import fit_image
from isoster.config import IsosterConfig

config = IsosterConfig(
    sma0=10.0,
    maxsma=200.0,
    lsb_auto_lock=True,                   # enable automatic LSB lock
    lsb_auto_lock_maxgerr=0.3,            # lock when grad_r_error > 0.3
    lsb_auto_lock_debounce=2,             # for 2 outward isophotes in a row
    lsb_auto_lock_integrator="median",    # use median in the LSB region
    debug=True,                           # required for the gradient diagnostics
)
result = fit_image(image, mask=mask, config=config, variance_map=variance)

transition = result["lsb_auto_lock_sma"]
locked_n = result["lsb_auto_lock_count"]
print(f"Lock committed at sma = {transition}; {locked_n} locked isophotes")
```

How the detector works:

1. Free outward growth runs exactly like `lsb_auto_lock=False`.
2. After each outward isophote, the relative gradient error `|grad_error / grad|` is inspected. A trigger fires when `grad_r_error > lsb_auto_lock_maxgerr`, OR the measured gradient is non-negative (`grad >= 0`, i.e. the profile no longer declines outward), OR the isophote returned `stop_code = -1`. The threshold is more sensitive than `maxgerr` so the lock commits *before* a gradient failure.
3. Triggers are debounced: `lsb_auto_lock_debounce` consecutive triggered isophotes are required. A clean isophote in the streak resets the counter.
4. When the lock commits, the anchor is the isophote **immediately before** the streak — not the trigger isophote itself — and its geometry (`x0`, `y0`, `eps`, `pa`) is carried forward. The integrator switches to `lsb_auto_lock_integrator` for the remaining outward isophotes.
5. The transition is **one-way** per fit. Inward growth and the central pixel are unchanged.

`debug=True` is required because the detector reads `grad` and `grad_error` from each outward isophote dict. If the caller leaves `debug=False`, isoster emits a `UserWarning` and internally flips the flag for the duration of the fit.

The following fields are conflict-checked and raise `ValidationError`:
`lsb_auto_lock=True` cannot be combined with `fix_center=True`, `fix_pa=True`, or `fix_eps=True`.

The lock is wired only into the regular-mode driver. When combined with template-based forced photometry (`template=[...]`), `fit_image` emits a `UserWarning` and the lock is silently inactive. The same applies to all sampling and harmonic variants — the lock is agnostic to `use_eccentric_anomaly`, `simultaneous_harmonics`, and the isofit-style modes, because it only inspects the per-isophote gradient diagnostics, not the geometry update path.

### Outer Region Center Regularization

The automatic LSB lock is a hard switch: once the detector trips, the geometry is frozen. The outer regularization is a *soft* complement that never freezes anything. On every outward ring it shrinks each geometry step (center, ellipticity, position angle) according to how well that ring's own data can measure the parameter. A bright ring moves freely; a ring lost in the noise stays close to the ring before it. (The name of the switch is historical: all three parameters are damped. To leave one of them undamped, set its entry in `outer_reg_tolerance` to `float("inf")`.)

**When to turn it on.** The feature is disabled by default. Turn it on when the geometry of the faint outer rings wanders because of noise. On 200 SGA-2020 galaxies the default strength cut the outer wander of the ellipticity and position angle by a third or more and that of the centre by about a fifth, while changing the image residual about as little as two fits that should agree already differ; on mocks with a known answer it reduced the ellipticity and position-angle errors of the faint rings to about 0.6 of the free fit's, did no harm to the bright rings, and raised the intensity error of the noise-dominated rings a little (1.07 times the free fit's). Measured on isoster 1.7.0; tables in `docs/08-outer-regularization.md`, section 6.

**When it is the wrong tool.** It does not stop a center drift caused by bright neighbours, scattered light or blends. The data report such a drift with high confidence, and a rule scaled by the noise lets it through. Use a better mask, `fix_center=True`, or `lsb_auto_lock=True` for that.

```python
from isoster import fit_image
from isoster.config import IsosterConfig

config = IsosterConfig(
    sma0=10.0,
    maxsma=200.0,
    # Outer regularization: one switch, default strength 3
    use_outer_center_regularization=True,
    geometry_convergence=True,       # switched on anyway; stating it avoids a warning
    # Automatic LSB lock (optional, can be combined)
    lsb_auto_lock=True,
    debug=True,
)
result = fit_image(image, mask=mask, config=config, variance_map=variance)
```

The stronger setting is `outer_reg_strength=10.0`. It roughly halves the outer wander, at a small cost in the inner residual.

How it works:

1. On each iteration of an outward ring, the fit takes the 1-sigma error of the geometry harmonic amplitudes on that ring and converts it into a 1-sigma uncertainty of each geometry parameter.
2. That uncertainty is divided by a tolerance (`outer_reg_tolerance`; default 0.05 of the semi-major axis for the center, 0.05 for the ellipticity, 0.1 rad for the position angle). Call the ratio `s`.
3. The step of that parameter is multiplied by `1 / (1 + outer_reg_strength * s**2)`. A smaller tolerance damps that parameter more; a tolerance of `float("inf")` gives `s = 0` and leaves it undamped.
4. Both numbers in the ratio have the same units, so the fit does not change when the image is multiplied by a constant. (Up to 1.2.4 it did.)
5. When `lsb_auto_lock=True` fires, the geometry of the remaining rings is fixed and the regularization has nothing left to damp.

A variance map is recommended: without one the ring's noise is estimated from its scatter about the harmonic model, which also contains real structure the model does not describe.

The top-level result gains one key:

```python
result["use_outer_center_regularization"]  # True
```

Interaction with existing flags:

- **Independent from `lsb_auto_lock`**: either can run alone or both together.
- **`outer_reg_sma_onset`** (optional, default `None`): a radius in pixels at which the feature ramps on. It is not needed, because the noise scaling already leaves bright rings free. If it is set below `sma0`, a `UserWarning` is emitted.
- **Fixed geometry flags**: a parameter held by `fix_center`, `fix_pa`, or `fix_eps` never moves, so there is no step to damp for it. No warning is emitted.
- **Forced photometry (`template=[...]`)**: the feature is wired only into the regular-mode driver. When combined with a template, `fit_image` emits a `UserWarning` and the feature is silently inactive.
- **Sampling / harmonic modes**: no interaction with `use_eccentric_anomaly`. With `simultaneous_harmonics=True` the feature is skipped for the whole fit, and a `UserWarning` is emitted at config time.
- **`geometry_convergence`**: enabling the feature sets `geometry_convergence=True`, with a `UserWarning` if it was left at `False`.

**Coming from 1.2.x.** `outer_reg_mode`, `outer_reg_ref_sma_factor`, `outer_reg_weights` and the result keys `outer_reg_x0_ref`, `outer_reg_y0_ref`, `outer_reg_eps_ref`, `outer_reg_pa_ref` were removed in 1.3.0; passing a removed option raises an error. The strength has a new meaning and an old value does not carry over. See `docs/08-outer-regularization.md` for the formula, the evidence and the migration table.

### Using Variance Maps (WLS Fitting)

When a per-pixel variance map is available (e.g., from survey pipelines like DESI Legacy Survey), pass it to `fit_image` to enable Weighted Least Squares fitting:

```python
from astropy.io import fits
from isoster import fit_image
from isoster.config import IsosterConfig
import numpy as np

image = fits.getdata("galaxy-image-r.fits.fz")
invvar = fits.getdata("galaxy-invvar-r.fits.fz")

# Convert inverse variance to variance; invvar == 0 pixels become
# NaN, which ISOSTER marks invalid and drops from the fit
variance_map = np.where(invvar > 0, 1.0 / invvar, np.nan)

config = IsosterConfig(sma0=10.0, maxsma=100.0)
results = fit_image(image, config=config, variance_map=variance_map)
```

WLS benefits:
- **Error bars traceable to a stated noise model**: they come from the supplied variance
  map rather than from fit residuals, so they can be checked against the survey's own
  noise estimate. This is *not* the same as being exact — the covariance is calibrated
  only to the extent the variance map is, and ring samples drawn by interpolation from
  a shared pixel grid are not strictly independent, which biases the reported
  uncertainties low at high sampling density.
- **Outlier down-weighting, when the map identifies the outlier**: a sample whose
  variance is large relative to its neighbours carries proportionally little weight, so
  cosmic rays and hot pixels are suppressed without the caller masking them by hand.
  A defect the variance map does not flag is *not* down-weighted.
- **Pure photon-noise gradient error**: cleanly separated from galaxy structure scatter (arms, dust, bars).
- **Byte-identical fallback**: when `variance_map=None` (default), the code path is identical to OLS.

Note on error-bar size: WLS errors are **not** systematically larger or smaller than
OLS. Under the textbook model — independent samples with a common, correctly specified
variance — the two have the same expected covariance. They diverge when those
assumptions fail, and the direction depends on how: unmodelled azimuthal structure
(arms, dust, orders n >= 3) inflates the OLS residual-scatter estimate, making OLS
errors the *larger* ones in that regime. See
[`technical/1.4.2`](technical/1.4.2-variance-aware-fitting.md).

Input requirements and safeguards:
- `variance_map` must have the same shape as `image` (raises `ValueError` otherwise).
- `NaN` and `inf` values are invalid: the corresponding sample is dropped during sampling (not kept with a substitute value) and a `RuntimeWarning` is emitted.
- Non-positive values (zeros, negatives) are also invalid and dropped the same way, with a warning. Consider masking these pixels explicitly if the exclusion is intended. (An earlier version of isoster instead substituted `1e30` for non-finite entries and clamped non-positive entries to `1e-30`; both have been retired because they kept the flagged sample in the statistic while distorting its weight — see `docs/04-architecture.md`, section "Invalid-variance policy".)
- The caller's array is never mutated (copy-on-write).
- For inverse-variance maps, convert with `variance = 1.0 / invvar` and handle zero-invvar pixels appropriately: leave them as `inf` or `nan` (ISOSTER marks these invalid and drops the sample automatically), or add them to the `mask` array explicitly. Do not substitute a large finite value such as `1e30` — it passes the validity check and stays in the ring, inflating the reported gradient error by orders of magnitude instead of removing the pixel's influence.

Compatibility:
- WLS works with all constraint modes: `fix_center`, `fix_pa`, `fix_eps`, and `simultaneous_harmonics` (isofit).
- WLS error bars are **not** systematically larger or smaller than OLS. Under independent samples with a common, correctly specified variance the two have the same expected covariance; they diverge only where those assumptions fail, and the direction depends on how. Unmodelled azimuthal structure (arms, dust, orders n >= 3) inflates the OLS residual-scatter estimate, making OLS the larger one in that regime.

## Key Configuration Options

### Sampling and Stability

- `use_eccentric_anomaly=True`: harmonics are fitted in `psi`, and the geometry update consumes those `psi`-basis coefficients **directly** — there is no conversion back to `phi`. That is correct rather than approximate, because the Jedrzejewski corrections are themselves derived from an eccentric-anomaly parametrisation (see [`03-algorithm.md`](03-algorithm.md)). **Recommended for edge-on and other very flat galaxies** (see [Very flat (edge-on) galaxies](#very-flat-edge-on-galaxies)).
- `permissive_geometry=True`: allows geometry propagation through weaker gradient diagnostics.
- `maxgerr`: controls tolerance for gradient relative error checks.

### Harmonics

- `compute_deviations=True`: enables higher-order deviation outputs (`a{n}`, `b{n}`).
- `harmonic_orders=[3, 4, ...]`: harmonic orders to compute.
- `simultaneous_harmonics=True`: true ISOFIT (Ciambur 2015) — fits higher-order harmonics jointly with geometry harmonics inside the iteration loop via a single extended design matrix. Accounts for cross-correlations and produces cleaner RMS estimates. Falls back to 5-param fit when insufficient sample points for the full design matrix.

### First Isophote Robustness

When the first isophote at `sma0` fails and cannot be recovered, the fit returns only the central
pixel, with a `FIRST_FEW_ISOPHOTE_FAILURE` `RuntimeWarning`. Three steps make this less likely,
in this order:

- `max_retry_first_isophote` (default `3`; `0` disables; at most 10 are used): number of retry attempts with
  perturbed `sma0` and initial geometry (`eps`, `pa`; a fixed one is left at its value since
  1.6.0, it was perturbed and then held at the perturbed value). Each attempt tries a different
  combination from a fixed schedule to find an acceptable starting isophote. Because
  retries only run when the first isophote fails, the default adds near-zero overhead
  when it already succeeds. Set to `5` for robust batch processing.
- `first_isophote_fail_count` (default `3`): the first isophote and the next
  `first_isophote_fail_count - 1` growth steps are tried from the starting geometry; all of
  them must fail before the fit is declared a failure.
- **Moment rescue** (1.6.0): when all of the above failed, the first ring is refitted from the
  shape of the image's second moments around the starting centre, at `sma0` and then at
  `2 * sma0` (not beyond `maxsma`). It recovers very flat galaxies, whose first ring fails
  from a round start (next section). It runs only after every other attempt has failed, so a
  fit that succeeds without it is unchanged, bit for bit. It is part of the retries:
  `max_retry_first_isophote = 0` turns it off too. Like the retries, it keeps a fixed
  ellipticity or position angle (`fix_eps`, `fix_pa`) at its configured value and takes only
  the free one from the moments; with both fixed it does not run. When it supplies the first ring, a
  `FIRST_ISOPHOTE_MOMENT_RESCUE` `RuntimeWarning` gives the shape it started from, and
  `result["first_isophote_moment_rescue"]` is `True`.

  The rescue does not check that the source is a galaxy: it fits whatever elongated light
  sits at the starting centre. On images with no galaxy it fitted a satellite trail through
  the centre (45 good rings, median eps 0.950) and a cosmic-ray track (43 good rings, eps
  0.949); pure noise, a flat image and a sky gradient still fail, and so do a half-masked
  thin galaxy and a start 8 px off its centre. In batch runs, inspect or reject every fit with
  `first_isophote_moment_rescue = True` (`outputs/benchmark_prepaper_fixes/u7/item9/rescue_attack.log`).

The result dict records what happened:
- `result["first_isophote_failure"]` = `True` when every attempt failed
- `result["first_isophote_moment_rescue"]` = `True` when the moment rescue supplied the first ring
- `result["first_isophote_retry_log"]` (list of attempt dicts, only when retries were
  attempted; moment-rescue attempts carry `method="second_moments"`, and `eps`, `pa` and
  `stop_code` are `None` where the moments were undefined)

```python
config = IsosterConfig(sma0=10.0, max_retry_first_isophote=5)
result = fit_image(image, mask=None, config=config)

if result.get("first_isophote_failure"):
    print("First isophote fitting failed — check sma0 and initial geometry")
elif result.get("first_isophote_moment_rescue"):
    print("First isophote found from the image moments — check the inner profile")
```

### Very flat (edge-on) galaxies

**Why the first ring failed.** With the default start (`eps=0.2`, `pa=0`), the first ring of a
galaxy with ellipticity 0.7 or more usually ended with stop code −1 after two iterations,
before the geometry update could walk to the right shape. The gradient error is estimated from
the scatter of the ring's own samples; on a trial ellipse much rounder than the galaxy that
scatter is the galaxy crossing the ring, not noise, so the test measures how wrong the trial
shape is. A variance map replaces the scatter with the pixel noise and largely removes the
failure; so does a starting `eps` and `pa` close to the galaxy's. Since 1.6.0 the moment
rescue does it without either. On 288 synthetic flat galaxies (ellipticity 0.6–0.95, four
profile types) fitted without a variance map, first-ring failures fell from 208 to 0 and good
fits rose from 77 to 284; on 8 real edge-on disks failures fell from 4 to 0, and on the 20
flattest SGA-2020 galaxies in the local sample from 3 to 0. Fits of 240 normal galaxies are
identical ring for ring. The study and the numbers are in
`docs/publication/reference/2026-12-04-edge-on-isophotes.md`.

**Use eccentric-anomaly sampling** (`use_eccentric_anomaly=True`). Real edge-on isophotes are
not ellipses (a round bulge plus a thin disk), and the ellipticity reported for them depends on
how the samples are spread around the ring. Uniform in polar angle (the default), the samples
crowd onto the minor axis, so the fit follows the rounder inner light. On 8 real edge-on disks
(SGA-2020 catalogue ellipticity 0.79–0.88) the median |eps − catalogue| at 0.3–0.7 of the
catalogue radius is 0.096 with the default sampling and 0.025 with eccentric anomaly. It is
not the default because it also changes the fits of normal galaxies, which are fine as they
are.

**Rings thinner than a pixel.** A ring whose minor axis `sma * (1 - eps)` is below 1 pixel
cannot resolve the light across the disk: its samples near the minor axis average disk and
sky, and the fit is pulled round. On synthetic thin disks fitted from the true shape with the
default sampling, eps is low by 0.210–0.258 where the minor axis is below 0.5 px and by
0.014–0.042 at 0.5–1 px. Such
rows carry `minor_axis_below_one_pixel = True` (every row, single- and multi-band, also in
forced photometry). Leave them out of shape measurements; their intensities are still the
average light on that ellipse.

**Other things to know.** The PSF rounds the inner isophotes of a thin disk; that is in the
image, not a fitting error. Major- and minor-axis cuts (averaging the light in strips along
the fitted major and minor axes and reading the radius where each reaches an isophote's
intensity, as AstroPhot offers) are a complementary measure of an edge-on disk's flattening:
they need no iteration and cannot fail, and on the real edge-ons they sit close to the
catalogue axis ratio, but they describe the extent along the two axes, not the best-fitting
ellipse. isoster does not provide them.

### Photometry Outputs

- `full_photometry=True`: adds `tflux_e`, `tflux_c`, `npix_e`, `npix_c`.
- `compute_cog=True`: adds CoG fields (`cog`, `cog_annulus`, `area_annulus`, crossing flags) in regular mode.

## Model Reconstruction

```python
from isoster import build_isoster_model

# Auto-detect harmonic orders and EA mode from isophote results
model = build_isoster_model(
    image.shape,
    results["isophotes"],
    use_harmonics=True,
)
```

`build_isoster_model` parameters for harmonic reconstruction:

- `harmonic_orders` (default `None`): When `None`, auto-detects which harmonic orders are present by scanning isophote dicts for `a{n}` keys (n >= 3). Pass an explicit list like `[3, 4]` to restrict to specific orders.
- `use_eccentric_anomaly` (default `None`): When `None`, auto-detects from the `use_eccentric_anomaly` flag stored in isophote dicts by `fit_isophote()`. When `True`, evaluates harmonics in eccentric anomaly (psi) space; when `False`, uses position angle (phi) space. Must match the angle space used during fitting for correct reconstruction.
- `harmonic_min_snr` (default `2.0`): draws harmonic order n of a ring only where its amplitude signal-to-noise √(aₙ² + bₙ²) / √((σ_aₙ² + σ_bₙ²) / 2) reaches this value; weaker harmonics are noise and would add it to the model. `0` draws every harmonic. The isophote list is not changed. The cut needs the `a{n}_err` and `b{n}_err` columns: an order whose errors are missing from any ring is drawn uncut, with a warning, and a ring whose signal-to-noise cannot be computed (a non-finite error, or zero amplitude with zero error, as on the placeholder rows) is withheld. A negative value raises `ValueError`.
- After that cut, the harmonics of a ring whose summed amplitude Σₙ √(aₙ² + bₙ²) is 1 or more are ignored, with a warning: they could drive the corrected radius to zero.
- `interp_kind` (default `'linear'`): how the intensity is interpolated between rings. `'linear'` is linear in intensity; `'cubic'` is a cubic spline; `'log_linear'` is linear in log intensity, exact for an exponential profile and far less biased than `'linear'` on a steep profile. With `'log_linear'`, an interval that touches a ring with intensity <= 0 (noisy outskirts) is interpolated linearly and the other intervals stay log-linear (1.2.3).
- `fill` (default `0.0`): value of the pixels outside the largest isophote.
- `radius_tolerance` (default `1e-4`, pixels): accuracy of each pixel's solved elliptical radius. The model intensity is accurate to about this value times the local intensity gradient per pixel. Smaller values cost render time; a value <= 0 raises `ValueError`. The radius is found by fixed-point steps, and by bisection for the pixels those steps leave unsolved, where the geometry twists quickly with radius (1.2.1).

Rows with `sma > 0` and finite intensity and geometry are used whatever their stop code.

## Serialization Helpers

### FITS

`isophote_results_to_fits` writes a 4-HDU FITS file:

- **HDU 0** — `PrimaryHDU`: empty, no data.
- **HDU 1** — `BinTableHDU` named `ISOPHOTES`: one row per fitted isophote, columns matching the isophote dict keys.
- **HDU 2** — `BinTableHDU` named `CONFIG`: two columns (`PARAM`, `VALUE`) with the full `IsosterConfig` serialized as JSON strings, one row per field.
- **HDU 3** — `BinTableHDU` named `META`: the same `PARAM`/`VALUE` JSON layout, carrying the remaining top-level keys of the results dict (`lsb_auto_lock*`, `first_isophote_*`, outer-regularization references, and so on).

This layout avoids `HIERARCH` warnings that occurred when config was written as FITS header keywords. Files written by older versions (config in header keywords, no `CONFIG` extension) are still readable, but the reader returns `config=None` for them — no header-keyword reconstruction is performed.

```python
from isoster import isophote_results_to_fits, isophote_results_from_fits

# Save
isophote_results_to_fits(results, "outputs/galaxy_isophotes.fits")

# Load
loaded = isophote_results_from_fits("outputs/galaxy_isophotes.fits")
```

### ASDF

ASDF (Advanced Scientific Data Format) is supported as an optional alternative. It preserves Python types natively and avoids FITS column-type limitations.

Install the optional dependency:

```bash
uv sync --extra asdf
```

Usage:

```python
from isoster import isophote_results_to_asdf, isophote_results_from_asdf

# Save to ASDF (requires the `asdf` extra)
isophote_results_to_asdf(results, 'galaxy.asdf')

# Load from ASDF
loaded = isophote_results_from_asdf('galaxy.asdf')
```

### Astropy table export

- `isophote_results_to_astropy_tables`: returns the isophote list as a single `astropy.table.Table` for downstream analysis without writing to disk.

## Output Reference

`fit_image()` returns a result dict with two mandatory keys and optional metadata keys. Each entry in `results["isophotes"]` is a dict with the fields described below.

### Top-Level Result Dict

| Key | Type | Always Present | Description |
|-----|------|----------------|-------------|
| `isophotes` | list[dict] | Yes | Per-isophote results, sorted by ascending SMA |
| `config` | `IsosterConfig` | Yes | The configuration object used for the fit |
| `first_isophote_failure` | bool | Only when `True` | First N isophotes all failed, and the moment rescue too (see [First Isophote Robustness](#first-isophote-robustness)) |
| `first_isophote_moment_rescue` | bool | Only when `True` | The first ring was fitted from the image's second moments after every other attempt failed (1.6.0) |
| `first_isophote_retry_log` | list[dict] | Only when retries ran | Detailed log of retry attempts when `max_retry_first_isophote > 0`; moment-rescue attempts carry `method="second_moments"` |
| `sampling_switch_sma` | float or None | Only when `sampling_interpolation="cubic"` (the default) | Radius at which the optional noise-driven switch from cubic to bilinear ring reads fired; `None` when the switch is off or never fired. In forced mode, the value carried by the template |
| `lsb_auto_lock` | bool | Only when `lsb_auto_lock=True` | Echoes that automatic LSB geometry lock was used |
| `lsb_auto_lock_sma` | float or None | Only when `lsb_auto_lock=True` | SMA at which the lock committed; `None` if the detector never triggered |
| `lsb_auto_lock_anchor_sma` | float or None | Only when `lsb_auto_lock=True` | SMA of the true geometry anchor (the last clean isophote before the debounce streak, whose geometry the lock froze to); `None` if never committed |
| `lsb_auto_lock_count` | int | Only when `lsb_auto_lock=True` | Number of outward isophotes fit under locked geometry |
| `use_outer_center_regularization` | bool | Only when `use_outer_center_regularization=True` | Echoes that the outer regularization was used. It adds no other key |

### Per-Isophote Fields: Always Present

These fields are included in every isophote dict regardless of configuration, with two exceptions: the central-pixel row has no `use_eccentric_anomaly`, and a ring that stops with code 1 before any iteration completed carries only the geometry, `intens`, `rms`, `intens_err`, `intens_err_with_geometry` (all `NaN`), `usable_fraction`, the aperture fields, `stop_code`, `niter` and `minor_axis_below_one_pixel` (with `debug=True` also the debug columns, all `NaN` except `ndata` and `nflag`).

| Field | Type | Description |
|-------|------|-------------|
| `sma` | float | Semi-major axis length (pixels) |
| `x0` | float | Center x-coordinate (pixels) |
| `y0` | float | Center y-coordinate (pixels) |
| `eps` | float | Ellipticity (0 ≤ eps < 1) |
| `pa` | float | Position angle (radians, 0 ≤ pa < π) |
| `intens` | float | Average of the samples left after clipping: the mean (inverse-variance weighted with a variance map) or, with `integrator='median'`, the median (1.6.0; the constant term of the harmonic fit before, now `intens_fit_intercept` in the debug output) |
| `rms` | float | RMS scatter of intensity residuals |
| `intens_err` | float | Intensity uncertainty: rms/√N without a variance map (×√(π/2) for the median; rms floored at `sigma_bg` when that is set), the error of the weighted mean `1/√(Σ 1/σ²)` with one (the median's own error under the median integrator) |
| `intens_err_with_geometry` | float | Error of `intens` at fixed sma that matches its actual scatter over noise draws (1.6.0). It adds what `intens_err` leaves out: neighbouring samples share pixels through the interpolation, and the ellipse is refitted to the same noise. Use it for error bars on a profile; see "Which intensity error to use" below. Fixed-geometry part only in forced photometry and when the geometry is fixed or locked; `NaN` with fewer than six samples, and on the central pixel without a variance map |
| `usable_fraction` | float | Share of the ring behind `intens` (1.6.0): samples kept after masking, the image edge and clipping over the `max(64, int(2π·sma))` sample positions of the full ring. Clipped samples count as unusable. 1.0 (or 0.0 when unusable) for the central pixel |
| `x0_err` | float | Center x uncertainty (0.0 when `compute_errors=False`) |
| `y0_err` | float | Center y uncertainty (0.0 when `compute_errors=False`) |
| `eps_err` | float | Ellipticity uncertainty (0.0 when `compute_errors=False`) |
| `pa_err` | float | Position angle uncertainty (0.0 when `compute_errors=False`) |
| `tflux_e` | float | Total flux within elliptical aperture (NaN unless `full_photometry=True` or `debug=True`) |
| `tflux_c` | float | Total flux within circular aperture (NaN unless `full_photometry=True` or `debug=True`) |
| `npix_e` | int | Pixel count in elliptical aperture (0 unless `full_photometry=True` or `debug=True`) |
| `npix_c` | int | Pixel count in circular aperture (0 unless `full_photometry=True` or `debug=True`) |
| `stop_code` | int | Fitting termination status (see [Stop Codes](#stop-codes-canonical-reference)) |
| `niter` | int | Number of iterations performed |
| `use_eccentric_anomaly` | bool | Whether eccentric anomaly sampling was used |
| `minor_axis_below_one_pixel` | bool | `sma * (1 - eps) < 1` px (1.6.0): the ring is too thin to resolve the light across its minor axis, and its eps is biased low (see [Very flat (edge-on) galaxies](#very-flat-edge-on-galaxies)). Always `True` on the central pixel; `False` where eps is `NaN` |

The central pixel (sma=0) and every forced-photometry row additionally include:

| Field | Type | Description |
|-------|------|-------------|
| `valid` | bool | Central pixel: whether it is unmasked, finite and within image bounds. Forced row: whether the ring had at least 6 usable samples (1.6.0; any usable sample before) |

The central pixel is the image value at the pixel nearest the centre of the innermost accepted ring (stop code 0, 1 or 2, or any ring with `permissive_geometry=True`; 1.6.0; before, the pixel under the starting centre), or at the given centre with `fix_center=True`. Its `x0` and `y0` say which pixel was read.

#### Which intensity error to use

`intens_err` is the photutils error: the scatter of the ring's samples divided by √N, or the error of the weighted mean of a variance map. It assumes that the samples are independent and that the ellipse is known. Neither holds. Neighbouring samples are less than a pixel apart and blend the same pixels, and the fit moves the ellipse in response to the same noise that moves the average. Over 200 noise draws of a Sersic mock, `intens_err` is 0.36–0.57 of the actual scatter of `intens` at fixed sma on complete, star-masked and edge-cut rings, 0.16–0.26 with a quarter of the image masked and 0.05–0.08 with half masked. `intens_err_with_geometry` is 1.02–1.19 of it in all those cases, for bilinear and cubic reads, the mean and the median, with and without a variance map (`docs/03-algorithm.md`, "Intensity error with the geometry refit").

- For error bars on a surface-brightness profile, and for anything that compares rings or galaxies, use `intens_err_with_geometry`.
- Use `intens_err` to compare with photutils or IRAF `ellipse`, which report it.
- The two differ most on masked rings, where the fitted centre is poorly constrained.
- The QA figures (`plot_qa_summary`, `plot_qa_summary_extended`, `plot_comparison_qa_figure`, `plot_qa_summary_mb`) draw `intens_err` (`intens_err_<b>`) as the error bars of the surface-brightness panel; plot `intens_err_with_geometry` yourself for a publication figure.

Without a variance map the noise level comes from the ring's own residuals, so unresolved structure (a steep core, bars, arms) counts as noise: the error is then too large, not too small. Correlated pixel noise, as in resampled coadds, is not modelled and makes both columns too small.

Where `intens_err_with_geometry` is too large (60 noise draws per case, 1.6.0; `outputs/benchmark_prepaper_fixes/u7/item9/`):

- **Rings inside about 3 px.** The geometry part assumes a converged, well-constrained ellipse, which a ring of a few pixels is not. Without a variance map it reads up to 8.09 times the actual scatter with cubic reads (sma 1.5) and 61.4 times with bilinear reads (sma 0.5); the median over rings below 3 px is 43 times on a 201-px Sersic mock, and 17 times with half the image masked and the median integrator.
- **Edge-cut rings.** On a galaxy cut by the image edge, the ratio grows outward from 1.10–1.15 at sma 21–26 to 4.43 and 10.2 at sma 38 and 42 with in-loop ISOFIT harmonics, and to 1.66 at sma 42 with the default fit.
- **Thin galaxies in eccentric anomaly** (eps 0.8): 3.98 times at the median over sma 3–30.
- **Median integrator with half the image masked**: 1.65 times beyond sma 30.

In all these cases the column errs on the large side (conservative), not the small side.

### Per-Isophote Fields: Higher-Order Harmonics

Present when `compute_deviations=True` or `simultaneous_harmonics=True`. For each order *n* in `harmonic_orders` (default `[3, 4]`):

| Field | Type | Description |
|-------|------|-------------|
| `a{n}` | float | Sine harmonic coefficient (normalized by sma × \|gradient\|) |
| `b{n}` | float | Cosine harmonic coefficient (normalized by sma × \|gradient\|) |
| `a{n}_err` | float | Uncertainty in `a{n}`; too small, see "The harmonic errors are too small" below |
| `b{n}_err` | float | Uncertainty in `b{n}`; same caution |

With the default `harmonic_orders=[3, 4]`, this produces: `a3`, `b3`, `a3_err`, `b3_err`, `a4`, `b4`, `a4_err`, `b4_err`.

**When a value is 0.0.** In regular fitting, harmonics are reported only for rings with stop code 0 or 2 whose relative gradient error is within `maxgerr` (1.2.0); every other ring, and the central pixel, stores 0.0 for `a{n}`, `b{n}` and their errors. A measured harmonic never has a zero error, so the error columns tell the two apart. With `simultaneous_harmonics=True` and `isofit_mode='original'` the columns are filled only when `compute_deviations=True`. The values are measured on the samples and gradient of the best iteration, the one whose geometry and intensity the ring reports (1.2.4). Forced photometry uses `NaN`, not 0.0, for an unmeasured harmonic and does not apply the `maxgerr` rule.

**Normalization convention.** Stored `a{n}`/`b{n}` are the raw harmonic amplitudes divided by `sma × |gradient|` (absolute value of the radial intensity gradient), making them dimensionless fractional-radius perturbations. This coincides with the Bender et al. form `-A_n/(a · dI/da)` because the gradient is always negative where harmonics are stored: since 1.4.0 a ring whose harmonic gradient is not a finite negative number (for example a rising profile in the LSB regime) stores no harmonics (0.0 in a free fit, `NaN` in forced photometry), so no stored value has the opposite sign to the Bender form. Since 1.4.0 the gradient of this division is measured for the purpose: a centred difference between the rings at `sma / (1 + astep)` and `sma * (1 + astep)` on the reported ellipse (debug column `grad_harmonic`), not the fit's own one-sided gradient (`grad`). Up to 1.3.0, and in photutils and IRAF `ellipse`, the one-sided gradient is used, which is too shallow on a profile that flattens outward: the harmonics came out 13 % too large at the effective radius of a de Vaucouleurs profile and more further out. isoster's values are therefore smaller than photutils' on the same image, by `grad / grad_harmonic` per ring (no fixed factor). A ring whose harmonic gradient cannot be measured stores 0.0 (free fit) or `NaN` (forced photometry). Multi-band fits do the same per band since 1.5.0 (debug column `grad_harmonic_<b>`; see [Multi-band](10-multiband.md)). See "Gradient of the harmonic normalization" in the algorithm notes.

**The harmonic errors are too small.** `a{n}_err` and `b{n}_err` treat the samples of a ring as independent. They are not: neighbouring samples are interpolated from the same pixels, so their noise is correlated, and the scatter of the ring understates the noise of the pixels. Over 220 noise draws of an exponential galaxy fitted without a variance map (`astep = 0.15`, orders 3 and 4), the median reported error divided by the actual scatter of the coefficient was

| Semi-major axis | Reported error / actual scatter |
|---|---|
| 5.7 to 7.6 px | 0.50 to 0.66 |
| 8.7 to 53 px | mostly 0.73 to 0.87 |

A coefficient quoted at 3σ is therefore closer to 2.4σ, and to about 1.6σ on the smallest of these rings. With a variance map (400 draws, uniform and photon noise) the ratio was 0.72 to 0.85 at 5.7 to 7.6 px and 0.86 to 1.00 further out. The coefficients themselves are not affected: planted harmonics are recovered to about 1e-4. Before you call a harmonic significant, divide its error by the ratio above, or measure the scatter on noise draws of your own data. The noise of a resampled coadd is correlated between pixels as well, which makes the reported errors smaller still. The multi-band harmonic errors rest on the same assumption; their ratio has not been measured. `intens_err_with_geometry` does account for shared pixels.

**The geometry errors are too small on the smallest rings.** In the same test the reported errors of `x0`, `y0`, `eps` and `pa` were 0.56 to 0.79 of the actual scatter at 5.7 to 7.6 px without a variance map (0.71 to 0.97 with one), 0.8 to 1.0 at 8.7 to 13 px, and about right or up to 1.25 times too large beyond (1.45 with a map). Version 1.7.0 gives the same errors.

### Per-Isophote Fields: Curve of Growth

Present only when `compute_cog=True` (regular fitting mode only).

| Field | Type | Description |
|-------|------|-------------|
| `cog` | float | Cumulative flux from center to this SMA |
| `cog_annulus` | float | Flux in the annulus between previous and current SMA |
| `area_annulus` | float | Area this ring adds beyond the largest ellipse inside it (never negative) |
| `flag_cross` | bool | True when the previous (inner) isophote is not entirely inside this one: the two ellipses intersect, or do not enclose one another. Computed from centre, ellipticity and position angle. A diagnostic of the fitted rings; it does not constrain the fit. |
| `flag_negative_area` | bool | The ellipse area decreases from the previous ring to this one (geometry divergence indicator) |
| `flag_cog_interpolated` | bool | The ring had no finite intensity; the curve used one interpolated in SMA between its measured neighbours, or, for a ring inside the first measured ring (a masked central pixel, a failed inner ring), that ring's intensity, a flat core (1.6.0). Rings beyond the last measured ring stay `NaN` and are not flagged |

### Per-Isophote Fields: Automatic LSB Geometry Lock

Present on every isophote when `lsb_auto_lock=True`. Inward isophotes and the central pixel always carry `False` (the lock only engages during outward growth); the uniform schema keeps FITS round-trips exact.

| Field | Type | Description |
|-------|------|-------------|
| `lsb_locked` | bool | `True` if this isophote was fit under locked geometry (post-transition), `False` otherwise |
| `lsb_auto_lock_anchor` | bool | `True` on the **committing trigger** row — the first locked isophote, where the lock was committed — and `False` elsewhere. Despite the name this is *not* the isophote whose geometry was frozen: that one is identified by the top-level `lsb_auto_lock_anchor_sma`, and is the last clean isophote *before* the debounce streak. Useful as a marker in QA overlays |

### Per-Isophote Fields: Debug Diagnostics

Present only when `debug=True`. Enabling debug mode also populates the `tflux_*`/`npix_*` aperture photometry fields (equivalent to `full_photometry=True`).

| Field | Type | Description |
|-------|------|-------------|
| `ndata` | int | Number of valid (unmasked, unclipped) sample points |
| `nflag` | int | Number of sigma-clipped sample points (masked points are removed before counting) |
| `intens_err_fixed_geometry` | float | The part of `intens_err_with_geometry` that remains when the ellipse is held fixed: shared pixels only (1.6.0) |
| `intens_fit_intercept` | float | Constant term `I0` of the harmonic fit of the reported iteration (the reported `intens` before 1.6.0); equals `intens` on a complete ring under OLS, extrapolates over the missing arc on a partial one. NaN for the central pixel and forced rows |
| `grad` | float | Radial intensity gradient dI/da used by the fit (one-sided, outward) |
| `grad_error` | float | Gradient uncertainty |
| `grad_r_error` | float | Relative gradient error (grad_error / |grad|) |
| `grad_harmonic` | float | Centred gradient that normalizes `a{n}`, `b{n}` (1.4.0); NaN where the harmonics are not measured |

### Config Flags and Output Control

| Config Flag | Effect on Output |
|-------------|-----------------|
| `compute_errors` | When `False`, the geometry errors (`x0_err`, `y0_err`, `eps_err`, `pa_err`) are set to 0.0; `intens_err` and the harmonic errors are still computed |
| `compute_deviations` | When `True`, adds `a{n}`, `b{n}`, `a{n}_err`, `b{n}_err` fields |
| `simultaneous_harmonics` | When `True`, also adds harmonic fields (fitted jointly during iteration; with `isofit_mode='original'` they are filled only when `compute_deviations=True`) |
| `full_photometry` | When `True`, populates `tflux_e`, `tflux_c`, `npix_e`, `npix_c` with computed values |
| `compute_cog` | When `True`, adds CoG fields (regular fitting mode only) |
| `debug` | When `True`, adds diagnostic fields and implicitly enables `full_photometry` |
| `harmonic_orders` | Controls which harmonic orders produce `a{n}`/`b{n}` fields (default `[3, 4]`) |

### Filtering by Stop Code

```python
good = [iso for iso in results["isophotes"] if iso["stop_code"] == 0]
usable = [iso for iso in results["isophotes"] if iso["stop_code"] in {0, 1, 2}]
failed = [iso for iso in results["isophotes"] if iso["stop_code"] < 0]
```

## QA Figures and Benchmark Comparisons

Use `isoster.plot_qa_summary()` or
`isoster.plot_comparison_qa_figure()` when auditing a fit visually.
The public QA standard is documented in `docs/06-qa-functions.md`:
figures should use the same persisted profile/model artifacts that feed
metrics, show image/model/residual context, keep profile-axis
conventions consistent, and display stop-code or quality-state markers
where available.

For cross-arm or cross-tool campaigns, use the exhausted benchmark
guide in `docs/09-exhausted-benchmark.md`. The benchmark separates
within-tool `composite_score` from cross-tool `cross_tool_score`:
within-tool rankings may include method-specific health terms, while
cross-tool rankings use tool-neutral residual and runtime terms.

Surface-brightness QA defaults to `log10`/magnitude behavior. Use
`sb_profile_scale="asinh"` when low-S/N outskirts, zero crossings, or
negative-intensity samples need to remain visible. With a photometric
zeropoint and pixel scale, the calibrated asinh profile matches the
log10 magnitude profile at high S/N and shows a dashed `I = 0`
reference line.

## Troubleshooting

- Too many `stop_code=1`: look for unmasked contaminants and inspect the clipping settings (`fflag`, `sclip`, `nclip`); masked pixels do not count toward this limit.
- Many `stop_code=-1` outward: reduce `maxsma` or relax `maxgerr` after validation.
- Many `stop_code=3`: increase `minsma` and inspect masked/edge regions.
- Unstable high-ellipticity fits: enable `use_eccentric_anomaly=True`.

## Stop Codes (Canonical Reference)

This section is the canonical stop-code reference for the current `isoster` implementation.

### Code Table

| Code | Current Meaning | Primary Trigger in Core Code | Typical Action |
|---|---|---|---|
| `0` | Success | Converged fit, or successful forced extraction | Keep |
| `1` | Too many sigma-clipped samples | `actual_points < total_points * (1.0 - fflag)`, both counted after masked samples are removed | Mask the contaminant or adjust clipping; treat cautiously |
| `2` | Max-iteration fallback | Reached `maxit` without convergence criterion | Keep with caution; geometry is best-so-far |
| `3` | Ran out of usable samples | An iteration kept `< 6` samples after masking, the image edge and clipping, or its harmonic solve was singular (1.6.0); the ring stops there. The code says how the ring ended, not that the reported row is short of samples: see the note below | Discard this radius |
| `-1` | Gradient failure | Gradient checks fail (or zero gradient) | Treat as boundary/failure |

### Notes by Path

- Regular mode (`fit_isophote`) emits `0`, `1`, `2`, `3`, `-1`.
- **What a code-3 row reports** (C18, 1.6.0). The trial ellipse of a later iteration can
  walk into a mask or off the image after an earlier iteration had become the best one.
  The row then reports that earlier iteration: a finite `intens`, its own `ndata` (at
  least 6; debug output) and `usable_fraction`. Without such an iteration the row is NaN,
  and its `usable_fraction` is the share of the ring that was usable when the ring
  stopped. Measured on single-band Sersic mocks whose rings run into masks or the image
  edge (`outputs/benchmark_prepaper_fixes/u3/e_stop3_quality.py`, 197 code-3 rows with an
  intensity), these rows lie a median 7.4 % from the true intensity (converged rows 0.71 %,
  code-2 rows at similar radii 12.3 %) and a median 238 error bars away (converged rows
  7.0): their geometry is a snapshot of a fit that was still moving and their `intens_err`
  does not know it. The label was therefore kept as a failure code; it is not one of the
  acceptable codes that seed the next ring.
- In regular `fit_image` growth, stop codes `0`, `1`, and `2` are treated as acceptable for outward/inward propagation.
- `fit_central_pixel` emits `0` for a usable center and `-1` for a masked, non-finite or out-of-image center.
- Forced extraction (`extract_forced_photometry`) emits `0` or `3`. Since 1.6.0 it applies
  the free fit's rule: fewer than six usable samples after clipping give `3` and
  `valid=False`; the ring's statistic is still reported, its harmonics are `NaN`, and a
  single sample has `intens_err=NaN`.

### Gradient-Failure Detail (`-1`)

In outward fitting (`going_inwards=False`), gradient quality checks are applied with a two-strike rule:

- first exceedance sets an internal flag (`lexceed=True`),
- second exceedance sets stop code `-1`.

A direct `gradient == 0` also produces `-1`.

### Minimal Filtering Patterns

```python
good = [iso for iso in results["isophotes"] if iso["stop_code"] == 0]
usable = [iso for iso in results["isophotes"] if iso["stop_code"] in {0, 1, 2}]
failed = [iso for iso in results["isophotes"] if iso["stop_code"] < 0]
```

## Related Docs

- `docs/04-architecture.md`
- `docs/03-algorithm.md`
- `docs/06-qa-functions.md`
- `docs/09-exhausted-benchmark.md`
