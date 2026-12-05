"""
Per-band noise scales: joint multi-band fits independent of each band's flux units (1.7.0).

Multiplying one band's image by a constant (a change of flux unit) used to move the joint
geometry, because the joint solve and the pooled gradient, convergence scatter and step
damping add up numbers from different bands in their own raw units. With
``IsosterConfigMB.band_noise_normalization=True`` (the default) :func:`fit_image_multiband`
instead:

1. measures each band's noise scale ``s_b`` (:func:`estimate_band_noise`; an image
   estimate leaves out blank runs, areas without data filled with zeros or a constant);
2. divides the band's image by ``s_b`` and its variance map by ``s_b**2``
   (:func:`normalize_band_stacks`), and a per-band ``sigma_bg`` by ``s_b``
   (:func:`noise_unit_sigma_bg`);
3. runs the unchanged fitter on these noise-unit images;
4. multiplies every output column in a band's flux units back by ``s_b``
   (:func:`restore_flux_units`).

Every number the fitter compares across bands is then in units of each band's own noise,
which a change of flux unit does not alter. The pooled columns ``grad``, ``grad_error``
and ``rms`` stay in those noise units (dimensionless).

The design and its evidence are in ``docs/specs/2026-12-05-mb-band-noise-weights.md`` and
``docs/10-multiband.md`` ("Fits independent of each band's flux units").
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from .config_mb import IsosterConfigMB

# The subsampled estimate reads second differences on a regular grid of about this many
# sites per direction (rows and columns), so about twice as many differences in all: a
# relative precision near 1 % for Gaussian noise, at a cost that does not grow with the
# image (see benchmarks/mb_band_noise/README.md for the measured accuracy and cost).
NOISE_SAMPLE_SITES = 10_000
# A subsample with fewer usable differences than this (a mostly masked image) is
# replaced by the whole image.
NOISE_MIN_SAMPLES = 1_000
# 1.4826 * MAD is the standard deviation of Gaussian noise; a second difference
# x[i-d] - 2 x[i] + x[i+d] of independent noise has variance 6 sigma**2 at any spacing d.
MAD_TO_SIGMA = 1.4826
SECOND_DIFFERENCE_SCALE = math.sqrt(6.0)
# Pixels two apart (user decision 2026-12-05): resampled coadds correlate the noise of
# neighbouring pixels, which spacing 1 reads as lower noise. On five southern SGA-2020
# galaxies the image estimate went from 0.74-0.85 of the variance map's value at
# spacing 1 to 0.87-0.99 at spacing 2. The price: the curvature of a steep profile
# leaks in four times as much (benchmarks/mb_band_noise/noise_estimate.py).
SECOND_DIFFERENCE_SPACING = 2
# A stencil whose five pixels x[i-2] .. x[i+2] are all equal is a blank run: an area
# without data filled with zeros or a constant (off a survey footprint). Its second
# difference is exactly zero and would drag the MAD down (s/sigma 0.390 with 39.7 % of
# an image zero-filled), so it is left out. Five pixels rather than the stencil's three,
# because integer images repeat values by chance: on Poisson and rounded-Gaussian mocks
# with noise 0.5-6 counts, dropping identical triplets moved the estimate in 94 of 1,120
# draws (up to a factor 2), dropping runs of five in none. A contiguous blank area loses
# the same stencils either way (benchmarks/mb_band_noise/blank_runs.py).
# Above this fraction of the usable stencils, the estimate warns naming the band.
BLANK_RUN_WARN_FRACTION = 0.10

# How each band's scale was obtained (``result['band_noise_sources']``).
SOURCE_GIVEN = "given"
SOURCE_VARIANCE_MAP = "variance_map"
SOURCE_IMAGE = "image"
SOURCE_FALLBACK = "fallback"

# Output columns in a band's flux units, multiplied back by its noise scale. ``{b}`` is the
# band name. Higher-order harmonics are added when they are stored raw (``harmonics_shared``).
FLUX_UNIT_COLUMNS: Tuple[str, ...] = (
    "intens_{b}",
    "intens_err_{b}",
    "rms_{b}",
    "grad_{b}",
    "grad_error_{b}",
    "grad_harmonic_{b}",
    "tflux_e_{b}",
    "tflux_c_{b}",
    "cog_{b}",
    "cog_annulus_{b}",
)
RAW_HARMONIC_COLUMNS: Tuple[str, ...] = ("a{n}_{b}", "b{n}_{b}", "a{n}_err_{b}", "b{n}_err_{b}")


@dataclass(frozen=True)
class BandNoise:
    """The noise scale of each band, in band order, and how each was obtained."""

    scales: Tuple[float, ...]
    sources: Tuple[str, ...]

    def result_keys(self, bands: Sequence[str]) -> Dict[str, Dict[str, object]]:
        """The two top-level result keys that record the scales (saved in FITS META and ASDF)."""
        return {
            "band_noise_scales": {band: float(scale) for band, scale in zip(bands, self.scales)},
            "band_noise_sources": {band: str(source) for band, source in zip(bands, self.sources)},
        }


def _sample_step(shape: Tuple[int, int], sites: int) -> int:
    """Stride of a regular grid of about ``sites`` points on an image of ``shape``."""
    height, width = shape
    return max(1, math.ceil(math.sqrt(height * width / sites)))


def _stencil_differences(pixels: Sequence[NDArray[np.float64]]) -> Tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Second differences of stencils given as their pixels ``x[i-2] .. x[i+2]``, and which are blank runs."""
    centre = pixels[SECOND_DIFFERENCE_SPACING]
    differences = pixels[0] - 2.0 * centre + pixels[-1]
    # A blank run has a zero difference; continuous noise has none, which skips the test.
    blank = differences == 0.0
    if blank.any():
        for pixel in pixels:
            blank &= pixel == centre  # False wherever a pixel is NaN
    return differences.ravel(), blank.ravel()


def _second_differences(values: NDArray[np.float64], step: int) -> Tuple[NDArray[np.float64], int]:
    """Usable horizontal and vertical second differences on a grid of stride ``step``.

    Each difference ``x[i-2] - 2 x[i] + x[i+2]`` uses three pixels two apart along a
    row (or a column). A difference touching a NaN pixel (masked, blank or off the
    data) is NaN and dropped, so only fully usable stencils count. So is a blank run,
    a stencil whose five pixels ``x[i-2] .. x[i+2]`` are equal (see
    ``BLANK_RUN_WARN_FRACTION``); their number is returned with the differences.
    """
    height, width = values.shape
    span = 2 * SECOND_DIFFERENCE_SPACING
    rows = values[::step]
    columns = values[:, ::step]
    horizontal = _stencil_differences([rows[:, k : width - span + k : step] for k in range(span + 1)])
    vertical = _stencil_differences([columns[k : height - span + k : step] for k in range(span + 1)])
    differences = np.concatenate([horizontal[0], vertical[0]])
    usable = np.isfinite(differences)
    blank = usable & np.concatenate([horizontal[1], vertical[1]])
    return differences[usable & ~blank], int(np.count_nonzero(blank))


def _second_difference_estimate(
    image: NDArray[np.float64], sites: Optional[int] = NOISE_SAMPLE_SITES
) -> Tuple[float, float]:
    """:func:`second_difference_noise`, and the fraction of usable stencils left out as blank runs."""
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 2 * SECOND_DIFFERENCE_SPACING + 1:
        return float("nan"), 0.0
    step = 1 if sites is None else _sample_step(values.shape, sites)
    differences, blank = _second_differences(values, step)
    if differences.size < NOISE_MIN_SAMPLES and step > 1:
        differences, blank = _second_differences(values, 1)
    blank_fraction = blank / (differences.size + blank) if blank else 0.0
    if differences.size == 0:
        return float("nan"), blank_fraction
    centre = np.median(differences)
    scale = float(MAD_TO_SIGMA * np.median(np.abs(differences - centre)) / SECOND_DIFFERENCE_SCALE)
    return scale, blank_fraction


def second_difference_noise(image: NDArray[np.float64], sites: Optional[int] = NOISE_SAMPLE_SITES) -> float:
    """Per-pixel noise of an image from second differences of pixels two apart.

    ``1.4826 * MAD / sqrt(6)`` of the horizontal and vertical second differences
    ``x[i-2] - 2 x[i] + x[i+2]`` (MAD about their median). A second difference cancels
    a locally linear galaxy profile, so the estimate follows the noise rather than the
    light, and it scales exactly with the image. The spacing of 2 reads noise that
    resampling has correlated between neighbouring pixels better than spacing 1 does.
    NaN pixels (the driver's stacks hold masked pixels as NaN) are skipped, and so are
    blank runs, stencils whose five pixels ``x[i-2] .. x[i+2]`` are equal (an area
    without data filled with zeros or a constant). ``sites`` sets the subsample
    (``None``: the whole image); a subsample with fewer than ``NOISE_MIN_SAMPLES``
    usable differences is replaced by the whole image. Returns NaN when no difference
    is usable.

    The curvature of the profile leaks in, so a noise-free image does not give zero: a
    noise-free n = 1.5 Sersic with intensity 300 at r_e = 11 px reads 0.014037, with no
    fallback and no warning. A noise-free mock needs ``band_noise`` or variance maps.
    """
    return _second_difference_estimate(image, sites)[0]


def variance_map_noise(variance: NDArray[np.float64], sites: Optional[int] = NOISE_SAMPLE_SITES) -> float:
    """Square root of the median usable variance of a map, on a strided subsample.

    Usable entries are finite and positive (the driver's stacks hold unusable and
    masked entries as NaN). The subsample has about twice ``sites`` entries, like the
    image estimate; ``None`` reads the whole map, as does a subsample with fewer than
    ``NOISE_MIN_SAMPLES`` usable entries. Returns NaN when no entry is usable.
    """
    values = np.asarray(variance, dtype=np.float64)
    step = 1 if sites is None else _sample_step(values.shape, 2 * sites)

    def usable(stride: int) -> NDArray[np.float64]:
        sample = values[::stride, ::stride].ravel()
        return sample[np.isfinite(sample) & (sample > 0.0)]

    sample = usable(step)
    if sample.size < NOISE_MIN_SAMPLES and step > 1:
        sample = usable(1)
    if sample.size == 0:
        return float("nan")
    return float(np.sqrt(np.median(sample)))


def pixel_spread(image: NDArray[np.float64]) -> float:
    """Fallback scale of a band whose noise cannot be measured: the spread of its pixel values.

    ``1.4826 * MAD`` of the finite pixels about their median; when more than half of
    them are equal (an image without noise on a constant background) the
    root-mean-square deviation from the median instead. Both scale exactly with the
    image, so the fit stays independent of the band's flux units (but not of the
    galaxy's brightness against the noise: the scale is the spread of the light, not of
    the noise). Zero for a constant image, NaN when no pixel is finite.
    """
    values = np.asarray(image, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    centre = np.median(values)
    deviations = np.abs(values - centre)
    spread = float(MAD_TO_SIGMA * np.median(deviations))
    if spread > 0.0:
        return spread
    return float(np.sqrt(np.mean(deviations**2)))


def _usable_scale(value: float) -> bool:
    return bool(np.isfinite(value) and value > 0.0)


def _image_noise(image: NDArray[np.float64], band: str) -> float:
    """:func:`second_difference_noise` of a band's image, warning when many stencils were blank runs.

    Called from :func:`estimate_band_noise` only (``stacklevel`` points at the caller of
    ``fit_image_multiband``).
    """
    scale, blank_fraction = _second_difference_estimate(image)
    if blank_fraction > BLANK_RUN_WARN_FRACTION:
        warnings.warn(
            f"band_noise_normalization: {blank_fraction:.1%} of the usable second-difference stencils of "
            f"band {band!r} lie in runs of five identical pixel values (an area without data filled with "
            "zeros or a constant, or noise finer than the rounding of the pixel values) and were left out "
            "of its noise estimate. Mask such areas, or pass variance maps or band_noise.",
            UserWarning,
            stacklevel=4,
        )
    return scale


def estimate_band_noise(
    image_stack: NDArray[np.float64],
    var_stack: Optional[NDArray[np.float64]],
    config: IsosterConfigMB,
) -> BandNoise:
    """Noise scale ``s_b`` of every band, in the band's own flux units.

    ``config.band_noise`` when given; otherwise :func:`variance_map_noise` of the band's
    map with variance maps, :func:`second_difference_noise` of its image without them
    (with a warning when more than ``BLANK_RUN_WARN_FRACTION`` of its stencils were
    blank runs). When that is zero or not finite (a map without a usable entry; an
    image every stencil of which is masked or blank, or one without noise whose light
    is flat or planar) the scale falls back, with a warning naming the source used, to
    the second differences of the image (with maps), then to :func:`pixel_spread`, then
    to 1.0 (a constant or empty band). Every step but the last scales exactly with the
    band's flux, so only the last makes the fit depend on the band's units.

    ``image_stack`` and ``var_stack`` are the driver's prepared ``(B, H, W)`` stacks, in
    which masked and unusable pixels are NaN.
    """
    given = config.resolved_band_noise()
    scales: List[float] = []
    sources: List[str] = []
    for index, band in enumerate(config.bands):
        if given is not None:
            scales.append(given[band])
            sources.append(SOURCE_GIVEN)
            continue
        image = image_stack[index]
        if var_stack is not None:
            scale, source = variance_map_noise(var_stack[index]), SOURCE_VARIANCE_MAP
        else:
            scale, source = _image_noise(image, band), SOURCE_IMAGE
        if not _usable_scale(scale):
            if var_stack is not None:
                failure = "its variance map has no usable (finite, positive) entry"
                scale, origin = _image_noise(image, band), "the second differences of its image"
            else:
                failure = (
                    "the second differences of its image are not usable (every stencil masked or blank) "
                    "or mostly exactly zero (an image without noise whose light is flat or planar)"
                )
            if not _usable_scale(scale):
                scale, origin = pixel_spread(image), "the spread of its pixel values"
            if _usable_scale(scale):
                consequence = "This scale follows the band's flux units, so the fit stays independent of them."
            else:
                scale, origin = 1.0, "nothing (1.0)"
                consequence = "This scale does not follow the band's flux units, so the fit depends on them."
            source = SOURCE_FALLBACK
            warnings.warn(
                f"band_noise_normalization: the noise of band {band!r} could not be measured: {failure}. "
                f"Its noise scale is {scale:.6g}, taken from {origin}. {consequence} Pass band_noise to set it.",
                UserWarning,
                stacklevel=3,
            )
        scales.append(float(scale))
        sources.append(source)
    return BandNoise(scales=tuple(scales), sources=tuple(sources))


def normalize_band_stacks(
    image_stack: NDArray[np.float64],
    var_stack: Optional[NDArray[np.float64]],
    noise: BandNoise,
) -> None:
    """Divide each band's image by ``s_b`` and its variance map by ``s_b**2``, in place.

    The stacks are the driver's own copies (``prepare_inputs``), never the caller's arrays.
    """
    scales = np.asarray(noise.scales, dtype=np.float64)
    image_stack /= scales[:, None, None]
    if var_stack is not None:
        var_stack /= (scales**2)[:, None, None]


def noise_unit_sigma_bg(config: IsosterConfigMB, noise: BandNoise) -> Optional[List[float]]:
    """``sigma_bg`` of each band in its noise units, ``sigma_b / s_b``, or ``None`` when unset.

    A scalar ``sigma_bg`` is the same raw number in every band, so in noise units it
    differs between bands: the fitter's per-band floor (1.7.0) takes the list.
    """
    sigma = config.resolved_sigma_bg()
    if sigma is None:
        return None
    return [sigma[band] / scale for band, scale in zip(config.bands, noise.scales)]


def flux_unit_columns(band: str, harmonic_orders: Sequence[int], harmonics_raw: bool) -> List[str]:
    """Names of band ``band``'s output columns in its flux units.

    ``harmonics_raw`` adds the higher-order harmonic columns, which are raw intensity
    amplitudes under ``multiband_higher_harmonics`` ``shared`` and ``simultaneous_*``
    (``result['harmonics_shared']``) and Bender-normalised (dimensionless) otherwise.
    """
    names = [template.format(b=band) for template in FLUX_UNIT_COLUMNS]
    if harmonics_raw:
        names += [
            template.format(n=int(order), b=band) for order in harmonic_orders for template in RAW_HARMONIC_COLUMNS
        ]
    return names


def restore_flux_units(
    isophotes: Sequence[Dict[str, object]],
    bands: Sequence[str],
    noise: BandNoise,
    harmonic_orders: Sequence[int],
    harmonics_raw: bool,
) -> None:
    """Multiply every flux-unit column of every row back by its band's noise scale, in place.

    Columns absent from a row are skipped; NaN stays NaN. Everything else (geometry and
    its errors, counts, flags, relative errors, normalized harmonics, and the pooled
    ``grad``, ``grad_error`` and ``rms``, which are in noise units) is left as it is.
    """
    for band, scale in zip(bands, noise.scales):
        names = flux_unit_columns(band, harmonic_orders, harmonics_raw)
        for row in isophotes:
            for name in names:
                if name in row:
                    row[name] = float(row[name]) * scale  # type: ignore[arg-type]
