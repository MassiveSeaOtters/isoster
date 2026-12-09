"""What the cubic ring read costs and changes in a multi-band fit (``docs/10-multiband.md``, item 14).

Four measurements, all on the PSF-convolved n = 2 Sersic fixture of
``tests/multiband/test_sampling_interpolation_mb.py`` (300 x 300 px, Gaussian PSF sigma
1.5 px, peak 1000, noise sigma 1, geometry of that test):

1. **Agreement.** A two-band stack of one image fitted jointly against the single-band fit
   of that image: relative difference of the ring intensities (``intens_r`` against
   ``intens``, rings with stop code 0 on both sides). With the cubic read on both sides,
   and with the multi-band read bilinear while the single-band one is cubic (what a band
   inside a stack and the same band fitted alone gave before multi-band reads followed
   ``sampling_interpolation``, 1.1.1).
2. **Prefilter.** ``sampling_mb.prepare_sampling_stack`` (cubic) for 2 and 5 bands of
   500 x 500 px, and the single-band ``sampling.prepare_sampling_image`` of one band.
3. **Whole fits.** Single-band ``fit_image`` and ``fit_image_multiband`` with 2 and 5
   bands (copies of the fixture with independent noise), bilinear against cubic read,
   default settings otherwise.
4. **One ring read.** The compiled stack kernels ``cubic_sample_stack`` and
   ``bilinear_sample_stack`` on one ring of ``max(64, 2 pi sma)`` samples, 2 and 5 bands.

Timings: one untimed call of each case first; whole fits in rounds, each round running
every case once in alternating order, median per case and median of the per-round
cubic / bilinear ratios; prefilter and ring reads, median over repeated calls.

Usage::

    uv run python benchmarks/multiband_speed/cubic_read_cost.py [--rounds 15]
"""

import argparse
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import isoster
from isoster import fit_image, numba_kernels
from isoster.config import IsosterConfig
from isoster.multiband import IsosterConfigMB, fit_image_multiband
from isoster.multiband.numba_kernels_mb import bilinear_sample_stack, cubic_sample_stack
from isoster.multiband.sampling_mb import prepare_sampling_stack
from isoster.numba_kernels import compute_ellipse_coords
from isoster.sampling import prepare_sampling_image

REPO_ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = dict(x0=150.0, y0=150.0, eps=0.25, pa=0.5, sma0=10.0, maxsma=120.0)
BAND_NAMES = ("g", "r", "i", "z", "y")


def sersic_image(h=300, w=300, n=2.0, re=20.0, eps=0.3, pa=0.6, peak=1000.0, psf_sigma=1.5, noise=1.0, seed=0):
    """The fixture of ``tests/multiband/test_sampling_interpolation_mb.py``, ``_sersic_image``."""
    y, x = np.mgrid[:h, :w]
    dx, dy = x - w / 2.0, y - h / 2.0
    xr = dx * np.cos(pa) + dy * np.sin(pa)
    yr = -dx * np.sin(pa) + dy * np.cos(pa)
    r = np.sqrt(xr**2 + (yr / (1.0 - eps)) ** 2)
    bn = 2.0 * n - 1.0 / 3.0
    image = gaussian_filter(peak * np.exp(-bn * ((r / re) ** (1.0 / n) - 1.0)), psf_sigma)
    return image + np.random.default_rng(seed).normal(0.0, noise, image.shape)


def converged_intensities(result, key):
    return {round(float(iso["sma"]), 6): float(iso[key]) for iso in result["isophotes"] if iso["stop_code"] == 0}


def relative_difference(reference, other):
    common = sorted(set(reference) & set(other))
    values = np.array([(other[s] - reference[s]) / reference[s] for s in common])
    return len(common), float(np.sqrt(np.mean(values**2))), float(np.max(np.abs(values)))


def single_fit(image, interpolation):
    return fit_image(image, None, IsosterConfig(**GEOMETRY, sampling_interpolation=interpolation))


def multi_fit(images, interpolation):
    bands = list(BAND_NAMES[: len(images)])
    config = IsosterConfigMB(bands=bands, reference_band=bands[-1], **GEOMETRY, sampling_interpolation=interpolation)
    return fit_image_multiband(images, None, config)


def agreement():
    image = sersic_image()
    single = {kind: converged_intensities(single_fit(image, kind), "intens") for kind in ("bilinear", "cubic")}
    multi = {kind: converged_intensities(multi_fit([image, image], kind), "intens_r") for kind in ("bilinear", "cubic")}
    print("\n1. Two-band stack of one image against the single-band fit of that image (rings with stop code 0)")
    print("   multi-band read   single-band read   rings   RMS relative difference   largest")
    for multi_kind, single_kind in (("cubic", "cubic"), ("bilinear", "bilinear"), ("bilinear", "cubic")):
        rings, rms, largest = relative_difference(single[single_kind], multi[multi_kind])
        print(
            f"   {multi_kind:16s}  {single_kind:16s}  {rings:5d}   {100 * rms:10.5f} %             {100 * largest:8.5f} %"
        )


def median_call_seconds(function, repeats):
    function()
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        times.append(time.perf_counter() - started)
    return float(np.median(times))


def prefilter(repeats):
    print(f"\n2. Cubic prefilter of 500 x 500 px bands (median of {repeats} calls)")
    bands = [sersic_image(h=500, w=500, seed=10 + b) for b in range(5)]
    seconds = median_call_seconds(lambda: prepare_sampling_image(bands[0], "cubic"), repeats)
    print(f"   single band (sampling.prepare_sampling_image)      {seconds * 1e3:7.2f} ms")
    for n_bands in (2, 5):
        stack = np.stack(bands[:n_bands]).astype(np.float64)
        seconds = median_call_seconds(lambda: prepare_sampling_stack(stack, "cubic"), repeats)
        print(f"   {n_bands} bands (sampling_mb.prepare_sampling_stack)     {seconds * 1e3:7.2f} ms")


def whole_fits(rounds):
    images = [sersic_image(seed=b) for b in range(5)]
    cases = []
    for label, function in (
        ("single-band", lambda kind: single_fit(images[0], kind)),
        ("B=2", lambda kind: multi_fit(images[:2], kind)),
        ("B=5", lambda kind: multi_fit(images[:5], kind)),
    ):
        for kind in ("bilinear", "cubic"):
            cases.append((label, kind, function))
    for _, kind, function in cases:
        function(kind)
    times = {(label, kind): [] for label, kind, _ in cases}
    for round_index in range(rounds):
        order = cases if round_index % 2 == 0 else cases[::-1]
        for label, kind, function in order:
            started = time.perf_counter()
            function(kind)
            times[(label, kind)].append(time.perf_counter() - started)
    print(
        f"\n3. Whole fits, 300 x 300 px fixture, {rounds} rounds (median per case; ratio: median of per-round ratios)"
    )
    print("   fit            bilinear     cubic    cubic / bilinear")
    for label in ("single-band", "B=2", "B=5"):
        bilinear, cubic = np.array(times[(label, "bilinear")]), np.array(times[(label, "cubic")])
        print(
            f"   {label:12s}  {np.median(bilinear) * 1e3:7.1f} ms  {np.median(cubic) * 1e3:7.1f} ms   "
            f"{np.median(cubic / bilinear):.3f}"
        )


def ring_reads(calls, blocks):
    print(f"\n4. One ring read, compiled stack kernels (median over {blocks} blocks of {calls} calls)")
    print("   bands    sma   samples   bilinear      cubic    cubic / bilinear")
    images = [sersic_image(seed=b) for b in range(5)]
    for n_bands in (2, 5):
        raw = np.stack(images[:n_bands]).astype(np.float64)
        coefficients, _ = prepare_sampling_stack(raw, "cubic")
        for sma in (10.0, 30.0, 60.0, 120.0):
            n_samples = max(64, int(2.0 * np.pi * sma))
            x, y, _, _ = compute_ellipse_coords(
                n_samples, sma, GEOMETRY["eps"], GEOMETRY["pa"], GEOMETRY["x0"], GEOMETRY["y0"], False
            )
            out = np.empty((n_bands, n_samples))

            def per_call(read):
                read()
                block_times = []
                for _ in range(blocks):
                    started = time.perf_counter()
                    for _ in range(calls):
                        read()
                    block_times.append((time.perf_counter() - started) / calls)
                return float(np.median(block_times))

            bilinear = per_call(lambda: bilinear_sample_stack(raw, y, x, out))
            cubic = per_call(lambda: cubic_sample_stack(coefficients, raw, y, x, out))
            print(
                f"   {n_bands:5d}  {sma:5.0f}   {n_samples:7d}   {bilinear * 1e6:6.2f} us   {cubic * 1e6:6.2f} us   "
                f"{cubic / bilinear:.2f}"
            )


def provenance():
    def git(*arguments):
        try:
            return subprocess.run(
                ["git", "-C", str(REPO_ROOT), *arguments], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    package_clean = not git("status", "--porcelain", "--", "isoster")
    print(f"isoster {isoster.__version__} at {isoster.__file__}; numba available: {numba_kernels.NUMBA_AVAILABLE}")
    print(
        f"git HEAD {git('rev-parse', '--short', 'HEAD')}; package last changed at "
        f"{git('log', '-1', '--format=%h', '--', 'isoster')}; isoster/ without uncommitted changes: {package_clean}"
    )
    print(f"NumPy {np.__version__}; Python {platform.python_version()}; {platform.platform()}; {os.cpu_count()} CPUs")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=15, help="rounds of whole fits")
    parser.add_argument("--repeats", type=int, default=21, help="prefilter calls per case")
    parser.add_argument("--calls", type=int, default=2000, help="ring reads per timing block")
    parser.add_argument("--blocks", type=int, default=9, help="timing blocks per ring-read case")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    provenance()
    print(f"load average at the start: {' '.join(f'{v:.2f}' for v in os.getloadavg())}")
    agreement()
    prefilter(arguments.repeats)
    whole_fits(arguments.rounds)
    ring_reads(arguments.calls, arguments.blocks)
    print(f"\nload average at the end: {' '.join(f'{v:.2f}' for v in os.getloadavg())}")


if __name__ == "__main__":
    main()
