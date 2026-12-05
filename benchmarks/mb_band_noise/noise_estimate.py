"""Accuracy and cost of the per-band noise estimate of ``band_noise_normalization`` (1.7.0).

Three parts, each printed as a table:

1. Mocks (the scenarios of ``accuracy_mocks.py``, seed 0): the subsampled estimate the fit
   uses against the whole-image value and the injected sky noise, without maps (second
   differences) and with the true maps (root median variance).
2. SGA-2020 demo cutouts (``SGA_ISOSTER_ROOT``, a few galaxies, g, r, z): subsampled
   against whole-image estimates, the image estimate against the map estimate, and the
   ratio of two bands' scales (the only thing the fit uses) by either route.
3. Cost per band of the subsampled and whole-image estimates on 256^2 to 4000^2 images,
   median of repeated calls.

Usage, from the isoster checkout under test::

    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020
    uv run --extra dev python benchmarks/mb_band_noise/noise_estimate.py [n_sga_galaxies]
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "prepaper_fixes"))

import accuracy_mocks  # noqa: E402

import isoster  # noqa: E402
from isoster.multiband.band_noise_mb import second_difference_noise, variance_map_noise  # noqa: E402

SGA_BANDS = ("g", "r", "z")


def mocks():
    print("== 1. mocks (seed 0): estimate / reference")
    header = f"{'scenario':<16}{'band':<5}{'sky':>9}{'sub/full':>10}{'sub/sky':>9}{'map sub/full':>14}{'map/sky':>9}"
    print(header)
    for scenario in accuracy_mocks.SCENARIOS:
        images, variances, masks, sky = accuracy_mocks.build(scenario, 0)
        for index, band in enumerate("gr"):
            image = images[index].copy()
            variance = variances[index].copy()
            if masks is not None:
                image[masks[index]] = np.nan  # as the driver's stack holds masked pixels
                variance[masks[index]] = np.nan
            sub = second_difference_noise(image)
            full = second_difference_noise(image, sites=None)
            map_sub = variance_map_noise(variance)
            map_full = variance_map_noise(variance, sites=None)
            print(
                f"{scenario:<16}{band:<5}{sky[index]:>9.4g}{sub / full:>10.4f}{sub / sky[index]:>9.4f}"
                f"{map_sub / map_full:>14.4f}{map_sub / sky[index]:>9.4f}"
            )


def sga(n_galaxies):
    root = os.environ.get("SGA_ISOSTER_ROOT")
    if not root:
        print("\n== 2. SGA: skipped (SGA_ISOSTER_ROOT is not set)")
        return
    from run_fit_sets import MB_SGA_SUBDIR, load_sga_band, load_sga_geometry, mb_sga_galaxies

    galaxies = mb_sga_galaxies(Path(root))
    galaxies = galaxies[:: max(1, len(galaxies) // n_galaxies)][:n_galaxies]
    print(f"\n== 2. SGA-2020 demo cutouts ({len(galaxies)} galaxies, mask and invvar of each band)")
    print(
        f"{'galaxy':<24}{'band':<5}{'shape':>11}{'image sub/full':>15}{'map sub/full':>13}{'image/map':>10}"
        f"{'ratio to r: image':>18}{'map':>8}"
    )
    worst = dict(image=0.0, map=0.0)
    for galaxy in galaxies:
        folder = Path(root) / MB_SGA_SUBDIR / galaxy
        estimates = {}
        for band in SGA_BANDS:
            image, variance = load_sga_band(folder, galaxy, band)
            mask, _, _ = load_sga_geometry(folder, galaxy, image.shape)
            image = image.copy()
            image[mask | ~np.isfinite(image)] = np.nan
            variance = np.where(mask | ~np.isfinite(variance) | (variance <= 0), np.nan, variance)
            estimates[band] = dict(
                shape=image.shape,
                image_sub=second_difference_noise(image),
                image_full=second_difference_noise(image, sites=None),
                map_sub=variance_map_noise(variance),
                map_full=variance_map_noise(variance, sites=None),
            )
        for band in SGA_BANDS:
            e, r = estimates[band], estimates["r"]
            image_ratio = e["image_sub"] / e["image_full"]
            map_ratio = e["map_sub"] / e["map_full"]
            worst["image"] = max(worst["image"], abs(image_ratio - 1.0))
            worst["map"] = max(worst["map"], abs(map_ratio - 1.0))
            print(
                f"{galaxy:<24}{band:<5}{'x'.join(map(str, e['shape'])):>11}{image_ratio:>15.4f}{map_ratio:>13.4f}"
                f"{e['image_sub'] / e['map_sub']:>10.3f}{e['image_sub'] / r['image_sub']:>18.3f}"
                f"{e['map_sub'] / r['map_sub']:>8.3f}"
            )
    print(f"largest |subsample / whole image - 1|: image {worst['image']:.4f}, map {worst['map']:.4f}")


def cost():
    print("\n== 3. cost per band (median of 15 calls), ms")
    print(f"{'image':>11}{'image sub':>11}{'image full':>12}{'map sub':>9}{'map full':>10}{'divide':>8}")
    random = np.random.default_rng(0)
    for size in (256, 801, 2000, 4000):
        image = random.normal(0.0, 1.0, (size, size))
        variance = np.full((size, size), 1.0)
        timings = {}
        for name, call in (
            ("image sub", lambda: second_difference_noise(image)),
            ("image full", lambda: second_difference_noise(image, sites=None)),
            ("map sub", lambda: variance_map_noise(variance)),
            ("map full", lambda: variance_map_noise(variance, sites=None)),
            ("divide", lambda: np.divide(image, 1.7, out=image)),
        ):
            repeats = 3 if "full" in name and size >= 2000 else 15
            call()
            samples = []
            for _ in range(repeats):
                started = time.perf_counter()
                call()
                samples.append(time.perf_counter() - started)
            timings[name] = 1e3 * float(np.median(samples))
        print(
            f"{size:>5}x{size:<5}{timings['image sub']:>11.2f}{timings['image full']:>12.1f}"
            f"{timings['map sub']:>9.2f}{timings['map full']:>10.1f}{timings['divide']:>8.2f}"
        )


if __name__ == "__main__":
    print(f"isoster {isoster.__version__} at {isoster.__file__}")
    mocks()
    sga(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    cost()
