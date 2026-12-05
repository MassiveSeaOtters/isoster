"""Blank areas filled with a constant, and the image noise estimate (1.7.0 review fix).

An area without data filled with zeros or any constant (off a survey footprint) gives
exactly zero second differences, which pulled the MAD of the image estimate down. The
estimate now leaves out blank runs, stencils whose five pixels ``x[i-2] .. x[i+2]`` are
equal. Three parts, each printed as a table:

1. A noise-2 band (the review's mock: Sersic n 1.5, intensity 300 at r_e 11 px, 121 x 121
   px) with its left columns zero-filled: the estimate with every stencil kept (as
   reviewed), the live estimate, and the estimate with the strip set to NaN (masked).
2. Integer images (Poisson sky, and Gaussian noise rounded to integers on a level of
   1000), noise 0.5 to 6 counts: how often each rule changes the estimate against keeping
   every stencil, dropping identical triplets (the rule first proposed) or runs of five
   (the live rule); and the median estimate over the true noise at 1, 2 and 5 counts.
3. SGA-2020 demo cutouts (``SGA_ISOSTER_ROOT``) with at least 1 % exactly-zero pixels in
   a band, nothing masked: image estimate over the root median map value, with every
   stencil kept, live, and with the zero pixels set to NaN.

Usage, from the isoster checkout under test::

    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020
    uv run --extra dev python benchmarks/mb_band_noise/blank_runs.py
"""

import glob
import os
from pathlib import Path

import numpy as np

import isoster
from isoster.multiband.band_noise_mb import (
    MAD_TO_SIGMA,
    NOISE_SAMPLE_SITES,
    SECOND_DIFFERENCE_SCALE,
    _sample_step,
    second_difference_noise,
    variance_map_noise,
)

SHAPE = (121, 121)
INTEGER_SHAPE = (401, 401)


def estimate_with_rule(image, rule):
    """The image estimate on the live grid with stencils dropped by ``rule``: none, triplet or five."""
    values = np.asarray(image, dtype=np.float64)
    height, width = values.shape
    step = _sample_step(values.shape, NOISE_SAMPLE_SITES)
    rows, columns = values[::step], values[:, ::step]
    pixels = [
        np.concatenate([rows[:, k : width - 4 + k : step].ravel(), columns[k : height - 4 + k : step].ravel()])
        for k in range(5)
    ]
    differences = pixels[0] - 2.0 * pixels[2] + pixels[4]
    keep = np.isfinite(differences)
    compared = {"none": [], "triplet": [0, 4], "five": [0, 1, 3, 4]}[rule]
    if compared:
        keep &= ~np.logical_and.reduce([pixels[k] == pixels[2] for k in compared])
    kept = differences[keep]
    return float(MAD_TO_SIGMA * np.median(np.abs(kept - np.median(kept))) / SECOND_DIFFERENCE_SCALE)


def review_band():
    rng = np.random.default_rng(2)
    y, x = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float64)
    dx, dy = x - (SHAPE[1] - 1) / 2.0 - 0.3, y - (SHAPE[0] - 1) / 2.0 + 0.2
    x_rot, y_rot = dx * np.cos(0.5) + dy * np.sin(0.5), -dx * np.sin(0.5) + dy * np.cos(0.5)
    radius = np.sqrt(x_rot**2 + (y_rot / 0.7) ** 2)
    return 300.0 * np.exp(-(3.0 - 0.327) * ((radius / 11.0) ** (1.0 / 1.5) - 1.0)) + rng.normal(0.0, 2.0, SHAPE)


def zero_fill():
    print("== 1. noise-2 band, left columns zero-filled: estimate / 2.0")
    print(f"{'zero-filled':>12}{'all kept':>10}{'live':>8}{'NaN':>8}")
    band = review_band()
    for columns in (0, 12, 24, 36, 48, 54, 60, 66):
        zero, blank = band.copy(), band.copy()
        zero[:, :columns] = 0.0
        blank[:, :columns] = np.nan
        print(
            f"{columns / SHAPE[1]:>12.1%}{estimate_with_rule(zero, 'none') / 2.0:>10.3f}"
            f"{second_difference_noise(zero) / 2.0:>8.3f}{second_difference_noise(blank) / 2.0:>8.3f}"
        )


def integer_image(kind, sigma, seed):
    rng = np.random.default_rng(seed)
    if kind == "poisson sky":
        return rng.poisson(sigma**2, INTEGER_SHAPE).astype(np.float64)
    return np.round(1000.0 + rng.normal(0.0, sigma, INTEGER_SHAPE))


def integers():
    print("\n== 2. integer images: draws whose estimate a rule changes (noise 0.5-6.0 counts in 0.1, 10 draws)")
    for kind in ("poisson sky", "rounded gaussian"):
        changed = dict(triplet=0, five=0, live=0)
        worst = 1.0
        draws = 0
        for sigma in np.arange(0.5, 6.01, 0.1):
            for seed in range(10):
                image = integer_image(kind, sigma, seed)
                plain = estimate_with_rule(image, "none")
                triplet = estimate_with_rule(image, "triplet")
                worst = max(worst, triplet / plain)
                changed["triplet"] += triplet != plain
                changed["five"] += estimate_with_rule(image, "five") != plain
                changed["live"] += second_difference_noise(image) != plain
                draws += 1
        print(
            f"{kind:<18} triplets {changed['triplet']}/{draws} (largest ratio {worst:.3f}), "
            f"runs of five {changed['five']}/{draws}, live {changed['live']}/{draws}"
        )
    print("median estimate / true noise over 20 draws (all kept -> live)")
    for kind in ("poisson sky", "rounded gaussian"):
        for sigma in (1.0, 2.0, 5.0):
            images = [integer_image(kind, sigma, seed) for seed in range(20)]
            plain = np.median([estimate_with_rule(image, "none") for image in images]) / sigma
            live = np.median([second_difference_noise(image) for image in images]) / sigma
            print(f"{kind:<18} noise {sigma:g}: {plain:.4f} -> {live:.4f}")


def sga():
    root = os.environ.get("SGA_ISOSTER_ROOT")
    if not root:
        print("\n== 3. SGA: skipped (SGA_ISOSTER_ROOT is not set)")
        return
    from astropy.io import fits

    demo = Path(root) / "data" / "demo"
    print("\n== 3. SGA-2020 demo cutouts with >= 1 % exactly-zero pixels: image estimate / root median map")
    print(
        f"{'galaxy':<26}{'band':<5}{'zero pixels':>12}{'invvar <= 0':>12}{'all kept':>10}{'live':>8}{'zeros NaN':>11}"
    )
    for galaxy in sorted(d.name for d in demo.iterdir() if d.is_dir()):
        for band in "grz":
            image_path = glob.glob(str(demo / galaxy / f"*-image-{band}.fits.fz"))
            invvar_path = glob.glob(str(demo / galaxy / f"*-invvar-{band}.fits.fz"))
            if not image_path or not invvar_path:
                continue
            image = fits.getdata(image_path[0]).astype(np.float64)
            invvar = fits.getdata(invvar_path[0]).astype(np.float64)
            zero = float(np.mean(image == 0.0))
            if zero < 0.01:
                continue
            noise_map = variance_map_noise(np.where(invvar > 0, 1.0 / np.where(invvar > 0, invvar, 1.0), np.nan))
            blank = np.where(image == 0.0, np.nan, image)
            print(
                f"{galaxy:<26}{band:<5}{zero:>12.1%}{float(np.mean(invvar <= 0)):>12.1%}"
                f"{estimate_with_rule(image, 'none') / noise_map:>10.3f}{second_difference_noise(image) / noise_map:>8.3f}"
                f"{second_difference_noise(blank) / noise_map:>11.3f}"
            )


if __name__ == "__main__":
    print(isoster.__version__, isoster.__file__)
    zero_fill()
    integers()
    sga()
