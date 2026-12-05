"""Wall time of default multi-band fits, for alternating runs of two frozen checkouts (1.7.0).

Run with the checkout under test as the current folder (its isoster is imported; the path
is printed). Each line is one workload:

- ``mock57_<mode>``: the 57-ring two-band fit of the U2 timing (planted g + r galaxy,
  noise 0.05 and 2.0, 256 x 256 px): ``ols`` without variance maps, ``wls`` with them,
  ``loose_ols`` under loose validity; median of 7 runs after a warm-up.
- ``sga_<mode>``: ``N`` SGA-2020 demo galaxies in g and r with their masks, default
  settings, with variance maps (``wls``, the harness default) and without (``ols``): the
  sum over galaxies of each galaxy's fastest of 3 runs.
- ``large_<mode>``: one two-band 2001 x 2001 px mock (R_e 120 / 100 px, maxsma 900),
  median of 3 runs.

``band_noise_normalization`` is left at the checkout's default, so on 1.6.0 the fits are
the old ones and on 1.7.0 the new ones (estimate, normalization and scale-back included).

Usage::

    cd <frozen checkout>
    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020
    uv run --extra dev python <this checkout>/benchmarks/mb_band_noise/timing.py [N_SGA]
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prepaper_fixes"))

import isoster  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

warnings.simplefilter("ignore")


def planted(shape, amplitude, r_e, noise_sigma, seed, eps=0.25, pa=0.45, centre=None, n=1.5):
    """A Sersic-like galaxy plus Gaussian noise (the profile of tests/multiband/test_fitting_mb.py)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    x0, y0 = centre if centre is not None else ((shape[1] - 1) / 2.0, (shape[0] - 1) / 2.0)
    dx, dy = x - x0, y - y0
    x_rot = dx * np.cos(pa) + dy * np.sin(pa)
    y_rot = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.sqrt(x_rot**2 + (y_rot / (1.0 - eps)) ** 2)
    image = amplitude * np.exp(-(2.0 * n - 0.327) * ((radius / r_e) ** (1.0 / n) - 1.0))
    return image + rng.normal(0.0, noise_sigma, size=shape)


def median_time(call, repeats):
    call()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        samples.append(time.perf_counter() - started)
    return float(np.median(samples))


def mock57():
    sys.path.insert(0, os.path.join(os.getcwd(), "tests", "multiband"))
    from test_fitting_mb import _planted_galaxy

    images = [
        _planted_galaxy(amplitude=100.0, noise_sigma=0.05, seed=1),
        _planted_galaxy(amplitude=200.0, noise_sigma=2.0, seed=2),
    ]
    variances = [np.full(images[0].shape, s**2) for s in (0.05, 2.0)]
    for name, extra, maps in (("ols", {}, None), ("wls", {}, variances), ("loose_ols", {"loose_validity": True}, None)):
        config = IsosterConfigMB(
            bands=["g", "r"], reference_band="g", x0=128.0, y0=128.0, eps=0.2, pa=0.4, sma0=10.0, maxsma=100.0, **extra
        )
        rows = len(fit_image_multiband(images, None, config, variance_maps=maps)["isophotes"])
        seconds = median_time(lambda: fit_image_multiband(images, None, config, variance_maps=maps), 7)
        print(f"mock57_{name:<10} rows={rows:4d} {seconds * 1e3:9.1f} ms")


def sga(n_galaxies):
    root = os.environ.get("SGA_ISOSTER_ROOT")
    if not root:
        print("sga: skipped (SGA_ISOSTER_ROOT not set)")
        return
    from run_fit_sets import MB_SGA_SUBDIR, load_sga_band, load_sga_geometry, mb_sga_galaxies

    galaxies = mb_sga_galaxies(Path(root))
    galaxies = galaxies[:: max(1, len(galaxies) // n_galaxies)][:n_galaxies]
    inputs = []
    for galaxy in galaxies:
        folder = Path(root) / MB_SGA_SUBDIR / galaxy
        bands = {band: load_sga_band(folder, galaxy, band) for band in ("g", "r")}
        mask, start, _ = load_sga_geometry(folder, galaxy, bands["r"][0].shape)
        inputs.append((bands, mask, start))
    for name in ("wls", "ols"):
        total, rings = 0.0, 0
        for index, (bands, mask, start) in enumerate(inputs):
            config = IsosterConfigMB(bands=["g", "r"], reference_band="r", **start)
            images = [bands["g"][0], bands["r"][0]]
            maps = [bands["g"][1], bands["r"][1]] if name == "wls" else None
            if index == 0:
                fit_image_multiband(images, mask, config, variance_maps=maps)  # compilation is not timed
            best = np.inf
            for _ in range(3):
                started = time.perf_counter()
                result = fit_image_multiband(images, mask, config, variance_maps=maps)
                best = min(best, time.perf_counter() - started)
            total += best
            rings += len(result["isophotes"])
        print(f"sga_{name:<14} rows={rings:4d} {total * 1e3:9.1f} ms  ({len(inputs)} galaxies, g + r)")


def large():
    shape = (2001, 2001)
    images = [planted(shape, 50.0, 120.0, 1.0, seed=31), planted(shape, 80.0, 100.0, 1.5, seed=32, eps=0.3)]
    variances = [np.full(shape, 1.0), np.full(shape, 1.5**2)]
    for name, maps in (("ols", None), ("wls", variances)):
        config = IsosterConfigMB(bands=["g", "r"], reference_band="g", sma0=20.0, maxsma=900.0, eps=0.2, pa=0.4)
        rows = len(fit_image_multiband(images, None, config, variance_maps=maps)["isophotes"])
        seconds = median_time(lambda: fit_image_multiband(images, None, config, variance_maps=maps), 3)
        print(f"large_{name:<12} rows={rows:4d} {seconds * 1e3:9.1f} ms  (2001 x 2001 px)")


if __name__ == "__main__":
    print(f"isoster {isoster.__version__} at {isoster.__file__}")
    mock57()
    sga(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
    large()
