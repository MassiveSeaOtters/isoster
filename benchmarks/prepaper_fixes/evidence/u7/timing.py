"""Fit time of the U7 fixes (6: values under the mask; 7: multi-band best-iteration units).

Run with the checkout under test as the current folder: its isoster is imported first and
its path printed. The harness module (for the SGA readers) is taken from the live folder.

- sb_sga_map / sb_sga_nomap: the 12 SGA-2020 r-band galaxies of the U4 timing (mask,
  harness start), with and without their variance maps; sum of the fastest of 3 runs per
  galaxy after a warm-up fit. Cubic (default) and, as sb_sga_bilinear, bilinear reads.
- mb_57_ols / mb_57_wls: the U2b planted g + r galaxy (57 rings, no mask); median of 7.
- mb_sga_gr: the first 12 multi-band demo galaxies, g + r, default settings, mask and
  variance maps; sum of the fastest of 3 runs per galaxy.
"""

import importlib.util
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tests", "multiband")]
import isoster  # noqa: E402
from isoster import IsosterConfig, fit_image  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402
from test_fitting_mb import _planted_galaxy  # noqa: E402

LIVE = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("harness", LIVE / "benchmarks/prepaper_fixes/run_fit_sets.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)

warnings.simplefilter("ignore")
print(f"isoster at {isoster.__file__} ({isoster.__version__})")


def fastest(function, arguments, repeats=3):
    function(**arguments)
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        function(**arguments)
        times.append(time.perf_counter() - started)
    return min(times)


root = Path(os.environ["SGA_ISOSTER_ROOT"])
galaxies = []
for galaxy in harness.SB_SGA_GALAXIES[:12]:
    image, variance = harness.load_sga_band(root / harness.SB_SGA_SUBDIR / galaxy, galaxy, "r")
    mask, start, _ = harness.load_sga_geometry(root / harness.SB_SGA_SUBDIR / galaxy, galaxy, image.shape)
    galaxies.append((image, mask, start, variance))
for label, use_map, interpolation in (
    ("sb_sga_map", True, "cubic"),
    ("sb_sga_nomap", False, "cubic"),
    ("sb_sga_bilinear", True, "bilinear"),
):
    total = sum(
        fastest(
            fit_image,
            dict(
                image=image,
                mask=mask,
                config=IsosterConfig(**start, sampling_interpolation=interpolation),
                variance_map=variance if use_map else None,
            ),
        )
        for image, mask, start, variance in galaxies
    )
    print(f"{label:<16} total {total * 1e3:.1f} ms")

images = [
    _planted_galaxy(amplitude=100.0, noise_sigma=0.05, seed=1),
    _planted_galaxy(amplitude=200.0, noise_sigma=2.0, seed=2),
]
variances = [np.full(images[0].shape, s**2) for s in (0.05, 2.0)]
config = IsosterConfigMB(bands=["g", "r"], reference_band="g", x0=128.0, y0=128.0, eps=0.2, pa=0.4, sma0=10.0, maxsma=100.0)
for label, var in (("mb_57_ols", None), ("mb_57_wls", variances)):
    fit_image_multiband(images, None, config, variance_maps=var)
    times = []
    for _ in range(7):
        started = time.perf_counter()
        fit_image_multiband(images, None, config, variance_maps=var)
        times.append(time.perf_counter() - started)
    print(f"{label:<16} median {np.median(times) * 1e3:.1f} ms")

total = 0.0
for galaxy in harness.mb_sga_galaxies(root)[:12]:
    folder = root / harness.MB_SGA_SUBDIR / galaxy
    bands = {band: harness.load_sga_band(folder, galaxy, band) for band in ("g", "r")}
    mask, start, _ = harness.load_sga_geometry(folder, galaxy, bands["r"][0].shape)
    mb_config = IsosterConfigMB(bands=["g", "r"], reference_band="r", **start)
    total += fastest(
        fit_image_multiband,
        dict(
            images=[bands["g"][0], bands["r"][0]],
            masks=mask,
            variance_maps=[bands["g"][1], bands["r"][1]],
            config=mb_config,
        ),
    )
print(f"{'mb_sga_gr':<16} total {total * 1e3:.1f} ms")
