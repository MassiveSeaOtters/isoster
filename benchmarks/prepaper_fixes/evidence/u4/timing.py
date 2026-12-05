"""Fit time with and without intens_err_with_geometry (U4 cost rule).

Run with the checkout under test as the current folder: its isoster is imported first and
its path printed. The harness module (for the SGA readers) is taken from the live folder.

- sb_sga: 12 SGA-2020 r-band galaxies of the harness (mask, harness start), with their
  variance maps and without; sum of fit times, fastest of 3 runs each after a warm-up fit.
- large: the research note's 2001x2001 case (Sersic n 1.5, r_e 150, eps 0.4, PA 0.6,
  noise 0.5; sma0 20, maxsma 900), without and with a uniform variance map; fastest of 3.
"""

import importlib.util
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [os.getcwd()]
import isoster  # noqa: E402
from isoster import IsosterConfig, fit_image  # noqa: E402

LIVE = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("harness", LIVE / "benchmarks/prepaper_fixes/run_fit_sets.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)

warnings.simplefilter("ignore")
print(f"isoster at {isoster.__file__} ({isoster.__version__})")


def fastest(arguments, repeats=3):
    fit_image(**arguments)
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        fit_image(**arguments)
        times.append(time.perf_counter() - started)
    return min(times)


root = Path(os.environ["SGA_ISOSTER_ROOT"]) / harness.SB_SGA_SUBDIR
galaxies = []
for galaxy in harness.SB_SGA_GALAXIES[:12]:
    image, variance = harness.load_sga_band(root / galaxy, galaxy, "r")
    mask, start, _ = harness.load_sga_geometry(root / galaxy, galaxy, image.shape)
    galaxies.append((image, mask, IsosterConfig(**start), variance))
for label, use_map in (("sb_sga_map", True), ("sb_sga_nomap", False)):
    total = sum(
        fastest(dict(image=image, mask=mask, config=config, variance_map=variance if use_map else None))
        for image, mask, config, variance in galaxies
    )
    print(f"{label:<14} total {total * 1e3:.1f} ms")

rng = np.random.default_rng(9)
yy, xx = np.mgrid[:2001, :2001]
dx, dy = xx - 1000.0, yy - 1000.0
radius = np.hypot(dx * np.cos(0.6) + dy * np.sin(0.6), (-dx * np.sin(0.6) + dy * np.cos(0.6)) / 0.6)
large = 100.0 * np.exp(-2.674 * ((radius / 150.0) ** (1 / 1.5) - 1.0)) + 0.5 * rng.normal(size=radius.shape)
large_config = IsosterConfig(sma0=20.0, maxsma=900.0, x0=1000.0, y0=1000.0)
for label, variance_map in (("large_nomap", None), ("large_map", np.full(large.shape, 0.25))):
    elapsed = fastest(dict(image=large, config=large_config, variance_map=variance_map))
    print(f"{label:<14} {elapsed * 1e3:.1f} ms")
