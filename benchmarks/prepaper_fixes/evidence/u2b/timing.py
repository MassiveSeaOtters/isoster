"""Wall time of a whole-galaxy two-band fit (57 rings), median of 7 runs after a warm-up.

The fit of the U2 timing (outputs/benchmark_prepaper_fixes/u2/timing.py): planted g + r
galaxy, noise 0.05 and 2.0, without variance maps (ols), with them (wls), and under loose
validity without them (loose_ols). Run with the checkout under test as the current folder:
its isoster is imported first, and its path is printed.
"""

import os
import sys
import time
import warnings

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tests", "multiband")]
from test_fitting_mb import _planted_galaxy  # noqa: E402

import isoster  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

warnings.simplefilter("ignore")
print(f"isoster at {isoster.__file__}")
images = [
    _planted_galaxy(amplitude=100.0, noise_sigma=0.05, seed=1),
    _planted_galaxy(amplitude=200.0, noise_sigma=2.0, seed=2),
]
variances = [np.full(images[0].shape, s**2) for s in (0.05, 2.0)]
for name, extra, var in (("ols", {}, None), ("wls", {}, variances), ("loose_ols", {"loose_validity": True}, None)):
    cfg = IsosterConfigMB(
        bands=["g", "r"], reference_band="g", x0=128.0, y0=128.0, eps=0.2, pa=0.4, sma0=10.0, maxsma=100.0, **extra
    )
    fit_image_multiband(images, None, cfg, variance_maps=var)
    times = []
    for _ in range(7):
        start = time.perf_counter()
        n_rows = len(fit_image_multiband(images, None, cfg, variance_maps=var)["isophotes"])
        times.append(time.perf_counter() - start)
    print(f"{name:<10} rows={n_rows} median {np.median(times) * 1e3:.1f} ms")
