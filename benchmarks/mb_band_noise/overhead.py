"""Cost of the normalization alone, on the 2001 x 2001 px two-band mock of ``timing.py``.

The same noise-unit fit twice: switch on with the raw images, and switch off with the
images already divided by the scales the first fit recorded. The geometry is checked to
be identical, so the difference is the estimate, the division and the scale-back.

Usage: uv run --extra dev python benchmarks/mb_band_noise/overhead.py
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing import planted  # noqa: E402

import isoster  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

warnings.simplefilter("ignore")
shape = (2001, 2001)
images = [planted(shape, 50.0, 120.0, 1.0, seed=31), planted(shape, 80.0, 100.0, 1.5, seed=32, eps=0.3)]
on = IsosterConfigMB(bands=["g", "r"], reference_band="g", sma0=20.0, maxsma=900.0, eps=0.2, pa=0.4)
off = on.model_copy(update={"band_noise_normalization": False})
scales = fit_image_multiband(images, None, on)["band_noise_scales"]
divided = [image / scales[band] for image, band in zip(images, ["g", "r"])]
a = fit_image_multiband(images, None, on)["isophotes"]
b = fit_image_multiband(divided, None, off)["isophotes"]
print(
    "same geometry:",
    all(x["eps"] == y["eps"] and x["x0"] == y["x0"] and x["niter"] == y["niter"] for x, y in zip(a, b)),
)
times = {"on, raw input": [], "off, divided input": []}
for _ in range(9):
    for name, call in (
        ("on, raw input", lambda: fit_image_multiband(images, None, on)),
        ("off, divided input", lambda: fit_image_multiband(divided, None, off)),
    ):
        started = time.perf_counter()
        call()
        times[name].append(time.perf_counter() - started)
for name, values in times.items():
    print(f"{isoster.__version__} large_ols {name}: median {1e3 * np.median(values):.1f} ms")
