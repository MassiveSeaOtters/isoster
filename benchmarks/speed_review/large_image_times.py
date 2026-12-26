"""Run time on large images, where the spline filter of the whole image weighs most.

    uv run python benchmarks/speed_review/large_image_times.py LABEL

A de Vaucouleurs-like galaxy with noise on 1000, 2000 and 4000 px images: the default free fit,
and five rings with fixed geometry (``template``). Minimum of 7 (1000 px) or 4 runs. To compare
two versions, put each checkout first on PYTHONPATH and run them in turn.
"""

import sys
import time
import warnings

import numpy as np

from isoster import fit_image
from isoster.config import IsosterConfig


def mock_galaxy(size, rng):
    y, x = np.mgrid[:size, :size] - (size - 1) / 2.0
    radius = np.hypot(x, y / 0.7) / (size / 12)
    return 1e3 * np.exp(-5.0 * ((radius**2 + 1e-3) ** 0.25 - 1.0)) + rng.normal(size=(size, size))


def shortest_ms(call, repeats):
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        times.append(time.perf_counter() - started)
    return min(times) * 1e3


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(1)
    fit_image(mock_galaxy(200, rng), None, IsosterConfig(sma0=10.0, eps=0.3, pa=0.0))  # compile
    for size in (1000, 2000, 4000):
        image = mock_galaxy(size, rng)
        config = IsosterConfig(sma0=size * 0.03, eps=0.3, pa=0.0)
        repeats = 7 if size == 1000 else 4
        result = fit_image(image, None, config)
        template = dict(result, isophotes=[ring for ring in result["isophotes"] if ring["sma"] > 5][:30:6])
        fit_image(image, None, config, template=template)
        free = shortest_ms(lambda: fit_image(image, None, config), repeats)
        fixed = shortest_ms(lambda: fit_image(image, None, config, template=template), repeats)
        print(f"{sys.argv[1]:10s} {size} px: free fit {free:6.1f} ms, five fixed rings {fixed:6.1f} ms")
