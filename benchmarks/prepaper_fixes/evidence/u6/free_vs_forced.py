"""Single-band: do free-fit and forced-photometry harmonics agree on the same ellipse with the default lazy gradient?

Doc claim (1.6-limitations-roadmap.md ~184): they agree exactly only with use_lazy_gradient=False.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

import isoster  # noqa: E402
from benchmarks.utils.sersic_model import create_sersic_image_with_harmonics  # noqa: E402

SHAPE = (301, 301)
image, _ = create_sersic_image_with_harmonics(1.5, 30.0, 100.0, 0.3, 0.5, SHAPE, {(4, "cos"): 0.03})
image = image + np.random.default_rng(3).normal(0.0, 0.5, SHAPE)

for lazy in (True, False):
    config = isoster.IsosterConfig(
        x0=150.0, y0=150.0, eps=0.3, pa=0.5, sma0=15.0, maxsma=120.0, use_lazy_gradient=lazy
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        free = isoster.fit_image(image, config=config)
        forced = isoster.fit_image(image, config=config, template=free)
    worst = 0.0
    n_compared = 0
    for f_iso, t_iso in zip(free["isophotes"], forced["isophotes"]):
        if f_iso["sma"] == 0 or f_iso["stop_code"] not in (0, 2) or f_iso["a4"] == 0.0:
            continue
        for key in ("a3", "b3", "a4", "b4"):
            denominator = max(abs(f_iso[key]), 1e-12)
            worst = max(worst, abs(f_iso[key] - t_iso[key]) / denominator)
        n_compared += 1
    print(f"use_lazy_gradient={lazy}: rings compared={n_compared}, worst relative difference free vs forced = {worst:.3e}")
