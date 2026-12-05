"""Geometry accuracy against the truth, before and after ``band_noise_normalization`` (1.7.0).

Two-band Sersic mocks with a known shared geometry (centre (150, 150), eps 0.3, PA 0.5 at
every radius, 301 x 301 px), fitted from a slightly wrong start with four variants:

- ``before_ols`` / ``before_wls``: ``band_noise_normalization=False`` (1.6.0 exactly),
  without and with the true variance maps;
- ``after_ols`` / ``after_wls``: the default ``True``, without and with the maps.

Scenarios (seeded noise; ``N_SEEDS`` seeds each):

- ``disparate``: g n=1 R_e 30 noise 0.05; r n=1 R_e 25 noise 2.0;
- ``disparate_units``: as ``disparate``, band r in units 1000 times larger (image and noise);
- ``similar``: g n=1 R_e 30 noise 1.0; r n=1 R_e 28 noise 1.2;
- ``shapes``: g n=1 R_e 30 noise 1.0; r n=4 R_e 15 noise 1.0;
- ``crowded``: ``similar`` + 400 unmasked stars (Gaussian, sigma 1.5 px), same places in both bands;
- ``big``: R_e 120 / 110 px (the galaxy fills the image), noise 1.0 / 1.2;
- ``source_noise``: ``similar`` profiles, noise^2 = sky^2 + I / gain (sky 0.3 / 0.5, gain 2 / 0.5);
- ``masked``: ``similar`` + 30 masked stars per band at different places (shared validity).

The scenarios are those of the research prototype (``docs/specs/2026-12-05-mb-band-noise-weights.md``),
with the same noise draws.

Usage, from the isoster checkout under test::

    uv run --extra dev python benchmarks/mb_band_noise/accuracy_mocks.py OUT.csv [scenario,...] [n_seeds]
    uv run --extra dev python benchmarks/mb_band_noise/summarise_accuracy.py OUT.csv
"""

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SHAPE = (301, 301)
TRUTH = dict(x0=150.0, y0=150.0, eps=0.3, pa=0.5)
N_SEEDS = 30
# variant -> (band_noise_normalization, true variance maps)
VARIANTS = {
    "before_ols": (False, False),
    "before_wls": (False, True),
    "after_ols": (True, False),
    "after_wls": (True, True),
}
SCENARIOS = ("disparate", "disparate_units", "similar", "shapes", "crowded", "big", "source_noise", "masked")


def sersic(n, r_e, i_e):
    from benchmarks.utils.sersic_model import create_sersic_image_with_harmonics

    image, _ = create_sersic_image_with_harmonics(
        n, r_e, i_e, TRUTH["eps"], TRUTH["pa"], SHAPE, {}, center=(TRUTH["x0"], TRUTH["y0"])
    )
    return image


def stars_image(seed, count=400):
    random = np.random.default_rng([seed, 99])
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
    image = np.zeros(SHAPE)
    for star_y, star_x, flux in zip(*random.uniform([0, 0, 2.0], [SHAPE[0], SHAPE[1], 4.0], (count, 3)).T):
        image += 10**flux / (2 * np.pi * 1.5**2) * np.exp(-((x - star_x) ** 2 + (y - star_y) ** 2) / (2 * 1.5**2))
    return image


def star_masks(seed):
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
    masks = []
    for band_index in range(2):
        random = np.random.default_rng([seed, band_index, 7])
        mask = np.zeros(SHAPE, dtype=bool)
        for star_y, star_x, radius in zip(*random.uniform([0, 0, 2], [SHAPE[0], SHAPE[1], 6], (30, 3)).T):
            mask |= (y - star_y) ** 2 + (x - star_x) ** 2 < radius**2
        masks.append(mask)
    return masks


def build(scenario, seed):
    """``(images, true variance maps, masks, sky sigma per band)`` of one mock."""
    # disparate_units shares the noise of disparate: the same images, band r in other units.
    stream = SCENARIOS.index("disparate" if scenario == "disparate_units" else scenario)
    rng = np.random.default_rng([seed, stream])
    masks = None
    if scenario in ("disparate", "disparate_units"):
        truths = [sersic(1.0, 30.0, 100.0), sersic(1.0, 25.0, 100.0)]
        sky = [0.05, 2.0]
        sigmas = [np.full(SHAPE, value) for value in sky]
    elif scenario in ("similar", "crowded", "masked"):
        truths = [sersic(1.0, 30.0, 100.0), sersic(1.0, 28.0, 100.0)]
        sky = [1.0, 1.2]
        sigmas = [np.full(SHAPE, value) for value in sky]
        if scenario == "crowded":
            stars = stars_image(seed)
            truths = [truths[0] + stars, truths[1] + 0.7 * stars]
        if scenario == "masked":
            masks = star_masks(seed)
    elif scenario == "shapes":
        truths = [sersic(1.0, 30.0, 100.0), sersic(4.0, 15.0, 100.0)]
        sky = [1.0, 1.0]
        sigmas = [np.full(SHAPE, value) for value in sky]
    elif scenario == "big":
        truths = [sersic(1.0, 120.0, 20.0), sersic(1.0, 110.0, 20.0)]
        sky = [1.0, 1.2]
        sigmas = [np.full(SHAPE, value) for value in sky]
    elif scenario == "source_noise":
        truths = [sersic(1.0, 30.0, 100.0), sersic(1.0, 28.0, 100.0)]
        sky = [0.3, 0.5]
        sigmas = [np.sqrt(0.3**2 + truths[0] / 2.0), np.sqrt(0.5**2 + truths[1] / 0.5)]
    else:
        raise ValueError(scenario)
    images = [truth + rng.normal(0.0, 1.0, SHAPE) * sigma for truth, sigma in zip(truths, sigmas)]
    variances = [sigma**2 for sigma in sigmas]
    if scenario == "disparate_units":
        images[1] = images[1] * 1000.0
        variances[1] = variances[1] * 1000.0**2
        sky = [sky[0], sky[1] * 1000.0]
    return images, variances, masks, sky


def fit_case(job):
    scenario, seed, variant = job
    normalize, use_maps = VARIANTS[variant]
    warnings.simplefilter("ignore")
    from isoster.multiband import IsosterConfigMB, fit_image_multiband

    images, variances, masks, _ = build(scenario, seed)
    config = IsosterConfigMB(
        bands=["g", "r"],
        reference_band="g",
        x0=151.0,
        y0=149.5,
        eps=0.25,
        pa=0.6,
        sma0=12.0,
        maxsma=140.0,
        band_noise_normalization=normalize,
    )
    maps = variances if use_maps else None
    started = time.perf_counter()
    result = fit_image_multiband(images, masks=masks, config=config, variance_maps=maps)
    seconds = time.perf_counter() - started
    scales = result.get("band_noise_scales", {"g": np.nan, "r": np.nan})
    rows = []
    for iso in result["isophotes"]:
        if iso["sma"] <= 0:
            continue
        d_pa = (iso["pa"] - TRUTH["pa"] + np.pi / 2) % np.pi - np.pi / 2
        rows.append(
            dict(
                scenario=scenario,
                seed=seed,
                variant=variant,
                sma=iso["sma"],
                d_eps=iso["eps"] - TRUTH["eps"],
                d_pa=d_pa,
                d_ctr=float(np.hypot(iso["x0"] - TRUTH["x0"], iso["y0"] - TRUTH["y0"])),
                niter=iso["niter"],
                stop_code=iso["stop_code"],
                seconds=seconds,
                noise_scale_g=scales["g"],
                noise_scale_r=scales["r"],
            )
        )
    return rows


def main(out_path, scenarios, n_seeds):
    import pandas as pd

    import isoster

    print(f"isoster {isoster.__version__} at {isoster.__file__}")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [(s, seed, v) for s in scenarios for seed in range(n_seeds) for v in VARIANTS]
    with ProcessPoolExecutor(max_workers=min(16, max(1, (os.cpu_count() or 2) - 2))) as pool:
        rows = [row for chunk in pool.map(fit_case, jobs) for row in chunk]
    table = pd.DataFrame(rows)
    table.to_csv(out_path, index=False)
    print(f"{len(jobs)} fits, {len(table)} rings -> {out_path}")


if __name__ == "__main__":
    main(
        sys.argv[1],
        sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else list(SCENARIOS),
        int(sys.argv[3]) if len(sys.argv) > 3 else N_SEEDS,
    )
