"""Ring tables of the noisy two-band mocks, for a comparison between two isoster versions.

Fits the noisy series of ``benchmarks/multiband_harmonics/mock_truth_mb.py`` (Sersic
n = 1, 2, 4, ellipticity 0.3 and 0.6, planted b4 = 0.02, 20 noise seeds each, no variance
map, no mask) and writes every scalar column of every ring, in the layout
``compare_rings.py`` reads. With an amplitude, every image is first multiplied pixel by
pixel by ``1 + amplitude * u``, ``u`` uniform in [-1, 1]: run on the unchanged code this
is the control for a change of arithmetic.

Run from outside the repository, so that the isoster under test is the one given to uv::

    uv run --with-editable <isoster checkout> --with numba --with pandas python <this file> OUT_PREFIX [amplitude] [seed]
"""

import importlib.util
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SHAPE = (801, 801)
BANDS = ("g", "r")
POSITION_ANGLE = 0.5
NOISE_SIGMA = 20.0
N_SEEDS = 20


def sersic_module():
    """benchmarks/utils/sersic_model.py loaded by path, so the repository is not put on the import path."""
    path = Path(__file__).resolve().parents[1] / "utils" / "sersic_model.py"
    spec = importlib.util.spec_from_file_location("sersic_model_for_mock_rings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_one(job):
    sersic_index, ellipticity, seed, amplitude, perturbation_seed = job
    warnings.simplefilter("ignore")
    from isoster.multiband import IsosterConfigMB, fit_image_multiband

    images = []
    for band_index, band in enumerate(BANDS):
        image, _ = sersic_module().create_sersic_image_with_harmonics(
            sersic_index, 40.0, 1000.0, ellipticity, POSITION_ANGLE, SHAPE, {(4, "cos"): 0.02}
        )
        scale = 0.5 if band == "r" else 1.0
        image = scale * image + np.random.default_rng([seed, band_index]).normal(0.0, NOISE_SIGMA * scale, SHAPE)
        if amplitude > 0:
            random = np.random.default_rng([perturbation_seed, seed, band_index, 977])
            image = image * (1.0 + amplitude * random.uniform(-1.0, 1.0, SHAPE))
        images.append(image)
    config = IsosterConfigMB(
        bands=list(BANDS),
        reference_band="g",
        x0=SHAPE[1] / 2.0,
        y0=SHAPE[0] / 2.0,
        eps=ellipticity,
        pa=POSITION_ANGLE,
        sma0=20.0,
        minsma=3.0,
        maxsma=300.0,
        use_eccentric_anomaly=False,
        debug=True,
    )
    isophotes = fit_image_multiband(images, config=config)["isophotes"]
    name = f"n{sersic_index}_eps{ellipticity}_seed{seed:02d}"
    return [dict(galaxy=name, **{k: v for k, v in iso.items() if np.isscalar(v)}) for iso in isophotes]


def main(prefix, amplitude, perturbation_seed):
    import pandas as pd

    import isoster
    from isoster import numba_kernels

    print(
        f"isoster {isoster.__version__} at {isoster.__file__}; numba available: {numba_kernels.NUMBA_AVAILABLE}; "
        f"images perturbed by {amplitude:g} (relative), seed {perturbation_seed}"
    )
    jobs = [
        (sersic_index, ellipticity, seed, amplitude, perturbation_seed)
        for sersic_index in (1, 2, 4)
        for ellipticity in (0.3, 0.6)
        for seed in range(N_SEEDS)
    ]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rings = pd.DataFrame([row for rows in pool.map(fit_one, jobs) for row in rows])
    rings.to_csv(f"{prefix}_rings.csv", index=False)
    print(f"{len(jobs)} mocks, {len(rings)} rings -> {prefix}_rings.csv")


if __name__ == "__main__":
    main(
        sys.argv[1],
        float(sys.argv[2]) if len(sys.argv) > 2 else 0.0,
        int(sys.argv[3]) if len(sys.argv) > 3 else 0,
    )
