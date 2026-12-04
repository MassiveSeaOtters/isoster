"""Control for a change of arithmetic: the same fit on images perturbed by 1e-13.

Runs ``benchmarks/multiband_harmonics/sga_check_mb.py fit`` with every band's image
multiplied, pixel by pixel, by ``1 + amplitude * u`` with ``u`` uniform in [-1, 1]
(``SEED`` picks another realization; the galaxy list is that of the unperturbed run). Run it with the *unchanged* code: the differences from the
unperturbed run of that same code are what rounding alone does to the results, the
yardstick for a change that reorders sums. Compare with ``compare_rings.py``.

Run from the sga_isoster root::

    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020 PYTHONPATH=scripts
    uv run --with-editable <unchanged isoster> --with numba python <this file> OUT_PREFIX 1e-13 UNPERTURBED_PREFIX [SEED]
"""

import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multiband_harmonics"))
import sga_check_mb  # noqa: E402


def fit_one_perturbed(job):
    galaxy, mode, amplitude, seed = job
    from campaign.adapters.sga_dr9 import SGADemoAdapter

    original = SGADemoAdapter.load_galaxy

    def load_perturbed(self, name):
        bundle = original(self, name)
        random = np.random.default_rng(zlib.crc32(f"{name}-{self.band}-{seed}".encode()))
        image = np.asarray(bundle.image, dtype=np.float64)
        bundle.image = image * (1.0 + amplitude * random.uniform(-1.0, 1.0, image.shape))
        return bundle

    SGADemoAdapter.load_galaxy = load_perturbed
    try:
        return sga_check_mb.fit_one_galaxy((galaxy, mode))
    finally:
        SGADemoAdapter.load_galaxy = original


def main(prefix, amplitude, reference_prefix, seed):
    import pandas as pd

    import isoster
    from isoster import numba_kernels

    print(
        f"isoster {isoster.__version__} at {isoster.__file__}; numba available: {numba_kernels.NUMBA_AVAILABLE}; "
        f"images perturbed by {amplitude:g} (relative), seed {seed}; bands {sga_check_mb.BANDS}; "
        f"loose_validity {sga_check_mb.LOOSE_VALIDITY}; one mask copy per band {sga_check_mb.PER_BAND_MASKS}"
    )
    galaxies = pd.read_csv(reference_prefix + "_galaxies.csv").galaxy.tolist()
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(fit_one_perturbed, [(galaxy, "independent", amplitude, seed) for galaxy in galaxies]))
    rings = pd.DataFrame([row for ring_rows, _ in results for row in ring_rows])
    per_galaxy = pd.DataFrame([galaxy_row for _, galaxy_row in results])
    rings.to_csv(f"{prefix}_rings.csv", index=False)
    per_galaxy.to_csv(f"{prefix}_galaxies.csv", index=False)
    print(f"{len(per_galaxy)} galaxies, {len(rings)} rings -> {prefix}_rings.csv")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "0")
