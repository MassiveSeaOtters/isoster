"""Multi-band results saved by isoster 1.6.0, for the loaders' backward-compatibility tests.

``files_1_6_0/multiband_1_6_0.fits`` and ``files_1_6_0/multiband_1_6_0.asdf`` were
written by isoster 1.6.0 (a ``git archive`` copy of main ``1ccde25``) by running this
module there, from the copy, with this checkout's path::

    git archive 1ccde25 | tar -x -C <copy>
    cd <copy> && uv run --extra dev python <checkout>/tests/fixtures/multiband_results_1_6_0.py \\
        <checkout>/tests/fixtures/files_1_6_0

A 1.6.0 config has no ``band_noise_normalization`` key: its fit ran without the
normalization that 1.7.0 turns on by default. The images are built without a random
generator (integer hashing of the pixel index), so a test rebuilds them exactly with
any numpy version and can refit them.
"""

import sys
from pathlib import Path

import numpy as np

FILES = Path(__file__).resolve().parent / "files_1_6_0"
SHAPE = (61, 61)
# Two bands whose noise differs 40-fold, so the 1.7.0 normalization would change the fit.
NOISE = (0.05, 2.0)
CONFIG_KWARGS = dict(bands=["g", "r"], reference_band="g", sma0=6.0, maxsma=22.0, sigma_bg=0.3)


def _uniform(count: int, seed: int) -> np.ndarray:
    """``count`` uniform numbers in [0, 1) from a 64-bit integer hash (splitmix64), exact on any platform."""
    with np.errstate(over="ignore"):
        state = np.arange(count, dtype=np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
        state = state * np.uint64(0x9E3779B97F4A7C15)
        state = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        state = (state ^ (state >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        state = state ^ (state >> np.uint64(31))
    return (state >> np.uint64(11)).astype(np.float64) / 2.0**53


def _noise(seed: int) -> np.ndarray:
    """Unit-variance noise: the sum of four uniforms, centred and scaled (close to Gaussian)."""
    size = SHAPE[0] * SHAPE[1]
    total = sum(_uniform(size, 4 * seed + k) for k in range(4))
    return ((total - 2.0) * np.sqrt(3.0)).reshape(SHAPE)


def _sersic(amplitude: float, r_e: float, eps: float = 0.3, pa: float = 0.5, n: float = 1.5) -> np.ndarray:
    y, x = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float64)
    dx = x - (SHAPE[1] - 1) / 2.0 - 0.3
    dy = y - (SHAPE[0] - 1) / 2.0 + 0.2
    x_rot = dx * np.cos(pa) + dy * np.sin(pa)
    y_rot = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.sqrt(x_rot**2 + (y_rot / (1.0 - eps)) ** 2)
    return amplitude * np.exp(-(2.0 * n - 0.327) * ((radius / r_e) ** (1.0 / n) - 1.0))


def images() -> list:
    """The two band images the saved results were fitted to."""
    return [_sersic(20.0, 10.0) + NOISE[0] * _noise(1), _sersic(300.0, 8.0) + NOISE[1] * _noise(2)]


def main(out_dir: str) -> None:
    """Fit the images with the running isoster (must be 1.6.0) and save FITS and ASDF results."""
    import isoster
    from isoster.multiband import IsosterConfigMB, fit_image_multiband
    from isoster.multiband.utils_mb import isophote_results_mb_to_asdf, isophote_results_mb_to_fits

    print(isoster.__version__, isoster.__file__)
    if isoster.__version__ != "1.6.0":
        raise SystemExit("run this module with isoster 1.6.0 (a frozen copy of main 1ccde25)")
    result = fit_image_multiband(images(), None, IsosterConfigMB(**CONFIG_KWARGS))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    isophote_results_mb_to_fits(result, out / "multiband_1_6_0.fits")
    isophote_results_mb_to_asdf(result, out / "multiband_1_6_0.asdf")
    print(len(result["isophotes"]), "rings; eps of ring 8:", result["isophotes"][8]["eps"])


if __name__ == "__main__":
    main(sys.argv[1])
