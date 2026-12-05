"""Does the joint geometry move when one band's flux unit changes? Before and after (1.7.0).

Two-band Sersic mocks (shared truth geometry, 301 x 301 px). Band r is multiplied by k in
{0.5, 2, 10} and its variance map by k^2; each fit is compared with the k = 1 fit of the same
settings. Printed per mock, ``band_noise_normalization`` (False = 1.6.0), maps and ``nclip``:
the worst over k of max |d eps| and max |d centre| over the rings, and the number of rings
whose iteration count or stop code changed (summed over k).

Mocks (the research prototype's, same noise draws):

- ``fix7``: R_e 30 / 20 px, noise 1 / 2, seed 5;
- ``similar``: R_e 30 / 28 px, noise 1 / 1.2, seed 11;
- ``disparate``: R_e 30 / 24 px, noise 0.05 / 2.0, seed 12;
- ``masked``: ``similar`` with 30 masked stars per band at different places, loose validity;
- ``masked_shared``: the same masks under shared validity.

``EXTRA_CONFIG`` (JSON) adds settings to every fit, for example
``EXTRA_CONFIG='{"multiband_higher_harmonics": "shared"}'``.

Usage, from the isoster checkout under test::

    uv run --extra dev python benchmarks/mb_band_noise/rescale_mocks.py [mock,...]
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import isoster  # noqa: E402
from benchmarks.utils.sersic_model import create_sersic_image_with_harmonics  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

SHAPE = (301, 301)
SCALES = (0.5, 2.0, 10.0)
MOCK_SPECS = {
    "fix7": dict(radii=(30.0, 20.0), sigmas=(1.0, 2.0), seed=5),
    "similar": dict(radii=(30.0, 28.0), sigmas=(1.0, 1.2), seed=11),
    "disparate": dict(radii=(30.0, 24.0), sigmas=(0.05, 2.0), seed=12),
    "masked": dict(radii=(30.0, 28.0), sigmas=(1.0, 1.2), seed=11, stars=True, loose=True),
    "masked_shared": dict(radii=(30.0, 28.0), sigmas=(1.0, 1.2), seed=11, stars=True, loose=False),
}
EXTRA = json.loads(os.environ.get("EXTRA_CONFIG", "{}"))
_CACHE = {}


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


def mock(name):
    if name not in _CACHE:
        spec = MOCK_SPECS[name]
        rng = np.random.default_rng(spec["seed"])
        images, variances = [], []
        for radius, sigma in zip(spec["radii"], spec["sigmas"]):
            image, _ = create_sersic_image_with_harmonics(1.0, radius, 100.0, 0.3, 0.5, SHAPE, {})
            images.append(image + rng.normal(0.0, sigma, SHAPE))
            variances.append(np.full(SHAPE, sigma**2))
        masks = star_masks(spec["seed"]) if spec.get("stars") else None
        _CACHE[name] = (images, variances, masks, spec.get("loose", False))
    return _CACHE[name]


def run(name, scale, normalize, use_variance, nclip):
    images, variances, masks, loose = mock(name)
    images = [images[0], images[1] * scale]
    variances = [variances[0], variances[1] * scale**2] if use_variance else None
    settings = dict(
        bands=["g", "r"], reference_band="g", x0=150.0, y0=150.0, eps=0.3, pa=0.5, sma0=15.0, maxsma=140.0,
        nclip=nclip, loose_validity=loose, band_noise_normalization=normalize,
    )  # fmt: skip
    config = IsosterConfigMB(**{**settings, **EXTRA})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image_multiband(images, masks=masks, config=config, variance_maps=variances)["isophotes"]


def worst(name, normalize, use_variance, nclip):
    reference = run(name, 1.0, normalize, use_variance, nclip)
    d_eps = d_centre = 0.0
    changed = 0
    ring_count_differs = False
    for scale in SCALES:
        other = run(name, scale, normalize, use_variance, nclip)
        if len(other) != len(reference):
            ring_count_differs = True
            continue
        pairs = list(zip(reference, other))
        d_eps = max(d_eps, max(abs(a["eps"] - b["eps"]) for a, b in pairs))
        d_centre = max(d_centre, max(np.hypot(a["x0"] - b["x0"], a["y0"] - b["y0"]) for a, b in pairs))
        changed += sum((a["niter"] != b["niter"]) or (a["stop_code"] != b["stop_code"]) for a, b in pairs)
    return d_eps, d_centre, changed, ring_count_differs


def main(mocks):
    print(f"isoster {isoster.__version__} at {isoster.__file__}; extra settings {EXTRA}")
    print(f"{'mock':<15}{'normalize':<11}{'maps':<6}{'nclip':<6}{'max|deps|':>11}{'max|dctr|':>11}{'rings chg':>10}")
    for normalize in (False, True):
        for mock_name in mocks:
            for use_variance in (False, True):
                for nclip in (1, 0):
                    d_eps, d_centre, changed, differs = worst(mock_name, normalize, use_variance, nclip)
                    flag = "  ring count differs" if differs else ""
                    print(
                        f"{mock_name:<15}{str(normalize):<11}{str(use_variance):<6}{nclip:<6}{d_eps:>11.2e}"
                        f"{d_centre:>11.2e}{changed:>10}{flag}"
                    )
                    sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else list(MOCK_SPECS))
