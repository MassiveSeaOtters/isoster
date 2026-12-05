"""Does the default multi-band fit change when one band's flux units are rescaled?

Doc claims (1.4.5-multiband.md intro and §1.4.5.2): the geometry parameterisation makes the
joint fit insensitive to the bands' arbitrary flux units; convergence stops depending on any
band's flux scale. Tested in OLS (no variance maps) and WLS (variance maps rescaled with the band).
"""

import sys
import warnings
from pathlib import Path

import numpy as np

import os
REPO_ROOT = Path(os.environ.get("ISOSTER_ROOT", Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.utils.sersic_model import create_sersic_image_with_harmonics  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402
import isoster  # noqa: E402

print(isoster.__file__)

SHAPE = (301, 301)
NCLIP = int(sys.argv[1]) if len(sys.argv) > 1 else 1
rng = np.random.default_rng(5)
base_images, base_vars = [], []
for radius, sigma in ((30.0, 1.0), (20.0, 2.0)):
    image, _ = create_sersic_image_with_harmonics(1.0, radius, 100.0, 0.3, 0.5, SHAPE, {})
    base_images.append(image + rng.normal(0.0, sigma, SHAPE))
    base_vars.append(np.full(SHAPE, sigma**2))


def run(scale, use_variance):
    images = [base_images[0], base_images[1] * scale]
    variances = [base_vars[0], base_vars[1] * scale**2] if use_variance else None
    config = IsosterConfigMB(
        bands=["g", "r"], reference_band="g", x0=150.0, y0=150.0, eps=0.3, pa=0.5, sma0=15.0, maxsma=140.0, nclip=NCLIP
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_image_multiband(images, config=config, variance_maps=variances)["isophotes"]


for use_variance in (False, True):
    reference = run(1.0, use_variance)
    for scale in (10.0, 2.0, 0.5, 1.0 + 1e-12):
        other = run(scale, use_variance)
        if len(other) != len(reference):
            print(f"variance={use_variance} scale={scale}: ring count differs {len(reference)} vs {len(other)}")
            continue
        niter_changed = sum(a["niter"] != b["niter"] for a, b in zip(reference, other))
        stop_changed = sum(a["stop_code"] != b["stop_code"] for a, b in zip(reference, other))
        eps_shift = max(abs(a["eps"] - b["eps"]) for a, b in zip(reference, other))
        x0_shift = max(abs(a["x0"] - b["x0"]) for a, b in zip(reference, other))
        print(
            f"variance={use_variance} scale r x{scale}: rings={len(reference)} niter changed={niter_changed} "
            f"stop changed={stop_changed} max|d eps|={eps_shift:.2e} max|d x0|={x0_shift:.2e}"
        )
