"""Inner rings of the right-half-mask case: numba on/off, and numba on with the image scaled by 1 + 1e-13.

Usage: inner_rings.py VARIANT [PERTURB]. Prints sma, stop code, niter, intens, eps, x0 of the
rings below sma 1.5 (the reviewer's table), for one run.
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "review_scripts"))
from common_new import NUMBA_TAG, sersic  # noqa: E402

from isoster import IsosterConfig, fit_image  # noqa: E402

variant = sys.argv[1]
perturb = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
image, _ = sersic((201, 201), noise=0.5, seed=1)
image = image * (1.0 + perturb)
xx = np.mgrid[:201, :201][1]
config = IsosterConfig(sma0=10.0, maxsma=80.0, eps=0.3, pa=0.5, sampling_interpolation=variant, debug=True)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rows = fit_image(image, mask=xx >= 100, config=config)["isophotes"]
print(f"--- {variant}, numba {NUMBA_TAG}, image x (1 + {perturb:g})")
for row in rows:
    if 0 < row["sma"] < 1.5:
        print(f"  sma {row['sma']:.3f} code {row['stop_code']:2d} niter {row['niter']:2d} intens {row['intens']:10.4f} eps {row['eps']:.4f} x0 {row['x0']:.4f}")
