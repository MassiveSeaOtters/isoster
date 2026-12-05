"""Stop codes of LSB auto-lock locked rings on a noisy Sersic mock.

Doc claim (1.4.6-diagnostics-qa.md ~102-106): locked-clone isophotes report
'typically code 0 since the geometry is fixed and the fit reduces to a forced extraction'.
"""

import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

import isoster  # noqa: E402
from benchmarks.utils.sersic_model import create_sersic_image_vectorized  # noqa: E402

for seed, noise in ((1, 1.0), (2, 2.0), (3, 0.5)):
    image = create_sersic_image_vectorized(1.0, 25.0, 50.0, 0.3, 0.5, (401, 401))
    image = np.asarray(image[0] if isinstance(image, tuple) else image, dtype=float)
    image = image + np.random.default_rng(seed).normal(0.0, noise, image.shape)
    config = isoster.IsosterConfig(
        x0=200.0, y0=200.0, eps=0.3, pa=0.5, sma0=10.0, maxsma=190.0, lsb_auto_lock=True, debug=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = isoster.fit_image(image, config=config)
    locked = [iso for iso in result["isophotes"] if iso.get("lsb_locked") and not iso.get("lsb_auto_lock_anchor")]
    print(
        f"noise={noise}: lock sma={result.get('lsb_auto_lock_sma')}, locked rings={len(locked)}, "
        f"stop codes={dict(Counter(int(iso['stop_code']) for iso in locked))}"
    )
