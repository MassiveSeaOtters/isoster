"""Check what gradient the multi-band plotter uses for 'shared' raw harmonics with debug=False vs True.

Two-band Sersic mock (different effective radii), planted a4-type deviation. Prints
the stored columns available, and the normalized a4 per band computed the way
plotting_mb._plot_harmonic does (grad_harmonic_<b> -> grad_<b> -> finite difference of intens).
"""

import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.utils.sersic_model import create_sersic_image_with_harmonics  # noqa: E402
from isoster._shared import _normalize_harmonic_for_plot  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

SHAPE = (301, 301)
images = []
for band, radius in (("g", 30.0), ("r", 20.0)):
    image, _ = create_sersic_image_with_harmonics(1.0, radius, 1000.0, 0.3, 0.5, SHAPE, {(4, "cos"): 0.02})
    images.append(image if band == "g" else 0.5 * image)

for debug in (False, True):
    config = IsosterConfigMB(
        bands=["g", "r"],
        reference_band="g",
        x0=150.0,
        y0=150.0,
        eps=0.3,
        pa=0.5,
        sma0=15.0,
        maxsma=60.0,
        multiband_higher_harmonics="shared",
        debug=debug,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_image_multiband(images, config=config)
    isos = result["isophotes"]
    print(f"debug={debug} harmonics_shared={result.get('harmonics_shared')}")
    row = isos[len(isos) // 2]
    print("  grad keys present:", sorted(k for k in row if k.startswith("grad")))
    sma = np.array([iso["sma"] for iso in isos])
    for b in ("g", "r"):
        intens = np.array([iso[f"intens_{b}"] for iso in isos])
        grad = np.array([iso.get(f"grad_{b}", np.nan) for iso in isos])
        grad_h = np.array([iso.get(f"grad_harmonic_{b}", np.nan) for iso in isos])
        grad = np.where(np.isfinite(grad_h), grad_h, grad)
        harm = np.array([iso[f"b4_{b}"] if abs(iso[f"b4_{b}"]) > abs(iso[f"a4_{b}"]) else iso[f"a4_{b}"] for iso in isos])
        norm = _normalize_harmonic_for_plot(harm, sma, grad, intens)
        stop = np.array([iso["stop_code"] for iso in isos])
        sel = (stop == 0) & (sma > 10) & (harm != 0)
        print(f"  band {b}: plot-normalized a4 on converged rings:", np.round(norm[sel], 4))
