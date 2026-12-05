"""Numba on/off: dump every row of the right-half-mask case, or compare two dumps in fitting order.

Usage: first_divergence.py dump VARIANT NOISE OUT.json   (run with and without NUMBA_DISABLE_JIT=1)
       first_divergence.py compare A.json B.json
The mock is that of review_scripts/jit_right_half_mask.py (Sersic, seed 1, mask x >= 100).
Rows are compared in the order they were fitted (outward from sma0, then inward), and the
first ring whose columns differ by more than 1e-9 relative is printed with its columns.
"""

import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "review_scripts"))

if sys.argv[1] == "dump":
    from common_new import sersic

    import isoster
    from isoster import IsosterConfig, fit_image

    variant, noise, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]
    image, _ = sersic((201, 201), noise=noise, seed=1)
    xx = np.mgrid[:201, :201][1]
    config = IsosterConfig(sma0=10.0, maxsma=80.0, eps=0.3, pa=0.5, sampling_interpolation=variant, debug=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = fit_image(image, mask=xx >= 100, config=config)["isophotes"]
    keep = ("sma", "stop_code", "niter", "intens", "eps", "pa", "x0", "y0", "ndata", "nflag", "grad", "rms")
    json.dump([{k: (None if r.get(k) is None else float(r[k])) for k in keep} for r in rows], open(out, "w"))
    print(isoster.__file__, os.environ.get("NUMBA_DISABLE_JIT", "0"), len(rows), "rows")
else:
    a, b = (json.load(open(p)) for p in sys.argv[2:4])
    order = lambda rows: [r for r in rows if r["sma"] >= 10.0] + [r for r in rows if 0 < r["sma"] < 10.0][::-1]
    for x, y in zip(order(a), order(b)):
        worst = max(
            (abs(x[k] - y[k]) / max(abs(x[k]), abs(y[k]), 1e-300), k)
            for k in x
            if x[k] is not None and y[k] is not None and np.isfinite(x[k]) and np.isfinite(y[k])
        )
        if worst[0] > 1e-9:
            print(f"first ring that differs (fitting order): sma {x['sma']:.4f}, worst {worst[1]} rel {worst[0]:.3g}")
            for k in x:
                print(f"  {k:10s} {x[k]!s:>24} {y[k]!s:>24}")
            break
    else:
        print("all rings agree to 1e-9")
