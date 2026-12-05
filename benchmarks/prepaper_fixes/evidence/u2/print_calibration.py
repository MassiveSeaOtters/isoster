"""Print reported-error / actual-scatter ratios, joint against single-band, for every calibration case."""
import os
import sys

# Run from the checkout to measure: its isoster and its tests, not this file's folder.
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tests", "multiband")]
from test_error_model_mb import CASES, calibration  # noqa: E402

import isoster.multiband.fitting_mb as fitting_mb  # noqa: E402

print("code:", fitting_mb.__file__)
print("30 noise realisations; ratio = median reported error / std of the value; intens at fixed geometry, eps free")
for case in sorted(CASES):
    out = calibration(case)
    print(f"{case:<16}" + "  ".join(f"{k}: joint {j:.3f} single {s:.3f} (x{j / s:.3f})" for k, (j, s) in out.items()))
