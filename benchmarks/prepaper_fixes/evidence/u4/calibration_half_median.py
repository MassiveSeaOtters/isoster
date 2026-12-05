"""The half-masked cubic median case of calibration.py, which no ring passes there.

Its first ring often needs the retry at a perturbed sma0, so the draws split between two
sma grids and no ring is present in 75 % of them. Here a ring counts when it is present
in 30 % of the draws. Usage: uv run --extra dev python calibration_half_median.py [draws] [processes]
"""

import sys
import zlib
from multiprocessing import Pool

import calibration

if __name__ == "__main__":
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    case = ("half", "cubic", "median")
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as pool:
        flat = pool.map(calibration.full_fit, [(*case, zlib.crc32(repr(case).encode()) + k) for k in range(draws)])
    for presence in (0.75, 0.3):
        summary = calibration.summarise(flat, draws, presence)
        new = summary["new"]
        print(
            f"{' '.join(case)}, {draws} draws, rings present in >= {presence:.0%} of draws: rings {summary['rings']}: "
            f"{new[0]:.2f} [{new[1]:.2f}-{new[2]:.2f}]   intens_err {summary['intens_err']:.2f}"
        )
