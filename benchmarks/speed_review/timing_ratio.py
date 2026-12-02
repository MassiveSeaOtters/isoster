"""Ratio of two timing files written by ``benchmarks/harmonic_gradient/sga_bare_fit.py time``.

uv run python benchmarks/speed_review/timing_ratio.py OLD.npy NEW.npy
"""

import sys

import numpy as np

old, new = np.load(sys.argv[1]), np.load(sys.argv[2])
for mode, old_times, new_times in zip(("off", "on "), old, new):
    ratio = new_times / old_times
    print(
        f"variance map {mode}: median per galaxy {np.median(old_times) * 1e3:.1f} -> {np.median(new_times) * 1e3:.1f} ms; "
        f"new / old, median of the per-galaxy ratios {np.median(ratio):.2f}, smallest {ratio.min():.2f}, largest {ratio.max():.2f}"
    )
