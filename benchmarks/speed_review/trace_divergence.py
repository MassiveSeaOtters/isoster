"""Find where the compiled ring iteration and the separate functions part ways on one galaxy.

    uv run python benchmarks/speed_review/trace_divergence.py JOBS.pkl ARM GALAXY_INDEX

Fits the galaxy twice, with and without the compiled iteration, records the geometry at the
start of every iteration of every ring, and prints the iterations around the first one where
the two fits differ by more than 1e-9.
"""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

import isoster.fitting as fitting
from isoster import fit_image
from isoster.config import IsosterConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harmonic_gradient"))
from sga_bare_fit import ARMS  # noqa: E402


def traced_fit(job, arm, compiled):
    image, mask, variance, start = job
    overrides, use_variance, _ = ARMS[arm]
    trace = []
    original_penalty, original_kernel = fitting.compute_central_regularization_penalty, fitting.ring_iteration
    original_loop = fitting.ring_loop

    def record(current_geom, previous_geom, sma, config):
        trace.append((sma, current_geom["x0"], current_geom["y0"], current_geom["eps"], current_geom["pa"]))
        return original_penalty(current_geom, previous_geom, sma, config)

    fitting.compute_central_regularization_penalty = record
    fitting.ring_loop = None  # it would iterate out of sight of the trace, on the same ellipses
    if not compiled:
        fitting.ring_iteration = None
    try:
        fit_image(
            image,
            mask=mask,
            config=IsosterConfig(**start, **overrides),
            variance_map=variance if use_variance else None,
        )
    finally:
        fitting.compute_central_regularization_penalty, fitting.ring_iteration = original_penalty, original_kernel
        fitting.ring_loop = original_loop
    return np.array(trace)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    with open(sys.argv[1], "rb") as handle:
        job = pickle.load(handle)[int(sys.argv[3])]
    new, old = traced_fit(job, sys.argv[2], True), traced_fit(job, sys.argv[2], False)
    n_common = min(len(new), len(old))
    difference = np.abs(new[:n_common] - old[:n_common]).max(axis=1)
    print(f"iterations recorded: compiled {len(new)}, separate {len(old)}")
    for limit in (1e-13, 1e-11, 1e-9, 1e-6, 1e-3):
        above = np.nonzero(difference > limit)[0]
        print(
            f"first iteration differing by more than {limit:g}: "
            + (f"#{above[0]} (sma {new[above[0], 0]:.2f})" if above.size else "none")
        )
    above = np.nonzero(difference > 1e-9)[0]
    if above.size:
        first = above[0]
        for index in range(max(0, first - 12), min(n_common, first + 3)):
            print(
                f"  #{index} sma {new[index, 0]:8.2f} largest difference {difference[index]:.1e}   "
                f"compiled x0 {new[index, 1]:.6f} y0 {new[index, 2]:.6f} eps {new[index, 3]:.6f} pa {new[index, 4]:.6f} | "
                f"separate x0 {old[index, 1]:.6f} y0 {old[index, 2]:.6f} eps {old[index, 3]:.6f} pa {old[index, 4]:.6f}"
            )
