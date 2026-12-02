"""Shift between two ring tables written by ``benchmarks/harmonic_gradient/sga_check.py fit``.

    uv run --with pandas python benchmarks/speed_review/ring_table_shifts.py OLD_PREFIX NEW_PREFIX

Prints how many rings changed stop code or iteration count and, for rings that stop with code 0
in both tables, the shift of each quantity in units of the old reported 1-sigma error.
"""

import sys

import numpy as np
import pandas as pd

old, new = pd.read_csv(f"{sys.argv[1]}_rings.csv"), pd.read_csv(f"{sys.argv[2]}_rings.csv")
assert (
    len(old) == len(new) and (old.galaxy.values == new.galaxy.values).all() and (old.sma.values == new.sma.values).all()
)
print(f"rings {len(old)} in {old.galaxy.nunique()} galaxies")
print(
    f"stop code changed on {int((old.stop_code != new.stop_code).sum())} rings, iteration count on {int((old.niter != new.niter).sum())}"
)
converged = ((old.stop_code == 0) & (new.stop_code == 0)).values
worst = np.zeros(len(old))
for key in ("intens", "x0", "y0", "eps", "pa", "a3", "b3", "a4", "b4"):
    error = old[f"{key}_err"].values
    difference = new[key].values - old[key].values
    if key == "pa":
        difference = (difference + np.pi / 2) % np.pi - np.pi / 2
    usable = converged & np.isfinite(error) & (error > 0) & np.isfinite(difference)
    shift = np.abs(difference[usable]) / error[usable]
    worst[usable] = np.maximum(worst[usable], shift)
    print(
        f"  {key:7s} rings {usable.sum():6d}  shift / error: median {np.median(shift):.1e}  99th percentile {np.percentile(shift, 99):.1e}  "
        f"99.9th {np.percentile(shift, 99.9):.1e}  largest {shift.max():.1e}"
    )
moved = worst > 0.01
print(
    f"converged rings with any quantity moved by more than 1 % of its error: {int(moved.sum())} of {int(converged.sum())}, in {old.galaxy[moved].nunique()} galaxies"
)
if moved.any():
    ratio = (old.sma / old.r_ref)[moved]
    print(
        f"  their sma / R_ref: smallest {ratio.min():.2f}, median {ratio.median():.2f}; relative gradient error median {old.grad_r_error[moved].median():.2f}"
    )
