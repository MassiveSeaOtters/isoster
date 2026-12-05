"""U5: before -> after on the real galaxies (real_edge_on_*.json, sga_flat_*.json).

For every (galaxy, run): fits that ran before must be identical ring for ring after (sma, eps,
pa, x0, y0, intens, stop code); fits that failed before are listed with their outcome after.
Also counts the rings flagged minor_axis_below_one_pixel after U5 and their eps against the
rings just outside them.

usage: real_compare.py
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EVIDENCE_DATA", os.path.join(HERE, "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "u5"))
os.makedirs(DATA, exist_ok=True)
RING_KEYS = ("sma", "eps", "pa", "x0", "y0", "intens", "code")


def identical(a, b):
    return all(
        len(a[k]) == len(b[k]) and np.array_equal(np.asarray(a[k], float), np.asarray(b[k], float), equal_nan=True)
        for k in RING_KEYS
    )


for name in ("real_edge_on", "sga_flat"):
    with open(os.path.join(DATA, f"{name}_before.json")) as fh:
        before = {(r["galaxy"], r["run"]): r for r in json.load(fh)}
    with open(os.path.join(DATA, f"{name}_after.json")) as fh:
        after = {(r["galaxy"], r["run"]): r for r in json.load(fh)}
    worked = [k for k in before if not before[k]["fail"]]
    same = sum(identical(before[k], after[k]) for k in worked)
    print(f"{name}: fits that ran before {len(worked)}, identical after {same}")
    for k in before:
        if before[k]["fail"]:
            a = after[k]
            state = "FAIL" if a["fail"] else ("rescued" if a["rescued"] else "ok")
            print(f"    failed before: {k[0]:24s} {k[1]:12s} -> {state}, {a['n_good']} usable rings, eps_out {a['eps_out']:.3f} (cat {a['cat_eps']:.2f})")
    flagged = [(r["sma"][i], r["eps"][i]) for r in after.values() for i in range(len(r.get("thin", []))) if r["thin"][i]]
    n_rings = sum(len(r.get("thin", [])) for r in after.values())
    print(f"    after: rings flagged minor_axis_below_one_pixel {len(flagged)} of {n_rings}; largest flagged sma {max(s for s, _ in flagged):.2f}" if flagged else "    no flagged ring")
