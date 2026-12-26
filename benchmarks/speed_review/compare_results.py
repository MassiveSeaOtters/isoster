"""How far the fit under test moves from a saved reference, when the two are not bit-identical.

    uv run python benchmarks/speed_review/compare_results.py JOBS.pkl REF.pkl [control [AMPLITUDE [SEED]]]

JOBS.pkl and REF.pkl are the cutouts and the reference written by
``benchmarks/harmonic_gradient/sga_bare_fit.py`` (``jobs`` and ``save``). For each of its 12
configurations this prints the number of rings whose stop code or iteration count changed,
and the shift of each stored quantity in units of its reported 1-sigma error. Every ring that
moves by more than 1 % of an error is listed.

With ``control`` every pixel of every image is multiplied by 1 + AMPLITUDE * (a standard normal
number), AMPLITUDE 1e-13 by default. Run it with the version of isoster that wrote the reference
(put that checkout first on PYTHONPATH). This measures how far the unchanged code moves when its
input changes in the 13th digit: rings that have not settled amplify such a change, and a change
of code path that only alters rounding cannot be asked to do better than this. (In the
2026-12-02 review the control ran the 1.4.1 code with the compiled iteration switched off, which
was the 1.4.0 code path.)
"""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harmonic_gradient"))
from sga_bare_fit import ARMS, fit_arm  # noqa: E402

QUANTITIES = ("intens", "x0", "y0", "eps", "pa", "a3", "b3", "a4", "b4")
LISTING_LIMIT = 0.01  # in units of the reported error


def compare(jobs, reference):
    totals = dict(rings=0, stop=0, niter=0, listed=0)
    for name in ARMS:
        n_rings = n_stop = n_niter = n_ring_count = 0
        shifts = {quantity: [] for quantity in QUANTITIES}
        listed = []
        for galaxy, (old_fit, new_fit) in enumerate(zip(reference[name], fit_arm(jobs, name))):
            if len(old_fit) != len(new_fit):
                n_ring_count += 1
                continue
            for old, new in zip(old_fit, new_fit):
                n_rings += 1
                n_stop += old["stop_code"] != new["stop_code"]
                n_niter += old["niter"] != new["niter"]
                if old["stop_code"] != new["stop_code"]:
                    listed.append(
                        f"galaxy {galaxy} sma {old['sma']:.2f}: stop code {old['stop_code']} -> {new['stop_code']}"
                    )
                    continue
                worst, worst_quantity = 0.0, ""
                for quantity in QUANTITIES:
                    error = old.get(quantity + "_err", 0.0)
                    if quantity not in old or not error or not np.isfinite(error) or error <= 0:
                        continue
                    difference = new[quantity] - old[quantity]
                    if quantity == "pa":
                        difference = (difference + np.pi / 2) % np.pi - np.pi / 2
                    shift = abs(difference) / error
                    shifts[quantity].append(shift)
                    if shift > worst:
                        worst, worst_quantity = shift, quantity
                if worst > LISTING_LIMIT:
                    listed.append(
                        f"galaxy {galaxy} sma {old['sma']:.2f} stop {old['stop_code']} niter {old['niter']}: "
                        f"{worst_quantity} moved by {worst:.3f} of its error"
                    )
        every_shift = np.concatenate([np.asarray(values) for values in shifts.values() if values] or [np.zeros(1)])
        print(
            f"{name:14s} rings {n_rings:5d}  stop code changed {n_stop}  iteration count changed {n_niter}  "
            f"fits with another ring count {n_ring_count}  shift/error: median {np.median(every_shift):.1e} "
            f"99th percentile {np.percentile(every_shift, 99):.1e} largest {every_shift.max():.1e}"
        )
        for line in listed:
            print("      " + line)
        totals["rings"] += n_rings
        totals["stop"] += n_stop
        totals["niter"] += n_niter
        totals["listed"] += len(listed)
    print(
        f"all configurations: rings {totals['rings']}  stop code changed {totals['stop']}  "
        f"iteration count changed {totals['niter']}  rings listed {totals['listed']}"
    )


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    with open(sys.argv[1], "rb") as handle:
        loaded_jobs = pickle.load(handle)
    if len(sys.argv) > 3 and sys.argv[3] == "control":
        amplitude = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-13
        rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 20261202)
        loaded_jobs = [
            (image * (1.0 + amplitude * rng.standard_normal(image.shape)), mask, variance, start)
            for image, mask, variance, start in loaded_jobs
        ]
        print(f"control: images perturbed by {amplitude:g} relative")
    with open(sys.argv[2], "rb") as handle:
        compare(loaded_jobs, pickle.load(handle))
