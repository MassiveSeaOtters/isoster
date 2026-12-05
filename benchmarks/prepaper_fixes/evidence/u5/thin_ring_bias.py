"""U5: the bias of thin inner rings on the current branch (research exp11 part 1), and the flag.

Exponential disks (r_e 15 px, 201 px, PA 0.3, seed 7), no PSF, noise-free and S/N 200,
fitted from the truth (true centre, eps, PA; maxsma 80) with polar-angle and with
eccentric-anomaly sampling. Median (eps_fit - eps_true) of usable rings in bins of the
true minor axis b = sma (1 - eps_true), and split by the minor_axis_below_one_pixel flag
(which uses the fitted eps).

usage: thin_ring_bias.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import u5_common as uc  # noqa: E402

BINS = [0, 0.5, 1, 1.5, 2, 3, 5, 10, 1e9]


def binned(b, de):
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = (b >= lo) & (b < hi)
        out.append(f"{np.median(de[sel]):+.3f}({sel.sum()})" if sel.any() else "   -    ")
    return " ".join(f"{x:>11s}" for x in out)


uc.banner("thin_ring_bias.py")
print("median (eps_fit - eps_true) in bins of b = sma (1 - eps_true) [px] (n rings) | flagged / not flagged")
print(f"{'case':30s} " + " ".join(f"{f'[{lo},{hi})':>11s}" for lo, hi in zip(BINS[:-1], BINS[1:])))
for eps in (0.7, 0.8, 0.9, 0.95):
    for snr in (np.inf, 200.0):
        img, sigma, truth = uc.make_galaxy("disk", eps=eps, pa=0.3, snr=snr, seed=7)
        for label, extra in (("phi", {}), ("E", {"use_eccentric_anomaly": True})):
            res = uc.run_fit(img, dict(x0=truth["x0"], y0=truth["y0"], eps=eps, pa=0.3, maxsma=80.0, **extra))
            good = [i for i in uc.rings(res) if i["stop_code"] in (0, 1, 2)]
            s = np.array([i["sma"] for i in good])
            e = np.array([i["eps"] for i in good])
            flag = np.array([i["minor_axis_below_one_pixel"] for i in good])
            de = e - eps
            split = (
                f"flagged {np.median(de[flag]):+.3f}({flag.sum()}) / not {np.median(de[~flag]):+.3f}({(~flag).sum()})"
            )
            print(f"eps {eps} S/N {snr:>5} {label:5s}      " + binned(s * (1 - eps), de) + " | " + split)
