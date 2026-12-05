"""U5: reference ellipticity profiles for the synthetic suite (run once, with the code after U5).

As in the research study (exp08_suite.run_case): the noise-free image of each case, fitted
from the true centre, eps and PA (sma0 10, maxsma 80). The research fell back to a
moment-started fit with its first-ring fix where the truth start failed (20 bulge + disk
cases, whose sma 10 isophote is much rounder than the disk); here the same fit call falls
back by itself to the moment rescue added in U5. Where no fit gives 10 usable rings, the
reference is the input eps. The same references score the runs before and after U5.

usage: suite_references.py {flat,normal}   (writes references_<which>.json)
"""

import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EVIDENCE_DATA", os.path.join(HERE, "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "u5"))
os.makedirs(DATA, exist_ok=True)
sys.path.insert(0, HERE)
from suite_run import EPS_SETS, KINDS, PAS, PSFS, SNRS  # noqa: E402


def reference(args):
    kind, eps, pa, psf, snr = args
    import u5_common as uc

    seed = zlib.crc32(f"{kind}{eps}{pa}{psf}{snr}".encode())
    clean, _, truth = uc.make_galaxy(kind, eps=eps, pa=pa, psf_fwhm=psf, snr=np.inf, seed=seed)
    res = uc.run_fit(clean, dict(x0=truth["x0"], y0=truth["y0"], eps=min(eps, 0.95), pa=pa, sma0=10.0, maxsma=80.0))
    good = [i for i in uc.rings(res) if i["stop_code"] in (0, 1, 2)]
    key = f"{kind}|{eps}|{pa}|{psf}|{snr}"
    if len(good) >= 10 and not res.get("first_isophote_failure"):
        label = "truth+rescue" if res.get("first_isophote_moment_rescue") else "truth"
        return key, dict(label=label, sma=[float(i["sma"]) for i in good], eps=[float(i["eps"]) for i in good])
    return key, dict(label="input", sma=None, eps=None)


if __name__ == "__main__":
    import u5_common as uc

    which = sys.argv[1]
    uc.banner(f"suite_references.py {which}")
    jobs = [(k, e, p, f, s) for k in KINDS for e in EPS_SETS[which] for p in PAS for f in PSFS for s in SNRS]
    with ProcessPoolExecutor(max_workers=16) as pool:
        refs = dict(pool.map(reference, jobs, chunksize=1))
    with open(os.path.join(DATA, f"references_{which}.json"), "w") as fh:
        json.dump(refs, fh)
    labels = [r["label"] for r in refs.values()]
    print({lab: labels.count(lab) for lab in sorted(set(labels))})
    by_kind = {}
    for key, ref in refs.items():
        by_kind.setdefault((key.split("|")[0], ref["label"]), 0)
        by_kind[(key.split("|")[0], ref["label"])] += 1
    print("by kind and label:", by_kind)
