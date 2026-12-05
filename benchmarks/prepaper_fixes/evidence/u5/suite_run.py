"""U5: the research study's synthetic suite (exp08) refitted with the isoster under test.

Same galaxies and noise seeds as `outputs/research_edge_on/exp08_suite.py`: four kinds
(Sersic n 1.5, exponential disk, bulge + disk, boxy disk), true PA 0.3 / 1.0 / 2.2 rad,
PSF FWHM 0 or 3 px, S/N 50 or 200 at r_e; flat set eps 0.6-0.95 (288 cases), normal set
eps 0.1-0.5 (240 cases). Every fit: sma0 10, maxsma 80, default start (eps 0.2, PA 0).

Variants (configuration only; no research switches exist on this branch):
  default  true centre given
  W        true centre, variance map = true sigma^2 (weighted least squares)
  D        no centre given: the default centre, (w - 1) / 2 = 100 = the true centre since U3b
  EA       true centre, use_eccentric_anomaly=True

Writes the per-ring results of every fit to suite_<which>_<label>.jsonl (the case's true
eps and PA are eps_true and pa_true; eps and pa are the ring arrays); the summary
(suite_summarize.py) scores them against references_<which>.json.

usage: suite_run.py {flat,normal} LABEL
"""

import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EVIDENCE_DATA", os.path.join(HERE, "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "u5"))
os.makedirs(DATA, exist_ok=True)
sys.path.insert(0, HERE)

EPS_SETS = {"flat": (0.6, 0.7, 0.8, 0.85, 0.9, 0.95), "normal": (0.1, 0.2, 0.3, 0.4, 0.5)}
KINDS = ("sersic", "disk", "bulge+disk", "boxy")
PAS = (0.3, 1.0, 2.2)
PSFS = (0.0, 3.0)
SNRS = (50.0, 200.0)
VARIANTS = {
    "default": ({}, False, False),
    "W": ({}, True, False),
    "D": ({}, False, True),
    "EA": ({"use_eccentric_anomaly": True}, False, False),
}


def case_seed(kind, eps, pa, psf, snr):
    """The research study's seed for one case (exp08_suite.run_case)."""
    return zlib.crc32(f"{kind}{eps}{pa}{psf}{snr}".encode())


def run_case(args):
    kind, eps, pa, psf, snr = args
    import u5_common as uc

    img, sigma, truth = uc.make_galaxy(kind, eps=eps, pa=pa, psf_fwhm=psf, snr=snr, seed=case_seed(kind, eps, pa, psf, snr))
    out = []
    for name, (cfg_over, use_var, default_centre) in VARIANTS.items():
        cfg = dict(sma0=10.0, maxsma=80.0, **cfg_over)
        if not default_centre:
            cfg.update(x0=truth["x0"], y0=truth["y0"])
        t0 = time.time()
        res = uc.run_fit(img, cfg, variance_map=np.full(img.shape, sigma**2) if use_var else None)
        rec = dict(kind=kind, eps_true=eps, pa_true=pa, psf=psf, snr=snr, variant=name, seconds=round(time.time() - t0, 4))
        rec.update(uc.outcome(res))
        rec.update(uc.ring_arrays(res))
        out.append(rec)
    return out


if __name__ == "__main__":
    import u5_common as uc

    which, label = sys.argv[1], sys.argv[2]
    uc.banner(f"suite_run.py {which} {label}")
    jobs = [(k, e, p, f, s) for k in KINDS for e in EPS_SETS[which] for p in PAS for f in PSFS for s in SNRS]
    path = os.path.join(DATA, f"suite_{which}_{label}.jsonl")
    t0 = time.time()
    with open(path, "w") as fh, ProcessPoolExecutor(max_workers=16) as pool:
        for recs in pool.map(run_case, jobs, chunksize=1):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
    print(f"wrote {path}: {len(jobs)} cases x {len(VARIANTS)} variants in {time.time() - t0:.0f}s")
