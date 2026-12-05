"""U5: the synthetic suite of suite_run.py fitted jointly in two bands (multi-band driver).

Band g is the noisy image of suite_run.py (same seed); band r is twice the noise-free image
plus independent noise of twice the sigma (seed + 1). Same shape in both bands, so the
single-band references (references_<which>.json) score the joint fit. Default
IsosterConfigMB (reference band g), true centre, sma0 10, maxsma 80.

Variants: default (no variance maps), W (variance maps sigma^2 and (2 sigma)^2).
usage: multiband_suite.py {flat,normal} LABEL   (writes suite_<which>_mb_<LABEL>.jsonl)
"""

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EVIDENCE_DATA", os.path.join(HERE, "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "u5"))
os.makedirs(DATA, exist_ok=True)
sys.path.insert(0, HERE)
from suite_run import EPS_SETS, KINDS, PAS, PSFS, SNRS, case_seed  # noqa: E402


def run_case(args):
    kind, eps, pa, psf, snr = args
    import u5_common as uc
    from isoster.multiband import IsosterConfigMB, fit_image_multiband

    seed = case_seed(kind, eps, pa, psf, snr)
    img_g, sigma, truth = uc.make_galaxy(kind, eps=eps, pa=pa, psf_fwhm=psf, snr=snr, seed=seed)
    clean, _, _ = uc.make_galaxy(kind, eps=eps, pa=pa, psf_fwhm=psf, snr=np.inf, seed=seed)
    img_r = 2.0 * clean + np.random.default_rng(seed + 1).normal(0.0, 2.0 * sigma, clean.shape)
    out = []
    for name, use_var in (("default", False), ("W", True)):
        config = IsosterConfigMB(
            bands=["g", "r"], reference_band="g", x0=truth["x0"], y0=truth["y0"], sma0=10.0, maxsma=80.0
        )
        var = [np.full(clean.shape, sigma**2), np.full(clean.shape, 4.0 * sigma**2)] if use_var else None
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fit_image_multiband([img_g, img_r], None, config, variance_maps=var)
        rec = dict(kind=kind, eps_true=eps, pa_true=pa, psf=psf, snr=snr, variant=name, seconds=round(time.time() - t0, 4))
        rec.update(uc.outcome(res))
        rings = uc.rings(res)
        rec.update(
            sma=[float(i["sma"]) for i in rings],
            eps=[float(i["eps"]) for i in rings],
            pa=[float(i["pa"]) for i in rings],
            x0=[float(i["x0"]) for i in rings],
            y0=[float(i["y0"]) for i in rings],
            intens=[float(i["intens_g"]) for i in rings],
            code=[int(i["stop_code"]) for i in rings],
        )
        out.append(rec)
    return out


if __name__ == "__main__":
    import u5_common as uc

    which, label = sys.argv[1], sys.argv[2]
    uc.banner(f"multiband_suite.py {which} {label}")
    jobs = [(k, e, p, f, s) for k in KINDS for e in EPS_SETS[which] for p in PAS for f in PSFS for s in SNRS]
    path = os.path.join(DATA, f"suite_{which}_mb_{label}.jsonl")
    t0 = time.time()
    with open(path, "w") as fh, ProcessPoolExecutor(max_workers=16) as pool:
        for recs in pool.map(run_case, jobs, chunksize=1):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
    print(f"wrote {path}: {len(jobs)} cases x 2 variants in {time.time() - t0:.0f}s")
