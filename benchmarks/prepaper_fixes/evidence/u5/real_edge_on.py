"""U5: the research study's eight real edge-on disks (exp10, exp18) with the isoster under test.

Images, mask, centre, noise and radii exactly as `outputs/research_edge_on/exp10_edgeon_real.py`
(the `prepare` and `outer` functions are copied from there): Legacy Survey DR9 r-band 512-px
cutouts in `outputs/research_edge_on/cutouts/`, SGA-2020 catalogue BA 0.116-0.209. Usable rings
(stop code 0, 1, 2) at 0.3-0.7 a25 give the median eps and PA compared with the catalogue.

Runs (configuration only):
  default        default start (eps 0.2, PA 0), no variance map
  default_WLS    the same with a constant variance map (sky sigma^2)
  catalogue      start at the catalogue eps / PA
  EA             default start, use_eccentric_anomaly=True
  EA_WLS         EA with the constant variance map

usage: real_edge_on.py LABEL   (writes real_edge_on_<LABEL>.json)
"""

import json
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.segmentation import detect_sources
from scipy.ndimage import binary_dilation, gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EVIDENCE_DATA", os.path.join(HERE, "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "u5"))
os.makedirs(DATA, exist_ok=True)
sys.path.insert(0, HERE)
import u5_common as uc  # noqa: E402

CAT = {  # name: (BA, PA_astro deg, D25 arcmin) from sga2020_short.fits (exp10)
    "UGC05426": (0.116, 176.5, 1.30),
    "UGC11785": (0.130, 60.2, 1.36),
    "UGC10738": (0.156, 48.1, 1.20),
    "UGC05138": (0.159, 170.9, 1.22),
    "UGC08783": (0.164, 37.7, 1.17),
    "UGC09239": (0.185, 19.8, 1.40),
    "UGC08717": (0.200, 128.3, 1.08),
    "IC0897": (0.209, 74.4, 1.26),
}
CUTOUTS = os.path.join(uc.RESEARCH, "cutouts")
RUNS = {
    "default": ({}, False),
    "default_WLS": ({}, True),
    "catalogue": (None, False),
    "EA": ({"use_eccentric_anomaly": True}, False),
    "EA_WLS": ({"use_eccentric_anomaly": True}, True),
}


def prepare(name):
    """Image (sky-subtracted), sky sigma, segmentation mask and peak centre (exp10)."""
    img = fits.getdata(os.path.join(CUTOUTS, f"{name}-r.fits")).astype(np.float64)
    if img.ndim == 3:
        img = img[0]
    _, med, std = sigma_clipped_stats(img, sigma=3.0)
    img = img - med
    seg = detect_sources(gaussian_filter(img, 1.0), 3 * std, npixels=10)
    h, w = img.shape
    sm = gaussian_filter(img, 2.0)
    c = (h - 1) / 2
    win = sm[int(c) - 6 : int(c) + 7, int(c) - 6 : int(c) + 7]
    iy, ix = np.unravel_index(np.argmax(win), win.shape)
    y0, x0 = float(iy + int(c) - 6), float(ix + int(c) - 6)
    mask = np.zeros(img.shape, bool)
    if seg is not None:
        lab = seg.data
        own = lab[int(y0), int(x0)]
        mask = binary_dilation((lab > 0) & (lab != own), iterations=2)
    return img, std, mask, x0, y0


def outer(sma, eps, pa, codes, lo, hi):
    """Median eps and PA (deg, image frame) of usable rings with lo <= sma <= hi (exp10)."""
    sma, eps, pa, codes = map(np.asarray, (sma, eps, pa, codes))
    sel = (sma >= lo) & (sma <= hi) & np.isin(codes, (0, 1, 2))
    if not sel.any():
        return np.nan, np.nan
    p = np.degrees(pa[sel]) % 180
    p0 = np.median(p)
    p = (p - p0 + 90) % 180 - 90 + p0
    return float(np.median(eps[sel])), float(np.median(p) % 180)


def main(label):
    uc.banner(f"real_edge_on.py {label}")
    records = []
    for name, (ba, pa_astro, d25) in CAT.items():
        img, sigma, mask, x0, y0 = prepare(name)
        a25 = d25 * 60 / 0.262 / 2
        cat_eps, cat_pa = 1 - ba, (90 + pa_astro) % 180
        line = [f"{name:9s} cat=({cat_eps:.2f},{cat_pa:5.1f})"]
        for run, (cfg_over, use_var) in RUNS.items():
            if cfg_over is None:
                cfg_over = {"eps": cat_eps, "pa": np.radians(cat_pa)}
            res = uc.run_fit(
                img,
                dict(x0=x0, y0=y0, maxsma=0.8 * a25, **cfg_over),
                mask=mask,
                variance_map=np.full(img.shape, sigma**2) if use_var else None,
            )
            rr = uc.ring_arrays(res)
            e_o, p_o = outer(rr["sma"], rr["eps"], rr["pa"], rr["code"], 0.3 * a25, 0.7 * a25)
            rec = dict(galaxy=name, run=run, eps_out=e_o, pa_out=p_o, cat_eps=cat_eps, cat_pa=cat_pa, a25=a25)
            rec.update(uc.outcome(res))
            rec.update(rr)
            rec["n_good"] = int(sum(c in (0, 1, 2) for c in rr["code"]))
            records.append(rec)
            state = "FAIL" if rec["fail"] else ("rescued" if rec["rescued"] else "ok")
            line.append(f"{run}: {state} {rec['n_good']} {e_o:.3f} {p_o:.1f}")
        print(line[0] + "\n    " + "\n    ".join(line[1:]), flush=True)

    with open(os.path.join(DATA, f"real_edge_on_{label}.json"), "w") as fh:
        json.dump(records, fh)
    print("\nper run (of 8): first-ring failures, rescued fits; over fits that ran: median |eps_out - cat|,")
    print("median |PA_out - cat| (deg), mean usable rings")
    for run in RUNS:
        sel = [r for r in records if r["run"] == run]
        ok = [r for r in sel if not r["fail"]]
        de = [abs(r["eps_out"] - r["cat_eps"]) for r in ok if np.isfinite(r["eps_out"])]
        dp = [abs((r["pa_out"] - r["cat_pa"] + 90) % 180 - 90) for r in ok if np.isfinite(r["pa_out"])]
        print(
            f"  {run:12s} fail {sum(r['fail'] for r in sel)}/8  rescued {sum(r['rescued'] for r in sel)}/8  "
            f"median |deps| {np.median(de) if de else np.nan:.3f} (n {len(de)})  "
            f"median |dPA| {np.median(dp) if dp else np.nan:.1f}  "
            f"rings {np.mean([r['n_good'] for r in ok]) if ok else 0:.0f}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
