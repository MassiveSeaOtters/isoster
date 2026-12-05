"""U5: the research study's 20 flattest SGA-2020 galaxies (exp09) with the isoster under test.

Selection, images, mask, variance map, centre and radii exactly as
`outputs/research_edge_on/exp09_sga.py` with `sga_load.py` (both functions copied here):
14 flattest of benchmark_sample1 and 6 flattest of the demo sample (catalogue BA 0.31-0.39),
r band, read-only from SGA_ISOSTER_ROOT. Usable rings at 0.4-0.8 maxsma give the median eps
and PA compared with the catalogue.

Runs: default (eps 0.2, PA 0, sma0 10), sma0=30, default_WLS (pipeline variance map),
catalogue start. usage: sga_flat.py LABEL   (writes sga_flat_<LABEL>.json)
"""

import json
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EVIDENCE_DATA", os.path.join(HERE, "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "u5"))
os.makedirs(DATA, exist_ok=True)
sys.path.insert(0, HERE)
import u5_common as uc  # noqa: E402

ROOT = os.environ.get("SGA_ISOSTER_ROOT", "/Volumes/galaxy/isophote/sga2020")


def flattest(n=14, source="benchmark"):
    if source == "benchmark":
        t = Table.read(os.path.join(ROOT, "data/benchmark_sample1_v2.fits"))
        sub = "data/benchmark_sample1"
    else:
        t = Table.read(os.path.join(ROOT, "data/demo/demo_sample.fits"))
        sub = "data/demo"
    t = t[np.argsort(np.array(t["BA"]))]
    rows = [r for r in t if os.path.isdir(os.path.join(ROOT, sub, str(r["GROUP_NAME"])))][:n]
    return [(os.path.join(ROOT, sub, str(r["GROUP_NAME"])), r) for r in rows]


def load(folder, band="r"):
    g = os.path.basename(folder)
    img = fits.getdata(os.path.join(folder, f"{g}-largegalaxy-image-{band}.fits.fz")).astype(np.float64)
    ivar = fits.getdata(os.path.join(folder, f"{g}-largegalaxy-invvar-{band}.fits.fz")).astype(np.float64)
    var = np.where(ivar > 0, 1.0 / np.where(ivar > 0, ivar, 1.0), np.nan)
    mask = fits.getdata(os.path.join(folder, f"{g}-mask.fits"), extname="COMBINED") > 0
    mask |= ~np.isfinite(img)
    ef = [f for f in os.listdir(folder) if f.endswith("-ellipse.fits")][0]
    e = Table.read(os.path.join(folder, ef))[0]
    geom = dict(x0=float(e["X0"]), y0=float(e["Y0"]), majoraxis=float(e["MAJORAXIS"]))
    return img, var, mask, geom


def outer_stats(sma, eps, pa, codes, maxsma):
    sma, eps, pa, codes = map(np.asarray, (sma, eps, pa, codes))
    sel = (sma >= 0.4 * maxsma) & (sma <= 0.8 * maxsma) & np.isin(codes, (0, 1, 2))
    if not sel.any():
        return np.nan, np.nan
    p = np.degrees(pa[sel]) % 180
    p0 = np.median(p)
    p = (p - p0 + 90) % 180 - 90 + p0
    return float(np.median(eps[sel])), float(np.median(p) % 180)


def main(label):
    uc.banner(f"sga_flat.py {label}")
    records = []
    for folder, row in flattest(14, "benchmark") + flattest(6, "demo"):
        img, var, mask, g = load(folder)
        h, w = img.shape
        maxsma = float(min(0.75 * g["majoraxis"], min(h, w) / 2 - 2))
        cat_eps, cat_pa = 1 - float(row["BA"]), (90 + float(row["PA"])) % 180
        base = dict(x0=g["x0"], y0=g["y0"], maxsma=maxsma)
        line = []
        for run, cfg, use_var in (
            ("default", {}, False),
            ("sma0=30", {"sma0": 30.0}, False),
            ("default_WLS", {}, True),
            ("catalogue", {"eps": cat_eps, "pa": np.radians(cat_pa)}, False),
        ):
            res = uc.run_fit(img, dict(base, **cfg), variance_map=var if use_var else None, mask=mask)
            rr = uc.ring_arrays(res)
            e_o, p_o = outer_stats(rr["sma"], rr["eps"], rr["pa"], rr["code"], maxsma)
            rec = dict(galaxy=os.path.basename(folder), run=run, eps_out=e_o, pa_out=p_o, cat_eps=cat_eps, cat_pa=cat_pa)
            rec.update(uc.outcome(res))
            rec.update(rr)
            rec["n_good"] = int(sum(c in (0, 1, 2) for c in rr["code"]))
            records.append(rec)
            state = "FAIL" if rec["fail"] else ("rescued" if rec["rescued"] else "ok")
            line.append(f"{run}: {state} {rec['n_good']} {e_o:.2f} {p_o:.0f}")
        print(f"{os.path.basename(folder):24s} {cat_eps:5.2f} {cat_pa:6.1f} | " + " | ".join(line), flush=True)

    with open(os.path.join(DATA, f"sga_flat_{label}.json"), "w") as fh:
        json.dump(records, fh)
    print("\nper run (of 20): first-ring failures, rescued fits, median |eps_out - cat| over fits that ran")
    for run in dict.fromkeys(r["run"] for r in records):
        sel = [r for r in records if r["run"] == run]
        de = [abs(r["eps_out"] - r["cat_eps"]) for r in sel if not r["fail"] and np.isfinite(r["eps_out"])]
        failed = [r["galaxy"] for r in sel if r["fail"]]
        print(
            f"  {run:12s} fail {len(failed)}/20 {failed}  rescued {sum(r['rescued'] for r in sel)}/20  "
            f"median |deps| {np.median(de):.3f} (n {len(de)})"
        )


if __name__ == "__main__":
    main(sys.argv[1])
