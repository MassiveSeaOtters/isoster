"""Outer regularization against a known answer on the round-2 mocks.

For each mock galaxy the noiseless image is fitted freely; that fit is the truth. The noisy
image (``wide`` or ``deep``) is then fitted freely and with each regularization setting,
and every ring is compared with the truth ring of the same semi-major axis. Rings are
grouped by the truth intensity in units of the pixel noise (measured as the robust scatter
of noisy minus noiseless): ``bright`` >= 1, ``faint`` 0.1 to 1, ``noise`` < 0.1.

Usage:
    uv run python benchmarks/outer_regularization/mock_truth.py ARMS.json OUT.csv \
        [--sample huang2013|s4g] [--depth wide] [--n 93] [--workers 10] [--noise-boost 5]

ARMS.json maps an arm name to IsosterConfig overrides. The free fit ("free") always runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MOCK_ROOT = Path("/Volumes/galaxy/isophote/publication_single_band_round2_2026_10_10/mock_data")
ZONES = (("bright", 1.0, np.inf), ("faint", 0.1, 1.0), ("noise", 0.0, 0.1))
QUANTITIES = ("center", "eps", "pa", "intens")


def _fit(image, geometry, overrides):
    from isoster import fit_image
    from isoster.config import IsosterConfig

    cfg = IsosterConfig(
        x0=geometry["x0"], y0=geometry["y0"], eps=float(np.clip(geometry["eps"], 0.05, 0.9)), pa=geometry["pa"],
        sma0=geometry["sma0"], maxsma=geometry["maxsma"], max_retry_first_isophote=5, **overrides,
    )  # fmt: skip
    iso = [i for i in fit_image(image, None, cfg)["isophotes"] if i["sma"] > 0]
    return {k: np.array([i[k] for i in iso], float) for k in ("sma", "x0", "y0", "eps", "pa", "intens", "stop_code")}


def one_galaxy(job):
    sample, name, depth, arms, boost = job
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(REPO))
    from astropy.io import fits

    from benchmarks.exhausted.adapters.huang2013_scenarios import Huang2013ScenariosAdapter

    adapter = Huang2013ScenariosAdapter(root=MOCK_ROOT / sample)
    rows = []
    try:
        clean = adapter.load_galaxy(f"{name}/noiseless_z005")
        noisy = fits.getdata(MOCK_ROOT / sample / name / f"{name}_{depth}_z005.fits").astype(np.float64)
        diff = noisy - clean.image
        sigma_pix = 1.4826 * float(np.median(np.abs(diff - np.median(diff))))
        if boost > 1.0:
            # extra Gaussian noise so the total pixel noise is boost * sigma_pix (seed from the name)
            rng = np.random.default_rng(sum(map(ord, name)))
            noisy = noisy + rng.normal(0.0, sigma_pix * np.sqrt(boost**2 - 1.0), noisy.shape)
            sigma_pix *= boost
        truth = _fit(clean.image, clean.initial_geometry, {})
        for arm, overrides in arms.items():
            fit = _fit(noisy, clean.initial_geometry, overrides)
            # same sma0 and step, so rings pair by index; guard against a different start
            n = min(len(fit["sma"]), len(truth["sma"]))
            if n == 0 or not np.allclose(fit["sma"][:n], truth["sma"][:n], rtol=1e-6):
                rows.append(dict(sample=sample, galaxy=name, depth=depth, arm=arm, error="ring grids differ"))
                continue
            snr = truth["intens"][:n] / sigma_pix
            d_pa = np.abs(np.degrees(fit["pa"][:n] - truth["pa"][:n])) % 180.0
            errors = dict(
                center=np.hypot(fit["x0"][:n] - truth["x0"][:n], fit["y0"][:n] - truth["y0"][:n]),
                eps=np.abs(fit["eps"][:n] - truth["eps"][:n]),
                pa=np.where(truth["eps"][:n] > 0.05, np.minimum(d_pa, 180.0 - d_pa), np.nan),
                intens=np.abs(fit["intens"][:n] / truth["intens"][:n] - 1.0),
            )
            row = dict(sample=sample, galaxy=name, depth=depth, arm=arm, error="", n_rings=n,
                       n_nonzero_stop=int(np.sum(fit["stop_code"][:n] != 0)))  # fmt: skip
            for zone, lo, hi in ZONES:
                sel = (snr >= lo) & (snr < hi)
                row[f"n_{zone}"] = int(sel.sum())
                for q in QUANTITIES:
                    v = errors[q][sel]
                    v = v[np.isfinite(v)]
                    row[f"{q}_{zone}"] = float(np.sqrt(np.mean(v**2))) if v.size else np.nan
            rows.append(row)
    except Exception as exc:  # one bad galaxy must not stop the run
        rows.append(dict(sample=sample, galaxy=name, depth=depth, arm="*", error=f"{type(exc).__name__}: {exc}"[:150]))
    return rows


def summarize(table, arms):
    print("Per zone and quantity: median over galaxies of (arm rms error / free-fit rms error) against the")
    print("noiseless fit, and in brackets the % of galaxies where the arm's error is the smaller one.")
    print("The free row shows the free fit's median rms error itself.")
    free = {r["galaxy"]: r for r in table if r["arm"] == "free"}
    for zone, _, _ in ZONES:
        n_gal = sum(1 for r in free.values() if r.get(f"n_{zone}", 0) and r[f"n_{zone}"] >= 3)
        print(f"\nzone {zone} ({n_gal} galaxies with at least 3 rings):")
        print(f"{'arm':30s}" + "".join(f"{q:>16s}" for q in ("center [px]", "eps", "PA [deg]", "|dI/I|")))
        for arm in arms:
            rows = [
                r
                for r in table
                if r["arm"] == arm and r["galaxy"] in free and free[r["galaxy"]].get(f"n_{zone}", 0) >= 3
            ]
            cells = []
            for q in QUANTITIES:
                a = np.array([r.get(f"{q}_{zone}", np.nan) for r in rows], float)
                f = np.array([free[r["galaxy"]].get(f"{q}_{zone}", np.nan) for r in rows], float)
                ok = np.isfinite(a) & np.isfinite(f) & (f > 0)
                if not ok.any():
                    cells.append("-")
                elif arm == "free":
                    cells.append(f"{np.median(f[ok]):.4g}")
                else:
                    cells.append(f"{np.median(a[ok] / f[ok]):.2f} [{100 * np.mean(a[ok] < f[ok]):3.0f}]")
            print(f"{arm:30s}" + "".join(f"{c:>16s}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("arms")
    parser.add_argument("out")
    parser.add_argument("--sample", default="huang2013")
    parser.add_argument("--depth", default="wide")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--noise-boost", type=float, default=1.0, help="multiply the pixel noise by this factor")
    args = parser.parse_args()
    from astropy.table import Table

    import isoster

    print(f"isoster {isoster.__version__} from {isoster.__file__}")
    arms = {"free": {}}
    arms.update(json.loads(Path(args.arms).read_text()))
    names = sorted(p.name for p in (MOCK_ROOT / args.sample).iterdir() if p.is_dir())
    names = names[:: max(1, len(names) // args.n)][: args.n]
    jobs = [(args.sample, name, args.depth, arms, args.noise_boost) for name in names]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for rs in pool.map(one_galaxy, jobs) for r in rs]
    keys = sorted({k for r in rows for k in r})
    table = [{k: r.get(k, "" if k == "error" else np.nan) for k in keys} for r in rows]
    Table(rows=table).write(args.out, format="csv", overwrite=True)
    bad = [r for r in rows if r.get("error")]
    print(
        f"{args.sample} {args.depth} noise x{args.noise_boost:g}: {len(names)} galaxies, {len(arms)} arms, {len(bad)} failed rows"
    )
    for r in bad[:5]:
        print("  ", r["galaxy"], r["arm"], r["error"])
    summarize(table, arms)


if __name__ == "__main__":
    main()
