"""Update modes on noiseless round-2 mocks: difference from the default fit, iterations, time.

    uv run python benchmarks/speed_review/noiseless_update_modes.py ARMS.json [--sample huang2013] [--n 93]

``benchmarks/outer_regularization/mock_truth.py`` takes the default fit of the noiseless image
as the truth for every arm. This script checks that choice: it fits the noiseless image with
the default settings and with each arm of ARMS.json and prints, per arm, the median over
galaxies of the rms difference from the default fit (rings that converge in both), the
iterations per ring, the fraction of rings that do not stop with code 0, and the fit time.
Without noise two correct algorithms must agree, so a large difference here means an arm has
not converged to the same ellipse.
"""

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MOCK_ROOT = Path("/Volumes/galaxy/isophote/publication_single_band_round2_2026_10_10/mock_data")
KEYS = ("sma", "x0", "y0", "eps", "pa", "intens", "stop_code", "niter")


def fit(image, geometry, overrides):
    from isoster import fit_image
    from isoster.config import IsosterConfig

    config = IsosterConfig(
        x0=geometry["x0"],
        y0=geometry["y0"],
        eps=float(np.clip(geometry["eps"], 0.05, 0.9)),
        pa=geometry["pa"],
        sma0=geometry["sma0"],
        maxsma=geometry["maxsma"],
        max_retry_first_isophote=5,
        **overrides,
    )
    best = np.inf
    for _ in range(3):
        started = time.perf_counter()
        rings = [ring for ring in fit_image(image, None, config)["isophotes"] if ring["sma"] > 0]
        best = min(best, time.perf_counter() - started)
    return {key: np.array([ring[key] for ring in rings], float) for key in KEYS}, best


def one_galaxy(job):
    sample, name, arms = job
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(REPO))
    from benchmarks.exhausted.adapters.huang2013_scenarios import Huang2013ScenariosAdapter

    clean = Huang2013ScenariosAdapter(root=MOCK_ROOT / sample).load_galaxy(f"{name}/noiseless_z005")
    reference, reference_time = fit(clean.image, clean.initial_geometry, {})
    rows = {
        "default": dict(
            niter=reference["niter"].mean(), not_converged=np.mean(reference["stop_code"] != 0), time=reference_time
        )
    }
    for arm, overrides in arms.items():
        result, seconds = fit(clean.image, clean.initial_geometry, overrides)
        row = dict(niter=result["niter"].mean(), not_converged=np.mean(result["stop_code"] != 0), time=seconds)
        n = min(len(result["sma"]), len(reference["sma"]))
        if n and np.allclose(result["sma"][:n], reference["sma"][:n], rtol=1e-6):
            both = (result["stop_code"][:n] == 0) & (reference["stop_code"][:n] == 0)
            d_pa = np.abs(np.degrees(result["pa"][:n] - reference["pa"][:n])) % 180.0
            d_pa = np.where(reference["eps"][:n] > 0.05, np.minimum(d_pa, 180.0 - d_pa), np.nan)
            differences = dict(
                center=np.hypot(result["x0"][:n] - reference["x0"][:n], result["y0"][:n] - reference["y0"][:n]),
                eps=np.abs(result["eps"][:n] - reference["eps"][:n]),
                pa=d_pa,
                intens=np.abs(result["intens"][:n] / reference["intens"][:n] - 1.0),
            )
            for key, values in differences.items():
                values = values[both & np.isfinite(values)]
                row[key] = float(np.sqrt(np.mean(values**2))) if values.size else np.nan
        rows[arm] = row
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("arms")
    parser.add_argument("--sample", default="huang2013")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    arms = json.loads(Path(args.arms).read_text())
    names = sorted(p.name for p in (MOCK_ROOT / args.sample).iterdir() if p.is_dir())
    names = names[:: max(1, len(names) // args.n)][: args.n]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one_galaxy, [(args.sample, name, arms) for name in names]))
    print(f"{args.sample}, noiseless, {len(results)} galaxies; medians over galaxies")
    print(
        f"{'arm':22s}{'iter/ring':>10s}{'not stop 0':>12s}{'time [ms]':>11s}{'time/default':>14s}   rms difference from the default fit: centre [px], eps, PA [deg], |dI/I|"
    )
    for arm in ["default", *arms]:
        column = lambda key: np.array([galaxy[arm].get(key, np.nan) for galaxy in results], float)  # noqa: E731
        ratio = np.median(column("time") / np.array([galaxy["default"]["time"] for galaxy in results]))
        line = f"{arm:22s}{np.median(column('niter')):10.2f}{np.median(column('not_converged')):12.3f}{np.median(column('time')) * 1e3:11.1f}{ratio:14.2f}"
        if arm != "default":
            line += "   " + "  ".join(f"{np.nanmedian(column(key)):.2e}" for key in ("center", "eps", "pa", "intens"))
            line += "   90th percentile: " + "  ".join(
                f"{np.nanpercentile(column(key), 90):.2e}" for key in ("center", "eps", "pa", "intens")
            )
        print(line)
