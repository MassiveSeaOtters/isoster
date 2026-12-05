"""U3 (a) targeted experiment: thin galaxies, where clipping one of the two gradient rings matters.

The standard harness sets hold no galaxy flatter than eps 0.6, so they cannot show the
effect of clipping both gradient rings (the sign flip of the edge-on study at eps >= 0.9).
This fits single-band Sersic (n 1.5) and exponential-disk mocks with eps 0.6-0.95, three
PAs, S/N 50 and 200 (per pixel at r_e), with and without a variance map, from the default
start (eps 0.2, PA 0) at the true centre, maxsma 80. Truth = the noiseless image.

Run from the checkout under test (its isoster is imported first):
    cd <checkout> && uv run --project <live> --extra dev python <this file> <label>
Writes outputs/benchmark_prepaper_fixes/u3/a_thin_<label>.json and prints a summary.
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.special import gammaincinv

sys.path.insert(0, os.getcwd())
import isoster  # noqa: E402
from isoster import IsosterConfig, fit_image  # noqa: E402
from isoster.model import build_isoster_model  # noqa: E402

OUT = Path(__file__).resolve().parents[4] / "outputs/benchmark_prepaper_fixes/rerun/u3"
OUT.mkdir(parents=True, exist_ok=True)
SIZE = 201
CENTRE = 100.0
R_E = 15.0
I_E = 100.0


def galaxy(n, eps, pa, snr, seed):
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(float)
    dx, dy = xx - CENTRE, yy - CENTRE
    x_rot = dx * np.cos(pa) + dy * np.sin(pa)
    y_rot = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.hypot(x_rot, y_rot / (1.0 - eps))
    b_n = gammaincinv(2 * n, 0.5)
    truth = I_E * np.exp(-b_n * ((radius / R_E) ** (1.0 / n) - 1.0))
    sigma = I_E / snr
    return truth + np.random.default_rng(seed).normal(0.0, sigma, truth.shape), truth, sigma, radius


def pa_difference(a, b):
    d = (a - b) % np.pi
    return min(d, np.pi - d)


def main(label):
    warnings.simplefilter("ignore")
    print(f"isoster at {isoster.__file__}")
    rows = []
    seed = 0
    for kind, n in (("sersic", 1.5), ("disk", 1.0)):
        for eps in (0.6, 0.7, 0.8, 0.9, 0.95):
            for pa in (0.3, 1.0, 2.2):
                for snr in (50.0, 200.0):
                    seed += 1
                    image, truth, sigma, radius = galaxy(n, eps, pa, snr, seed)
                    for with_variance in (False, True):
                        variance = np.full(image.shape, sigma**2) if with_variance else None
                        result = fit_image(
                            image, None, IsosterConfig(x0=CENTRE, y0=CENTRE, maxsma=80.0), variance_map=variance
                        )
                        isophotes = result["isophotes"]
                        good = [i for i in isophotes if i["sma"] > 0 and i["stop_code"] in (0, 1, 2)]
                        mid = [i for i in good if 5.0 <= i["sma"] <= 40.0]
                        model = build_isoster_model(image.shape, isophotes)
                        zone = (radius < 3.0 * R_E) & (truth > 0)
                        rows.append(
                            dict(
                                kind=kind,
                                eps=eps,
                                pa=pa,
                                snr=snr,
                                variance=with_variance,
                                first_isophote_failure=bool(result.get("first_isophote_failure", False)),
                                n_rings=len([i for i in isophotes if i["sma"] > 0]),
                                n_good=len(good),
                                eps_error=float(np.median([abs(i["eps"] - eps) for i in mid])) if mid else None,
                                pa_error=float(np.median([pa_difference(i["pa"], pa) for i in mid])) if mid else None,
                                model_frac=float(np.median(np.abs(model[zone] - truth[zone]) / truth[zone])),
                            )
                        )
    (OUT / f"a_thin_{label}.json").write_text(json.dumps(rows, indent=1))
    print(f"{'eps':>5} {'var':>5} {'fail':>5} {'good rings':>10} {'|d eps|':>8} {'|d pa|':>8} {'model frac':>10}")
    for eps in (0.6, 0.7, 0.8, 0.9, 0.95):
        for with_variance in (False, True):
            sel = [r for r in rows if r["eps"] == eps and r["variance"] == with_variance]
            eps_err = [r["eps_error"] for r in sel if r["eps_error"] is not None]
            pa_err = [r["pa_error"] for r in sel if r["pa_error"] is not None]
            print(
                f"{eps:5.2f} {str(with_variance):>5} {sum(r['first_isophote_failure'] for r in sel):>3}/{len(sel)}"
                f" {np.sum([r['n_good'] for r in sel]):>10d} {np.median(eps_err) if eps_err else np.nan:8.4f}"
                f" {np.median(pa_err) if pa_err else np.nan:8.4f} {np.median([r['model_frac'] for r in sel]):10.4f}"
            )


if __name__ == "__main__":
    main(sys.argv[1])
