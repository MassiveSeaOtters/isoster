"""U3 (e): how good are the rings reported with stop code 3 (C18)?

Stop code 3 ("too few points") is set when an iteration has fewer than 6 usable samples
or a singular solve. If an earlier iteration had become the best one, the row reports
that iteration (a finite intensity, ndata >= 6). This measures those rows against the
truth on single-band Sersic mocks where rings run into masks or the image edge, next to
the rows of the other stop codes in the same fits.

Cases: galaxy near a corner and near an edge, three quadrants masked, a half and a
wedge masked; n 1 and 2.5; eps 0.2 and 0.5; 4 noise draws; truth: the Sersic intensity
of the true isophote at that sma (I_e exp(-b_n((sma/r_e)^(1/n) - 1))), the true
ellipticity and centre. Prints per stop code the rows, median |intens - truth| / truth,
median |eps - eps_true|, median centre offset (px), median ndata. Writes the rows to
e_stop3_quality.csv.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaincinv

from isoster import IsosterConfig, fit_image

warnings.simplefilter("ignore")
SIZE, R_E, I_E, PA, SIGMA = 201, 20.0, 50.0, 0.6, 0.5
yy, xx = np.mgrid[:SIZE, :SIZE].astype(float)


def sersic(n, eps, x0, y0):
    dx, dy = xx - x0, yy - y0
    x_rot = dx * np.cos(PA) + dy * np.sin(PA)
    y_rot = -dx * np.sin(PA) + dy * np.cos(PA)
    b_n = gammaincinv(2 * n, 0.5)
    return I_E * np.exp(-b_n * ((np.hypot(x_rot, y_rot / (1 - eps)) / R_E) ** (1 / n) - 1)), b_n


def case(kind):
    centre = {"corner": (12.0, 12.0), "edge": (14.0, 100.0)}.get(kind, (100.0, 100.0))
    mask = None
    if kind == "three_quadrants":
        mask = ~((xx > 100) & (yy > 100))
    elif kind == "half":
        mask = xx > 100
    elif kind == "wedge":
        angle = np.arctan2(yy - 100, xx - 100)
        mask = (angle > -0.3) & (angle < 2.2)
    return centre, mask


rows = []
for kind in ("corner", "edge", "three_quadrants", "half", "wedge"):
    centre, mask = case(kind)
    for n in (1.0, 2.5):
        for eps in (0.2, 0.5):
            truth, b_n = sersic(n, eps, *centre)
            for seed in range(4):
                image = truth + np.random.default_rng(seed).normal(0.0, SIGMA, truth.shape)
                config = IsosterConfig(x0=centre[0], y0=centre[1], eps=0.2, pa=0.0, sma0=10.0, maxsma=90.0, debug=True)
                for iso in fit_image(image, mask, config)["isophotes"]:
                    if iso["sma"] <= 0 or not np.isfinite(iso["intens"]):
                        continue
                    true_intens = I_E * np.exp(-b_n * ((iso["sma"] / R_E) ** (1 / n) - 1))
                    rows.append(
                        dict(
                            kind=kind,
                            n=n,
                            eps_true=eps,
                            seed=seed,
                            sma=iso["sma"],
                            stop_code=iso["stop_code"],
                            ndata=iso["ndata"],
                            usable_fraction=iso["usable_fraction"],
                            intens_dev=abs(iso["intens"] - true_intens) / true_intens,
                            intens_sigma=abs(iso["intens"] - true_intens) / iso["intens_err"]
                            if iso["intens_err"] > 0
                            else np.nan,
                            eps_dev=abs(iso["eps"] - eps),
                            centre_dev=float(np.hypot(iso["x0"] - centre[0], iso["y0"] - centre[1])),
                            snr=true_intens / SIGMA,
                        )
                    )
table = pd.DataFrame(rows)
OUT = Path(__file__).resolve().parents[4] / "outputs/benchmark_prepaper_fixes/rerun/u3"
OUT.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT / "e_stop3_quality.csv", index=False)


def summary(selection, label):
    print(
        f"{label:28s} {len(selection):5d} {selection.intens_dev.median():10.4f} {selection.intens_sigma.median():9.2f}"
        f" {selection.eps_dev.median():9.4f} {selection.centre_dev.median():9.3f} {selection.ndata.median():7.0f}"
        f" {selection.usable_fraction.median():7.3f}"
    )


print(f"{'rows':28s} {'n':>5} {'|dI|/I':>10} {'|dI|/err':>9} {'|d eps|':>9} {'|d ctr|':>9} {'ndata':>7} {'usable':>7}")
for code in (0, 1, 2, 3, -1):
    summary(table[table.stop_code == code], f"stop {code}")
stop3 = table[table.stop_code == 3]
if len(stop3):
    # The same kind of rings with other codes: same case, sma within 20 % of a stop-3 ring.
    neighbours = []
    for _, ring in stop3.iterrows():
        same = table[
            (table.kind == ring.kind)
            & (table.n == ring.n)
            & (table.eps_true == ring.eps_true)
            & (table.stop_code != 3)
            & (abs(table.sma / ring.sma - 1) < 0.2)
        ]
        neighbours.append(same)
    near = pd.concat(neighbours).drop_duplicates()
    for code in (0, 1, 2, -1):
        summary(near[near.stop_code == code], f"near stop-3 rings: stop {code}")
    print("stop-3 rows by case:", stop3.groupby("kind").size().to_dict())
