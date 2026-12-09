"""Outer regularization on nine HSC edge cases: centre drift and ring-to-ring steps in the outskirts.

Port of the 2026-12-01 design-study harness (``hsc9.py``, experiment commit ``31f5f82``) to the
1.3.0 rule. The galaxies, their loaders, the fit settings and the metric come unchanged from
``examples/run_cross_galaxy_outer_reg_sweep.py``: six mock edge cases
(``examples/example_hsc_edgecases``) and three real HSC cluster centrals
(``examples/example_hsc_edge_real``), each fitted with its variance map and mask.

Metrics, on the rings with ``sma >= 10`` px (the first ring at ``sma0``):

- drift: ``hypot(max |x0 - x0_first|, max |y0 - y0_first|)``, the largest x and y offsets
  from the first such ring (they may come from different rings);
- largest ring-to-ring change of the position angle (deg, wrapped to 90) and of the
  ellipticity;
- capped steps: ring-to-ring changes of at least 90 % of the per-iteration step cap
  (``clip_max_pa``, ``clip_max_eps``).

The summary gives the median over the nine galaxies of the first three and the total of the
capped steps.

Arms (only the settings of the 1.3.0 rule; the legacy 1.2.4 rule and the centre-anchor variant
of the old harness exist only at ``31f5f82``):

- ``free``: no regularization;
- ``noise_s3``: ``use_outer_center_regularization=True`` (strength 3, the default);
- ``noise_s10``: the same at strength 10;
- ``lsb_autolock``: ``lsb_auto_lock=True``.

Usage:
    uv run python benchmarks/outer_regularization/hsc_edge_cases.py [--output OUT.csv]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))

import run_cross_galaxy_outer_reg_sweep as sweep  # noqa: E402

import isoster  # noqa: E402
from isoster import fit_image  # noqa: E402
from isoster.config import IsosterConfig  # noqa: E402

ARMS = {
    "free": {},
    "noise_s3": {"use_outer_center_regularization": True, "outer_reg_strength": 3.0},
    "noise_s10": {"use_outer_center_regularization": True, "outer_reg_strength": 10.0},
    "lsb_autolock": {"lsb_auto_lock": True},
}
OUTER_SMA_THRESHOLD = 10.0
METRIC_KEYS = ("pl_comb", "max_dpa_deg", "max_deps", "n_sat_pa", "n_sat_eps")


def fit_one(galaxy: dict, overrides: dict) -> dict:
    """Fit one galaxy with one arm and return the outer metrics and the ring counts."""
    image, variance, mask, x0, y0 = sweep.load_galaxy_data(galaxy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = IsosterConfig(x0=x0, y0=y0, maxsma=min(image.shape) / 2.0 - 10, **{**sweep.BASE_CONFIG, **overrides})
        isophotes = fit_image(image, mask=mask, config=cfg, variance_map=variance)["isophotes"]
    if cfg.clip_max_eps is None or cfg.clip_max_pa is None:
        raise ValueError("the capped-step count needs clip_max_eps and clip_max_pa")
    metrics = sweep.outer_metrics(isophotes, OUTER_SMA_THRESHOLD, cfg.clip_max_eps, cfg.clip_max_pa)
    metrics["n_rings"] = len(isophotes)
    metrics["n_converged"] = sum(1 for i in isophotes if i["stop_code"] == 0)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=None, help="optional CSV of the per-galaxy rows")
    args = parser.parse_args()

    print(f"isoster {isoster.__version__} from {isoster.__file__}")
    rows = []
    print(f"{'galaxy':20s} {'arm':14s} drift_px max_dpa max_deps sat_pa sat_eps  eps range    converged/rings")
    for galaxy in sweep.GALAXIES:
        for arm, overrides in ARMS.items():
            m = fit_one(galaxy, overrides)
            rows.append({"galaxy": galaxy["obj_id"], "kind": galaxy["kind"], "arm": arm, **m})
            print(
                f"{galaxy['obj_id']:20s} {arm:14s} {m['pl_comb']:8.2f} {m['max_dpa_deg']:7.2f} {m['max_deps']:8.3f} "
                f"{m['n_sat_pa']:6d} {m['n_sat_eps']:7d}  [{m['eps_min']:.2f},{m['eps_max']:.2f}]  "
                f"{m['n_converged']}/{m['n_rings']}",
                flush=True,
            )

    print(f"\nmedian over the {len(sweep.GALAXIES)} galaxies: drift (px), largest PA step (deg), largest eps step;")
    print("total over the galaxies of capped PA and eps steps")
    print(f"{'arm':14s} {'drift':>7s} {'PA step':>8s} {'eps step':>9s} {'capped PA':>10s} {'capped eps':>11s}")
    for arm in ARMS:
        values = np.array([[r[k] for k in METRIC_KEYS] for r in rows if r["arm"] == arm], float)
        print(
            f"{arm:14s} {np.median(values[:, 0]):7.2f} {np.median(values[:, 1]):8.2f} {np.median(values[:, 2]):9.3f} "
            f"{int(values[:, 3].sum()):10d} {int(values[:, 4].sum()):11d}"
        )

    if args.output is not None:
        from astropy.table import Table

        args.output.parent.mkdir(parents=True, exist_ok=True)
        Table(rows=rows).write(args.output, format="csv", overwrite=True)
        print(f"\nper-galaxy rows: {args.output}")


if __name__ == "__main__":
    main()
