"""1-D geometry against the truth on the harness's multi-band mocks, for two harness runs.

``compare.py`` judges the 1-D profiles of two runs against each other; on the mocks of
``mb_mock`` and ``mb_mock_loose`` (``benchmarks/multiband_speed/mock_rings.py``) the truth is
known: centre (400.5, 400.5), the ellipticity in the case name, PA 0.5 at every radius. This
prints, per set and radial zone, the median over cases of each case's median |error|, and how
many cases got better or worse by more than 1 %.

Usage::

    uv run --extra dev python benchmarks/mb_band_noise/mock_truth_1d.py OLD_RUN NEW_RUN
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CENTRE = (400.5, 400.5)
POSITION_ANGLE = 0.5
ZONES = [(0.0, 10.0, "sma<10"), (10.0, 80.0, "10-80"), (80.0, 1e9, "sma>80"), (0.0, 1e9, "all")]


def errors(run, set_name):
    rings = pd.read_csv(Path(run) / set_name / "rings.csv")
    rings = rings[rings.sma > 0].copy()
    truth_eps = rings.case.str.extract(r"_eps([0-9.]+)_")[0].astype(float)
    rings["eps_error"] = (rings.eps - truth_eps).abs()
    rings["pa_error_deg"] = np.degrees(np.abs((rings.pa - POSITION_ANGLE + np.pi / 2) % np.pi - np.pi / 2))
    rings["centre_error"] = np.hypot(rings.x0 - CENTRE[0], rings.y0 - CENTRE[1])
    return rings


def main(old_run, new_run):
    for set_name in ("mb_mock", "mb_mock_loose"):
        if not (Path(old_run) / set_name).is_dir() or not (Path(new_run) / set_name).is_dir():
            continue
        old, new = errors(old_run, set_name), errors(new_run, set_name)
        print(f"== {set_name}: median over cases of each case's median |error| (old -> new; cases better / worse)")
        for low, high, label in ZONES:
            parts = []
            for column in ("eps_error", "pa_error_deg", "centre_error"):
                per_case = [
                    frame[(frame.sma >= low) & (frame.sma < high)].groupby("case")[column].median()
                    for frame in (old, new)
                ]
                joined = pd.concat(per_case, axis=1, keys=["old", "new"]).dropna()
                better = int((joined.new < 0.99 * joined.old).sum())
                worse = int((joined.new > 1.01 * joined.old).sum())
                parts.append(f"{column} {joined.old.median():.3g} -> {joined.new.median():.3g} ({better}/{worse})")
            print(f"  {label:<7} " + "; ".join(parts))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
