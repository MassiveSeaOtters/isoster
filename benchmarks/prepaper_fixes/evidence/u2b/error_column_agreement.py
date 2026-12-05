"""Harness runs OLD and NEW: every non-error column identical, and how far the error columns moved.

Rings are matched by (case, ring_index); the run labels (isoster_version, isoster_file)
are skipped. An error column is ``*_err`` or ``*_err_<band>`` (``grad_error`` is the
gradient's, not the error step's). For each set prints the rings, the non-error columns
that differ anywhere (must be none), and per error column: values compared (finite and
non-zero in OLD), how many are bit-identical, and the largest |NEW - OLD| / |OLD|.

Usage: python error_column_agreement.py OLD_DIR NEW_DIR
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

old_dir, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
skip = {"isoster_version", "isoster_file", "numba", "set"}
print(f"OLD {old_dir}\nNEW {new_dir}")
for old_file in sorted(old_dir.glob("*/rings.csv")):
    name = old_file.parent.name
    old = pd.read_csv(old_file).set_index(["case", "ring_index"]).sort_index()
    new = pd.read_csv(new_dir / name / "rings.csv").set_index(["case", "ring_index"]).sort_index()
    assert old.index.equals(new.index), name
    columns = [c for c in old.columns if c in new.columns and c not in skip]
    errors = [c for c in columns if c.endswith("_err") or "_err_" in c]
    differing = []
    for column in columns:
        if column in errors:
            continue
        a, b = old[column].to_numpy(), new[column].to_numpy()
        same = (a == b) | (pd.isna(a) & pd.isna(b))
        if not same.all():
            differing.append(f"{column} ({(~same).sum()} rings)")
    print(f"\n{name}: {len(old)} rings; non-error columns differing: {', '.join(differing) or 'none'}")
    worst_set = 0.0
    for column in errors:
        a, b = old[column].to_numpy(float), new[column].to_numpy(float)
        nan_same = np.isnan(a) == np.isnan(b)
        usable = np.isfinite(a) & (a != 0.0)
        relative = np.abs(b[usable] - a[usable]) / np.abs(a[usable])
        worst = float(relative.max()) if relative.size else 0.0
        worst_set = max(worst_set, worst)
        zero_same = np.array_equal(a[a == 0.0], b[a == 0.0])
        print(
            f"  {column:<14} compared {usable.sum():5d}  bit-identical {int((b[usable] == a[usable]).sum()):5d}  "
            f"largest relative change {worst:.2e}  NaN pattern same {bool(nan_same.all())}  zeros same {zero_same}"
        )
    print(f"  largest relative change of any error column: {worst_set:.2e}")
