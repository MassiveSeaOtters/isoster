"""Compare two ring tables written by ``benchmarks/multiband_harmonics/sga_check_mb.py fit``.

Every column is compared exactly first. When something differs, the size of the
difference is printed in units of the column's own error, together with the rings whose
stop code, iteration count or sample count changed. Give a third table, the control
(unchanged code on images perturbed by 1e-13), to see the same numbers for it side by
side: a change of arithmetic is acceptable when it moves no more than the control does.

    uv run --with pandas python compare_rings.py REFERENCE_PREFIX NEW_PREFIX [CONTROL_PREFIX]
"""

import sys

import numpy as np
import pandas as pd

INTEGER_COLUMNS = ("stop_code", "niter", "ndata", "nflag")
SHIFT_LIMITS = (1e-6, 1e-3, 0.1, 1.0)


def load(prefix):
    table = pd.read_csv(f"{prefix}_rings.csv")
    return table.drop(columns=[c for c in table.columns if c == "fit_seconds"])


def error_column(column, columns):
    """Name of the column holding the 1-sigma error of ``column``, or None."""
    for candidate in (f"{column}_err", column.replace("intens_", "intens_err_")):
        if candidate != column and candidate in columns:
            return candidate
    parts = column.rsplit("_", 1)  # a3_g -> a3_err_g
    if len(parts) == 2 and f"{parts[0]}_err_{parts[1]}" in columns:
        return f"{parts[0]}_err_{parts[1]}"
    return None


def describe(reference, other, label):
    print(f"\n=== {label}: {len(reference)} rings against {len(other)} ===")
    same_rings = len(reference) == len(other) and (reference.galaxy.values == other.galaxy.values).all()
    if same_rings:
        same_rings = np.array_equal(reference.sma.values, other.sma.values)
    if not same_rings:
        keys = ["galaxy", "ring_index"]
        for table in (reference, other):
            table["ring_index"] = table.groupby("galaxy").cumcount()
        counts = reference.groupby("galaxy").size().to_frame("a").join(other.groupby("galaxy").size().to_frame("b"))
        print(f"ring lists differ in {int((counts.a != counts.b).sum())} galaxies; rings are matched by position")
        merged = reference.merge(other, on=keys, suffixes=("", "__other"))
        reference = merged[[c for c in reference.columns if c in merged]]
        other = merged[[f"{c}__other" if f"{c}__other" in merged else c for c in reference.columns]]
        other.columns = reference.columns
    columns = [c for c in reference.columns if c in other.columns and c not in ("galaxy", "ring_index")]
    differing = {}
    for column in columns:
        a, b = reference[column].values, other[column].values
        equal = (a == b) | (pd.isna(a) & pd.isna(b))
        if not equal.all():
            differing[column] = int((~equal).sum())
    print(f"columns compared exactly: {len(columns)}; columns with a differing ring: {len(differing)}")
    if not differing:
        print("every column of every ring is identical")
        return
    rings_touched = np.zeros(len(reference), dtype=bool)
    for column in differing:
        a, b = reference[column].values, other[column].values
        rings_touched |= ~((a == b) | (pd.isna(a) & pd.isna(b)))
    print(f"rings with any differing value: {int(rings_touched.sum())} of {len(reference)}")
    for column in INTEGER_COLUMNS:
        if column in columns:
            print(f"  rings whose {column} differs: {differing.get(column, 0)}")
    nan_flips = sum(int((pd.isna(reference[c].values) != pd.isna(other[c].values)).sum()) for c in differing)
    print(f"  values that are NaN in one table only: {nan_flips}")
    shifts = []
    for column in differing:
        error_name = error_column(column, columns)
        if error_name is None or column in INTEGER_COLUMNS:
            continue
        a, b, error = reference[column].values, other[column].values, reference[error_name].values
        usable = np.isfinite(a) & np.isfinite(b) & np.isfinite(error) & (error > 0)
        shifts.append(np.abs(a - b)[usable] / error[usable])
    shifts = np.concatenate(shifts) if shifts else np.array([])
    print(f"  values with an error column: {len(shifts)} compared; shift in units of the error:")
    if len(shifts):
        print(
            f"    median {np.median(shifts):.2e}, 99th percentile {np.percentile(shifts, 99):.2e}, largest {shifts.max():.2e}"
        )
        for limit in SHIFT_LIMITS:
            print(f"    shifts above {limit:g} errors: {int((shifts > limit).sum())}")
    relative = []
    for column in differing:
        if column in INTEGER_COLUMNS:
            continue
        a, b = reference[column].values.astype(float), other[column].values.astype(float)
        usable = np.isfinite(a) & np.isfinite(b) & (a != 0)
        relative.append(np.abs(a - b)[usable] / np.abs(a[usable]))
    relative = np.concatenate(relative)
    print(
        f"  all differing columns, relative change: median {np.median(relative):.2e}, "
        f"99th percentile {np.percentile(relative, 99):.2e}, largest {relative.max():.2e}"
    )
    for limit in (1e-9, 1e-6, 1e-3):
        print(f"    relative changes above {limit:g}: {int((relative > limit).sum())}")


if __name__ == "__main__":
    describe(load(sys.argv[1]), load(sys.argv[2]), f"{sys.argv[2]} against {sys.argv[1]}")
    if len(sys.argv) > 3:
        describe(load(sys.argv[1]), load(sys.argv[3]), f"control {sys.argv[3]} against {sys.argv[1]}")
