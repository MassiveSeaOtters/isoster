"""Compare two runs of ``run_fit_sets.py`` (OLD = reference, NEW = candidate) and write a markdown report.

    uv run --extra dev python benchmarks/prepaper_fixes/compare.py OLD_DIR NEW_DIR [--report PATH]

For every fit set present in both runs:

- **inputs**: the checksums of every input image, mask, variance map and truth must agree;
  if they do not, the two runs did not fit the same data and nothing below means anything.
- **1-D profiles**: rings are matched by sma within each galaxy or mock (exact match first,
  otherwise the mutually nearest ring within 1 % of sma). Every common column is compared
  exactly (NaN equals NaN). A changed value is also given in units of the OLD ring's own
  1-sigma error where the table has one (``x`` -> ``x_err`` / ``x_error``; ``x_<band>`` ->
  ``x_err_<band>`` / ``x_error_<band>``); PA differences are folded into (-pi/2, pi/2].
  Also listed: rings present in only one run, stop-code changes, the largest changes with
  their galaxy and sma, and columns added or removed. "identical" is printed when nothing differs.
- **2-D models**: per region (zone or pixel subset) and band, the median over galaxies of each
  residual statistic, old and new, and how many galaxies got better or worse by more than
  ``--threshold`` (relative change of the statistic; default 1 %).

The report is printed and written to ``NEW_DIR/compare_with_<OLD_DIR name>.md`` unless
``--report`` names another file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IDENTITY_COLUMNS = ("set", "case", "ring_index", "isoster_version", "isoster_file", "numba")
SMA_MATCH_TOLERANCE = 0.01  # relative
RATIO_STATISTICS = ("med_abs_frac", "med_abs_sig")  # smaller is better
REGION_ORDER = ("inner", "mid", "outer", "all", "near_mask", "near_edge", "centre", "under_mask")


def equal_values(a, b):
    """Element-wise equality that treats two missing values as equal."""
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    missing_a, missing_b = a.isna().to_numpy(), b.isna().to_numpy()
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        same = a.to_numpy(float) == b.to_numpy(float)
    else:
        same = np.array([x == y for x, y in zip(a.astype(str), b.astype(str))], dtype=bool)
    return (same & ~missing_a & ~missing_b) | (missing_a & missing_b)


def error_column(column, columns):
    """Name of the column holding the 1-sigma error of ``column``, or None."""
    candidates = [f"{column}_err", f"{column}_error"]
    band_match = re.fullmatch(r"(.+)_([a-z])", column)
    if band_match:
        base, band = band_match.groups()
        candidates += [f"{base}_err_{band}", f"{base}_error_{band}"]
    for candidate in candidates:
        if candidate in columns and candidate != column:
            return candidate
    return None


def match_rings(old, new):
    """Pairs of row positions (old, new) of the same ring, matched by sma within each case."""
    pairs_old, pairs_new = [], []
    new_groups = {case: group for case, group in new.groupby("case", sort=False)}
    for case, old_group in old.groupby("case", sort=False):
        if case not in new_groups:
            continue
        new_group = new_groups[case]
        sma_old, sma_new = old_group["sma"].to_numpy(float), new_group["sma"].to_numpy(float)
        if len(sma_new) == 0:
            continue
        order = np.argsort(sma_new)
        sorted_new = sma_new[order]

        def nearest(values, sorted_values):
            index = np.clip(np.searchsorted(sorted_values, values), 1, max(1, len(sorted_values) - 1))
            left = sorted_values[np.maximum(index - 1, 0)]
            right = sorted_values[np.minimum(index, len(sorted_values) - 1)]
            return np.where(np.abs(values - left) <= np.abs(values - right), index - 1, index).clip(
                0, len(sorted_values) - 1
            )

        candidate = order[nearest(sma_old, sorted_new)]
        order_old = np.argsort(sma_old)
        back = order_old[nearest(sma_new[candidate], sma_old[order_old])]
        mutual = back == np.arange(len(sma_old))
        close = np.abs(sma_new[candidate] - sma_old) <= SMA_MATCH_TOLERANCE * np.maximum(sma_old, 1e-3)
        keep = mutual & close
        pairs_old += list(old_group.index[keep])
        pairs_new += list(new_group.index[candidate[keep]])
    return np.array(pairs_old, dtype=int), np.array(pairs_new, dtype=int)


def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}g}"
    return str(value)


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(fmt(cell) for cell in row) + " |" for row in rows]
    return lines + [""]


class Report:
    def __init__(self):
        self.lines = []

    def add(self, *lines):
        self.lines.extend(lines)

    def text(self):
        return "\n".join(self.lines) + "\n"


def compare_inputs(report, old_cases, new_cases):
    input_columns = sorted(c for c in old_cases.columns if c.startswith("input_") and c in new_cases.columns)
    merged = old_cases.merge(new_cases, on="case", how="outer", suffixes=("_old", "_new"), indicator=True)
    only_old = merged.loc[merged["_merge"] == "left_only", "case"].tolist()
    only_new = merged.loc[merged["_merge"] == "right_only", "case"].tolist()
    both = merged[merged["_merge"] == "both"]
    differing = sorted(
        {
            case
            for column in input_columns
            for case in both.loc[~equal_values(both[f"{column}_old"], both[f"{column}_new"]), "case"]
        }
    )
    if only_old or only_new:
        report.add(f"- cases only in OLD: {only_old or 'none'}; only in NEW: {only_new or 'none'}")
    if differing:
        report.add(
            f"- **INPUTS DIFFER** for {len(differing)} cases (not the same data; harness or generator changed): {differing[:10]}"
        )
    else:
        report.add(
            f"- inputs: identical checksums for all {len(both)} cases ({len(input_columns)} input arrays per case)"
        )
    for label, cases in (("OLD", old_cases), ("NEW", new_cases)):
        failed = cases[cases.get("error", pd.Series("", index=cases.index)).fillna("").astype(str) != ""]
        for _, row in failed.iterrows():
            report.add(f"- fit **raised** in {label}: {row['case']}: `{str(row['error']).strip().splitlines()[-1]}`")
    return not differing and not only_old and not only_new


def compare_rings(report, old, new, top):
    """1-D comparison; returns True when the ring tables are identical."""
    old = old.reset_index(drop=True)
    new = new.reset_index(drop=True)
    columns_old, columns_new = set(old.columns) - set(IDENTITY_COLUMNS), set(new.columns) - set(IDENTITY_COLUMNS)
    added, removed = sorted(columns_new - columns_old), sorted(columns_old - columns_new)
    columns = [c for c in old.columns if c in columns_new]
    index_old, index_new = match_rings(old, new)
    a, b = old.loc[index_old].reset_index(drop=True), new.loc[index_new].reset_index(drop=True)
    unmatched_old = old.drop(index=index_old)
    unmatched_new = new.drop(index=index_new)
    exact_sma = int((a["sma"].to_numpy() == b["sma"].to_numpy()).sum())

    count_old, count_new = old.groupby("case").size(), new.groupby("case").size()
    counts = pd.concat([count_old.rename("old"), count_new.rename("new")], axis=1).fillna(0).astype(int)
    count_changed = counts[counts["old"] != counts["new"]]

    differences = []  # per column summary
    largest = []  # per ring, columns with an error
    for column in columns:
        same = equal_values(a[column], b[column])
        n_differ = int((~same).sum())
        if n_differ == 0:
            continue
        values_old = pd.to_numeric(a[column], errors="coerce").to_numpy(float)
        values_new = pd.to_numeric(b[column], errors="coerce").to_numpy(float)
        nan_flip = int((np.isfinite(values_old) != np.isfinite(values_new)).sum())
        delta = values_new - values_old
        if column == "pa" or column.startswith("pa_") and not column.startswith("pa_err"):
            delta = (delta + np.pi / 2) % np.pi - np.pi / 2
        both_finite = np.isfinite(delta) & ~same
        error_name = error_column(column, columns)
        summary = dict(column=column, n_differ=n_differ, nan_flip=nan_flip, error=error_name or "")
        if both_finite.any():
            where = np.nanargmax(np.where(both_finite, np.abs(delta), -np.inf))
            summary.update(max_abs=abs(delta[where]), max_abs_at=f"{a['case'][where]} @ {a['sma'][where]:.4g}")
            summary["median_abs"] = float(np.median(np.abs(delta[both_finite])))
        if error_name:
            sigma = pd.to_numeric(a[error_name], errors="coerce").to_numpy(float)
            usable = both_finite & np.isfinite(sigma) & (sigma > 0)
            if usable.any():
                in_sigma = np.abs(delta[usable]) / sigma[usable]
                summary["median_sigma"] = float(np.median(in_sigma))
                summary["max_sigma"] = float(in_sigma.max())
                where = np.flatnonzero(usable)[np.argmax(in_sigma)]
                summary["max_sigma_at"] = f"{a['case'][where]} @ {a['sma'][where]:.4g}"
                # Keep only this column's `top` largest; the overall list is cut to `top` at the end.
                for position_in_usable in np.argsort(-in_sigma)[:top]:
                    position = np.flatnonzero(usable)[position_in_usable]
                    largest.append(
                        (
                            in_sigma[position_in_usable],
                            column,
                            a["case"][position],
                            a["sma"][position],
                            values_old[position],
                            values_new[position],
                        )
                    )
        differences.append(summary)

    stop_changes = pd.DataFrame()
    if "stop_code" in columns:
        changed = ~equal_values(a["stop_code"], b["stop_code"])
        if changed.any():
            stop_changes = pd.crosstab(a.loc[changed, "stop_code"], b.loc[changed, "stop_code"])

    identical = not differences and not added and not removed and unmatched_old.empty and unmatched_new.empty
    n_cases = old["case"].nunique()
    if identical:
        report.add(
            f"- **1-D: identical** — all {len(a)} rings of {n_cases} cases matched at the same sma; {len(columns)} columns compared exactly (NaN = NaN)"
        )
        return True

    report.add(
        f"- 1-D: {len(a)} rings matched ({exact_sma} at exactly the same sma), {len(unmatched_old)} only in OLD, "
        f"{len(unmatched_new)} only in NEW; {len(differences)} of {len(columns)} common columns differ"
    )
    if added or removed:
        report.add(f"- columns added in NEW: {added or 'none'}; removed: {removed or 'none'}")
    if len(count_changed):
        listed = ", ".join(f"{case} {row.old}->{row.new}" for case, row in count_changed.head(top).iterrows())
        report.add(
            f"- ring count changed in {len(count_changed)} of {len(counts)} cases: {listed}"
            + (" ..." if len(count_changed) > top else "")
        )
    for label, rows in (("only in OLD", unmatched_old), ("only in NEW", unmatched_new)):
        if len(rows) and "stop_code" in rows:
            codes = rows["stop_code"].value_counts().sort_index()
            report.add(f"- rings {label}, by stop code: " + ", ".join(f"{fmt(code)}: {n}" for code, n in codes.items()))
    if len(stop_changes):
        pairs = [
            f"{fmt(o)} -> {fmt(n)}: {int(stop_changes.loc[o, n])}"
            for o in stop_changes.index
            for n in stop_changes.columns
            if stop_changes.loc[o, n]
        ]
        report.add(
            f"- stop code changed on {int(stop_changes.values.sum())} matched rings (old -> new: rings): "
            + "; ".join(pairs)
        )
    if differences:
        report.add("", "Columns that differ (matched rings; sigma = the OLD ring's error):", "")
        frame = pd.DataFrame(differences).sort_values(["n_differ", "column"], ascending=[False, True])
        rows = [
            [r["column"], r["n_differ"], r["nan_flip"], r.get("median_abs"), r.get("max_abs"), r.get("max_abs_at", ""),
             r["error"] or "-", r.get("median_sigma"), r.get("max_sigma"), r.get("max_sigma_at", "")]
            for r in frame.to_dict("records")
        ]  # fmt: skip
        report.add(*markdown_table(
            ["column", "rings differing", "finite<->NaN", "median abs diff", "max abs diff", "at (case @ sma)",
             "error column", "median diff/sigma", "max diff/sigma", "at (case @ sma)"], rows))  # fmt: skip
    if largest:
        largest.sort(key=lambda item: -item[0])
        report.add("", f"Largest changes in units of the ring's error (top {top}):", "")
        report.add(*markdown_table(
            ["diff/sigma", "column", "case", "sma", "old", "new"],
            [[f"{v:.3g}", c, case, f"{s:.4g}", o, n] for v, c, case, s, o, n in largest[:top]]))  # fmt: skip
    return False


def compare_scores(report, old, new, threshold, top):
    """2-D comparison; returns True when every score is identical."""
    keys = ["case", "band", "region"]
    statistics = [c for c in ("n", "n_frac", "med_abs_frac", "med_abs_sig", "med_sig") if c in old and c in new]
    merged = old[keys + statistics].merge(
        new[keys + statistics], on=keys, how="outer", suffixes=("_old", "_new"), indicator=True
    )
    both = merged[merged["_merge"] == "both"].copy()
    unmatched = int((merged["_merge"] != "both").sum())
    all_same = unmatched == 0 and all(equal_values(both[f"{s}_old"], both[f"{s}_new"]).all() for s in statistics)
    if all_same:
        report.add(f"- **2-D: identical** — all {len(both)} (case, band, region) score rows, every statistic equal")
        return True
    pixel_change = int((~equal_values(both["n_old"], both["n_new"])).sum())
    report.add(
        f"- 2-D: {len(both)} score rows matched, {unmatched} unmatched; pixel counts differ in {pixel_change} rows"
        + (" (**harness check failed**: the regions do not depend on the fit)" if pixel_change else "")
    )
    rows = []
    for (region, band), group in both.groupby(["region", "band"], sort=False):
        row = [region, band, len(group)]
        for statistic in RATIO_STATISTICS:
            before, after = group[f"{statistic}_old"].astype(float), group[f"{statistic}_new"].astype(float)
            usable = before.notna() & after.notna() & (before > 0)
            change = (after[usable] - before[usable]) / before[usable]
            row += [
                before[usable].median(),
                after[usable].median(),
                int((change < -threshold).sum()),
                int((change > threshold).sum()),
            ]
        same_rows = np.all([equal_values(group[f"{s}_old"], group[f"{s}_new"]) for s in statistics], axis=0)
        row += [group["med_sig_old"].median(), group["med_sig_new"].median(), int(same_rows.sum())]
        rows.append(row)
    rows.sort(key=lambda r: (REGION_ORDER.index(r[0]) if r[0] in REGION_ORDER else 99, str(r[1])))
    report.add(
        "",
        f"Residual statistics, median over cases (better / worse: cases whose statistic fell / rose by more than {100 * threshold:g} %):",
        "",
    )
    report.add(*markdown_table(
        ["region", "band", "cases", "frac old", "frac new", "better", "worse", "|res|/sig old", "|res|/sig new", "better", "worse",
         "res/sig old", "res/sig new", "identical"], rows))  # fmt: skip
    zone_rows = both[both["region"].isin(["inner", "mid", "outer"])].copy()
    zone_rows["change"] = (zone_rows["med_abs_sig_new"] - zone_rows["med_abs_sig_old"]) / zone_rows["med_abs_sig_old"]
    zone_rows = zone_rows[np.isfinite(zone_rows["change"])]
    for label, ascending in (("worse", False), ("better", True)):
        picked = zone_rows.sort_values("change", ascending=ascending).head(top)
        picked = picked[(picked["change"] > threshold) if label == "worse" else (picked["change"] < -threshold)]
        if len(picked):
            report.add("", f"Most {label} zones by |res|/sigma:", "")
            report.add(*markdown_table(
                ["case", "band", "zone", "|res|/sig old", "|res|/sig new", "change", "frac old", "frac new"],
                [[r.case, r.band, r.region, r.med_abs_sig_old, r.med_abs_sig_new, f"{100 * r.change:+.1f} %",
                  r.med_abs_frac_old, r.med_abs_frac_new] for r in picked.itertuples()]))  # fmt: skip
    return False


def read_table(path: Path) -> pd.DataFrame:
    """A table of run_fit_sets.py, every float parsed back to the exact value written."""
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def load_meta(folder: Path):
    path = folder / "meta.json"
    if not path.exists():
        raise SystemExit(f"{folder} is not a run of run_fit_sets.py (no meta.json)")
    return json.loads(path.read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("old_dir", type=Path)
    parser.add_argument("new_dir", type=Path)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.01, help="relative change counted as better / worse")
    parser.add_argument("--top", type=int, default=10, help="rows in the 'largest changes' lists")
    parser.add_argument("--sets", nargs="+", default=None)
    args = parser.parse_args(argv)

    meta_old, meta_new = load_meta(args.old_dir), load_meta(args.new_dir)
    report = Report()
    report.add(
        f"# isoster comparison: {meta_new['isoster_version']} against {meta_old['isoster_version']}",
        "",
        f"- OLD: `{args.old_dir}` — isoster {meta_old['isoster_version']} at `{meta_old['isoster_file']}`",
        f"- NEW: `{args.new_dir}` — isoster {meta_new['isoster_version']} at `{meta_new['isoster_file']}`",
        f"- better / worse threshold: {100 * args.threshold:g} % relative change",
    )
    sets = args.sets or [s for s in meta_old.get("sets", {}) if s in meta_new.get("sets", {})]
    missing = sorted(set(meta_old.get("sets", {})) ^ set(meta_new.get("sets", {})))
    if missing:
        report.add(f"- sets in only one run (not compared): {missing}")
    verdicts = []
    for set_name in sets:
        folder_old, folder_new = args.old_dir / set_name, args.new_dir / set_name
        report.add("", f"## {set_name}", "")
        wall_old = meta_old["sets"].get(set_name, {}).get("wall_seconds")
        wall_new = meta_new["sets"].get(set_name, {}).get("wall_seconds")
        limits = {meta_old["sets"].get(set_name, {}).get("limit"), meta_new["sets"].get(set_name, {}).get("limit")}
        report.add(
            f"- wall time: OLD {fmt(wall_old)} s, NEW {fmt(wall_new)} s (not compared)"
            + (f"; case limit {limits}" if limits != {None} else "")
        )
        inputs_same = compare_inputs(report, read_table(folder_old / "cases.csv"), read_table(folder_new / "cases.csv"))
        rings_same = compare_rings(
            report, read_table(folder_old / "rings.csv"), read_table(folder_new / "rings.csv"), args.top
        )
        scores_same = compare_scores(
            report,
            read_table(folder_old / "scores.csv"),
            read_table(folder_new / "scores.csv"),
            args.threshold,
            args.top,
        )
        verdicts.append((set_name, inputs_same, rings_same, scores_same))

    summary = ["", "## Summary", ""]
    summary += markdown_table(
        ["set", "inputs", "1-D profiles", "2-D models"],
        [
            [s, "same" if i else "DIFFER", "identical" if r else "changed", "identical" if m else "changed"]
            for s, i, r, m in verdicts
        ],
    )
    everything = all(i and r and m for _, i, r, m in verdicts)
    summary += [
        "",
        "**Everything identical.**" if everything else "Not identical: see the sets marked 'changed' above.",
    ]
    report.lines[5:5] = summary  # summary right after the header
    text = report.text()
    print(text)
    path = args.report or args.new_dir / f"compare_with_{args.old_dir.resolve().name}.md"
    path.write_text(text)
    print(f"report -> {path}")
    return 0 if everything else 1


if __name__ == "__main__":
    sys.exit(main())
