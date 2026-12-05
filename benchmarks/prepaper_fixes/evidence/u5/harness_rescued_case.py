"""U5: the one harness case whose rings changed between after_u4 and after_u5.

sb_mock n4_eps0.5__mask_half (Sersic n 4, true eps 0.5, PA 1.2 rad, right half of the image
masked, start eps 0.2 PA 0 at the true centre). Prints ring counts and the median eps, PA of
the usable rings (stop code 0, 1, 2; sma > 0) in each harness run.

usage: harness_rescued_case.py
"""

import csv
import statistics

CASE = "n4_eps0.5__mask_half"
for run in ("baseline_1_5_3", "after_u4", "after_u5"):
    with open(f"outputs/benchmark_prepaper_fixes/{run}/sb_mock/rings.csv") as handle:
        rows = [row for row in csv.DictReader(handle) if row["case"] == CASE]
    good = [row for row in rows if row["stop_code"] in ("0", "1", "2") and float(row["sma"]) > 0]
    if good:
        eps = statistics.median(float(row["eps"]) for row in good)
        pa = statistics.median(float(row["pa"]) for row in good)
        print(f"{run:15s} {CASE}: {len(rows)} rows, {len(good)} usable rings, median eps {eps:.3f}, median PA {pa:.3f}")
    else:
        print(f"{run:15s} {CASE}: {len(rows)} rows, no usable ring (first-isophote failure)")
