"""U3 (c): is the average of the clipped samples closer to the truth than the harmonic intercept?

For every single-band mock ring of the harness (after_u3b: intercept, after_u3c: average;
the geometry is the same in both), the truth is the mean of the noiseless image along the
full ring at the fitted geometry. Prints, by usable fraction, the median |intens - truth|
in units of intens_err and as a fraction of the truth, old against new.
"""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from isoster.sampling import extract_isophote_data

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("harness", ROOT / "benchmarks/prepaper_fixes/run_fit_sets.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
warnings.simplefilter("ignore")

runs = {label: pd.read_csv(ROOT / f"outputs/benchmark_prepaper_fixes/{label}/sb_mock/rings.csv") for label in ("after_u3b", "after_u3c")}
old, new = runs["after_u3b"], runs["after_u3c"]
rows = []
for case in sorted(set(new.case)):
    galaxy, kind = case.split("__")
    truth = harness.make_sb_mock(galaxy, kind)[1]
    o = old[(old.case == case) & (old.sma > 0)].set_index("sma")
    n = new[(new.case == case) & (new.sma > 0)].set_index("sma")
    for sma, ring in n.iterrows():
        if ring.stop_code not in (0, 1, 2) or sma not in o.index:
            continue
        data = extract_isophote_data(truth, None, ring.x0, ring.y0, sma, ring.eps, ring.pa, interpolation_order=1)
        if data.intens.size == 0:
            continue
        true_value = float(np.mean(data.intens))
        rows.append(
            dict(
                case=case,
                sma=sma,
                fraction=ring.usable_fraction,
                truth=true_value,
                old_dev=abs(o.loc[sma, "intens"] - true_value) / o.loc[sma, "intens_err"],
                new_dev=abs(ring.intens - true_value) / ring.intens_err,
                old_frac=abs(o.loc[sma, "intens"] - true_value) / abs(true_value),
                new_frac=abs(ring.intens - true_value) / abs(true_value),
            )
        )
table = pd.DataFrame(rows)
(ROOT / "outputs/benchmark_prepaper_fixes/rerun/u3").mkdir(parents=True, exist_ok=True)
table.to_csv(ROOT / "outputs/benchmark_prepaper_fixes/rerun/u3/c_partial_ring_truth.csv", index=False)
print(f"{'usable fraction':>18} {'rings':>6} {'|d|/err old':>12} {'|d|/err new':>12} {'|d|/I old':>10} {'|d|/I new':>10} {'new closer':>11}")
for label, low, high in (("< 0.6", 0.0, 0.6), ("0.6 - 0.95", 0.6, 0.95), (">= 0.95", 0.95, 1.01), ("all", 0.0, 1.01)):
    s = table[(table.fraction >= low) & (table.fraction < high)]
    closer = int((s.new_dev < s.old_dev).sum())
    print(
        f"{label:>18} {len(s):6d} {s.old_dev.median():12.3f} {s.new_dev.median():12.3f} "
        f"{s.old_frac.median():10.5f} {s.new_frac.median():10.5f} {closer:5d}/{len(s)}"
    )
