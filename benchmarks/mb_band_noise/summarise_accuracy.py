"""Summary of ``accuracy_mocks.py``: geometry error against the truth, iterations and stop codes per variant.

Usage: uv run --extra dev python benchmarks/mb_band_noise/summarise_accuracy.py OUT.csv
"""

import sys

import numpy as np
import pandas as pd

ORDER = ["before_ols", "after_ols", "before_wls", "after_wls"]


def main(path):
    table = pd.read_csv(path)
    table["abs_eps"] = table.d_eps.abs()
    table["abs_pa_deg"] = np.degrees(table.d_pa.abs())
    table["zone"] = pd.cut(table.sma, [0, 30, 80, 1e9], labels=["inner<30", "mid30-80", "outer>80"])
    order = [variant for variant in ORDER if variant in set(table.variant)]
    pd.set_option("display.width", 200)

    # Per fit (scenario, seed): median over its rings; then the median over the seeds.
    per_fit = table.groupby(["scenario", "variant", "seed"]).agg(
        eps=("abs_eps", "median"), pa=("abs_pa_deg", "median"), ctr=("d_ctr", "median")
    )
    medians = per_fit.groupby(["scenario", "variant"]).median()
    print(
        f"== median over the {table.seed.nunique()} seeds of each fit's median |error| over its rings "
        "(eps; pa in degrees; centre in px)"
    )
    for metric in ("eps", "pa", "ctr"):
        print(f"-- {metric}")
        print(medians[metric].unstack("variant")[order].to_string(float_format=lambda v: f"{v:.2e}"))

    print("\n== by radial zone: median |eps error| over all rings of all seeds")
    zone = table.groupby(["scenario", "zone", "variant"], observed=True).abs_eps.median()
    print(zone.unstack("variant")[order].to_string(float_format=lambda v: f"{v:.2e}"))

    print("\n== mean iterations per ring")
    iterations = table.groupby(["scenario", "variant"]).niter.mean().unstack("variant")[order]
    print(iterations.to_string(float_format=lambda v: f"{v:.2f}"))
    codes = table.groupby(["variant", "stop_code"]).size().unstack("stop_code", fill_value=0)
    print("\n== stop-code mix, percent of rings")
    print((100 * codes.div(codes.sum(axis=1), axis=0)).loc[order].to_string(float_format=lambda v: f"{v:.1f}"))
    print("\n== rings per fit (median)")
    rings = table.groupby(["scenario", "variant", "seed"]).size().groupby(["scenario", "variant"]).median()
    print(rings.unstack("variant")[order].to_string())


if __name__ == "__main__":
    main(sys.argv[1])
