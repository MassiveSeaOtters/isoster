"""Tables of a round-2 rescore, next to the previous scoring of the same fits.

Usage: python -m benchmarks.exhausted.analysis.round2_rescore_tables <analysis_root> <old_suffix> <new_suffix>
for example ``.../analysis 2026_10_22 2026_11_29``; reads ``{huang2013,s4g}_full_<suffix>/fit_metrics.csv``.
Every number is the truth-relative RMS in per cent. Cross-tool wins use each tool's best
model: AutoProf's profile drawn ``log_off``, photutils' profile drawn ``log_on``.
"""

import sys
from pathlib import Path

import pandas as pd

ISOSTER_ARMS = ["ref_default", "samp_cubic", "samp_cubic_ea", "samp_cubic_snr200"]
AUTOPROF_BEST = ("autoprof", "baseline", "log_off")
PHOTUTILS_BEST = ("photutils", "baseline_median", "log_on")
MODELS = [("isoster", arm, r) for arm in ISOSTER_ARMS for r in ("log_off", "native", "log_on")] + [
    ("photutils", "baseline_median", "native"), PHOTUTILS_BEST, ("autoprof", "baseline", "native"), AUTOPROF_BEST]
COLUMNS = ["galaxy", "scenario", "redshift", "depth", "tool", "arm", "status", "renderer", "model_available",
           "zone", "truth_relative_rms"]


def load(path):
    frame = pd.read_csv(path, usecols=COLUMNS)
    frame = frame[frame.status.eq("ok") & frame.model_available].copy()
    frame["rms"] = 100 * frame.truth_relative_rms
    return frame


def wide(frame, zone):
    return frame[frame.zone.eq(zone)].pivot_table(
        index=["galaxy", "scenario", "depth", "redshift"], columns=["tool", "arm", "renderer"], values="rms")


def wins(table, model, other):
    both = table[[model, other]].dropna()
    return f"{100 * (both[model] < both[other]).mean():.0f}"


def markdown(rows, head):
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows]) + "\n"


def main(root, old_suffix, new_suffix):
    for sample in ("s4g", "huang2013"):
        old, new = (load(Path(root) / f"{sample}_full_{suffix}" / "fit_metrics.csv") for suffix in (old_suffix, new_suffix))
        old_all, new_all = wide(old, "all"), wide(new, "all")
        print(f"\n# {sample}: {len(new_all)} inputs\n\n## Full aperture\n")
        rows = []
        for model in MODELS:
            ratio = (new_all[model] / old_all[model]).dropna()
            rows.append([" ".join(f"`{part}`" for part in model), str(new_all[model].notna().sum()),
                         f"{old_all[model].median():.3f}", f"{new_all[model].median():.3f}", f"{new_all[model].quantile(0.9):.2f}",
                         f"{100 * (ratio < 0.98).mean():.0f}", f"{100 * (ratio > 1.02).mean():.0f}",
                         "-" if model == AUTOPROF_BEST else wins(new_all, model, AUTOPROF_BEST),
                         "-" if model == PHOTUTILS_BEST else wins(new_all, model, PHOTUTILS_BEST)])
        print(markdown(rows, ["model", "n", "median before", "median now", "p90 now", "% better by > 2 %",
                              "% worse by > 2 %", "% wins vs best AutoProf", "% wins vs best photutils"]))

        print("## Median by zone (now)\n")
        rows = []
        for zone in ("inner", "mid", "outer"):
            table = wide(new, zone)
            rows.append([zone] + [f"{table[m].median():.3f}" for m in MODELS if m[2] != "native"])
        print(markdown(rows, ["zone"] + [f"{m[0]} `{m[1]}` {m[2]}" for m in MODELS if m[2] != "native"]))

        print("## Harmonics on against off (`samp_cubic_ea`, `log_on` / `log_off`, paired, now)\n")
        rows = []
        on, off = ("isoster", "samp_cubic_ea", "log_on"), ("isoster", "samp_cubic_ea", "log_off")
        for zone in ("all", "outer"):
            table = wide(new, zone)
            ratio = (table[on] / table[off]).dropna()
            groups = [("every input", ratio)] + [(f"depth {k}", g) for k, g in ratio.groupby(level="depth")] + [
                (f"z = {k}", g) for k, g in ratio.groupby(level="redshift")]
            for label, g in groups:
                rows.append([zone, label, str(len(g)), f"{g.median():.3f}", f"{100 * (g > 1.02).mean():.0f}", f"{100 * (g < 0.98).mean():.0f}"])
        print(markdown(rows, ["zone", "inputs", "n", "median ratio", "% worse by > 2 %", "% better by > 2 %"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
