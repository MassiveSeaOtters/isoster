"""Tables of a round-2 rescore or re-fit, next to the previous scoring.

Usage: python -m benchmarks.exhausted.analysis.round2_rescore_tables <analysis_root> <old_suffix> <new_suffix>
[--before-arm NEW=OLD ...]; for example ``.../analysis 2026_10_22 2026_11_29``; reads
``{huang2013,s4g}_full_<suffix>/fit_metrics.csv``. Every number is the truth-relative RMS in
per cent. Cross-tool wins use each tool's best model: AutoProf's profile drawn ``log_off``,
photutils' profile drawn ``log_on``.

"Before" compares each Isoster arm with the arm of the same name in the old scoring, unless
``--before-arm`` names another one: the 2026-10-10 campaigns have no ``samp_bilinear``, and
their ``ref_default`` read bilinearly, so a re-fit with isoster >= 1.1.0 is compared with
``--before-arm samp_bilinear=ref_default``. A model with no counterpart in the old scoring
gets "-" in the before columns.
"""

import argparse
from pathlib import Path

import pandas as pd

ISOSTER_ARMS = ["ref_default", "samp_bilinear", "samp_cubic", "samp_cubic_ea", "samp_cubic_snr200"]
AUTOPROF_BEST = ("autoprof", "baseline", "log_off")
PHOTUTILS_BEST = ("photutils", "baseline_median", "log_on")
MODELS = [("isoster", arm, r) for arm in ISOSTER_ARMS for r in ("log_off", "native", "log_on")] + [
    ("photutils", "baseline_median", "native"),
    PHOTUTILS_BEST,
    ("autoprof", "baseline", "native"),
    AUTOPROF_BEST,
]
COLUMNS = [
    "galaxy",
    "scenario",
    "redshift",
    "depth",
    "tool",
    "arm",
    "status",
    "renderer",
    "model_available",
    "zone",
    "truth_relative_rms",
]


def load(path):
    frame = pd.read_csv(path, usecols=COLUMNS)
    frame = frame[frame.status.eq("ok") & frame.model_available].copy()
    frame["rms"] = 100 * frame.truth_relative_rms
    return frame


def wide(frame, zone):
    return frame[frame.zone.eq(zone)].pivot_table(
        index=["galaxy", "scenario", "depth", "redshift"], columns=["tool", "arm", "renderer"], values="rms"
    )


def wins(table, model, other):
    if model not in table or other not in table:
        return "-"
    both = table[[model, other]].dropna()
    return f"{100 * (both[model] < both[other]).mean():.0f}"


def markdown(rows, head):
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows]) + "\n"


def median_or_dash(table, model, digits=3):
    return f"{table[model].median():.{digits}f}" if model in table else "-"


def main(root, old_suffix, new_suffix, before_arm):
    def before(model):
        tool, arm, renderer = model
        return (tool, before_arm.get(arm, arm), renderer) if tool == "isoster" else model

    for sample in ("s4g", "huang2013"):
        old, new = (
            load(Path(root) / f"{sample}_full_{suffix}" / "fit_metrics.csv") for suffix in (old_suffix, new_suffix)
        )
        old_all, new_all = wide(old, "all"), wide(new, "all")
        models = [m for m in MODELS if m in new_all]
        print(f"\n# {sample}: {len(new_all)} inputs\n")
        mapped = {m[1]: before(m)[1] for m in models if before(m) != m}
        if mapped:
            print("Before columns of " + ", ".join(f"`{n}` come from the old `{o}`" for n, o in mapped.items()) + ".\n")
        print("## Full aperture\n")
        rows = []
        for model in models:
            old_model = before(model)
            if old_model in old_all:
                ratio = (new_all[model] / old_all[old_model]).dropna()
                changed = [f"{100 * (ratio < 0.98).mean():.0f}", f"{100 * (ratio > 1.02).mean():.0f}"]
            else:
                changed = ["-", "-"]
            rows.append(
                [
                    " ".join(f"`{part}`" for part in model),
                    str(new_all[model].notna().sum()),
                    median_or_dash(old_all, old_model),
                    f"{new_all[model].median():.3f}",
                    f"{new_all[model].quantile(0.9):.2f}",
                    *changed,
                    "-" if model == AUTOPROF_BEST else wins(new_all, model, AUTOPROF_BEST),
                    "-" if model == PHOTUTILS_BEST else wins(new_all, model, PHOTUTILS_BEST),
                    "-" if model == AUTOPROF_BEST else wins(old_all, old_model, AUTOPROF_BEST),
                    "-" if model == PHOTUTILS_BEST else wins(old_all, old_model, PHOTUTILS_BEST),
                ]
            )
        print(
            markdown(
                rows,
                [
                    "model",
                    "n",
                    "median before",
                    "median now",
                    "p90 now",
                    "% better by > 2 %",
                    "% worse by > 2 %",
                    "% wins vs best AutoProf",
                    "% wins vs best photutils",
                    "% wins vs best AutoProf before",
                    "% wins vs best photutils before",
                ],
            )
        )

        zoned = [m for m in models if m[2] != "native"]
        for label, frame, pick in (("now", new, lambda m: m), ("before", old, before)):
            print(f"## Median by zone ({label})\n")
            rows = []
            for zone in ("inner", "mid", "outer"):
                table = wide(frame, zone)
                rows.append([zone] + [median_or_dash(table, pick(m)) for m in zoned])
            print(markdown(rows, ["zone"] + [f"{m[0]} `{m[1]}` {m[2]}" for m in zoned]))

        print("## Harmonics on against off (`samp_cubic_ea`, `log_on` / `log_off`, paired, now)\n")
        rows = []
        on, off = ("isoster", "samp_cubic_ea", "log_on"), ("isoster", "samp_cubic_ea", "log_off")
        for zone in ("all", "outer"):
            table = wide(new, zone)
            ratio = (table[on] / table[off]).dropna()
            groups = (
                [("every input", ratio)]
                + [(f"depth {k}", g) for k, g in ratio.groupby(level="depth")]
                + [(f"z = {k}", g) for k, g in ratio.groupby(level="redshift")]
            )
            for label, g in groups:
                rows.append(
                    [
                        zone,
                        label,
                        str(len(g)),
                        f"{g.median():.3f}",
                        f"{100 * (g > 1.02).mean():.0f}",
                        f"{100 * (g < 0.98).mean():.0f}",
                    ]
                )
        print(markdown(rows, ["zone", "inputs", "n", "median ratio", "% worse by > 2 %", "% better by > 2 %"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis_root", help="folder holding {huang2013,s4g}_full_<suffix>/")
    parser.add_argument("old_suffix")
    parser.add_argument("new_suffix")
    parser.add_argument(
        "--before-arm",
        nargs="*",
        default=[],
        metavar="NEW=OLD",
        help="compare the new Isoster arm NEW with the old arm OLD",
    )
    arguments = parser.parse_args()
    main(
        arguments.analysis_root,
        arguments.old_suffix,
        arguments.new_suffix,
        dict(item.split("=", 1) for item in arguments.before_arm),
    )
