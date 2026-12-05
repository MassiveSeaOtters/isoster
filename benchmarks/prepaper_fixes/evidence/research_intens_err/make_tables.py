"""Markdown calibration tables (reported/actual) from the saved Monte Carlo results.

Cell = median over rings of [median(error) / std(value)], with the range over rings
in brackets. Writes tables.md and prints it.
"""

import json
import os

import numpy as np

HERE = os.environ.get("EVIDENCE_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "research_intens_err"))
os.makedirs(HERE, exist_ok=True)
full = json.load(open(os.path.join(HERE, "full_fit_mc_200.json")))
fixed = json.load(open(os.path.join(HERE, "fixed_geometry_mc_400.json")))
psf = json.load(open(os.path.join(HERE, "full_fit_psf_200.json")))


def cell(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "-"
    return f"{np.median(vals):.2f} [{min(vals):.2f}-{max(vals):.2f}]"


lines = []
out = lines.append

out("## Table 1. Full isoster fits (geometry refitted per realisation)\n")
out("Reviewer's mock (Sersic n=1.5, r_e=15, eps=0.4, noise 0.5, 201x201), 14 rings with 15 < sma < 60, ")
out("200 realisations per case (at least 192 per ring). Actual = scatter of the value at fixed sma.\n")
out("| case | package `intens_err` (harmonic intercept) | rms/sqrt(N) on clipped average | exact, fixed geometry | **exact + geometry (recommended)** | block jackknife |")
out("|---|---|---|---|---|---|")


def full_rows(mask, order, noise, varmap, integ):
    for c in full:
        if (c["mask"], c["order"], c["noise"], c["varmap"], c["integrator"]) == (mask, order, noise, varmap, integ):
            return [e for e in c["rings"] if 15 < e["sma"] < 60]
    return None


specs = []
for mask in ("full", "star", "quarter", "half", "edge"):
    specs.append((mask, 3, "white", "none", "mean"))
for mask in ("full", "star", "quarter", "half", "edge"):
    specs.append((mask, 1, "white", "none", "mean"))
for mask in ("full", "quarter", "edge"):
    specs.append((mask, 3, "white", "none", "median"))
for mask in ("full", "quarter", "half"):
    specs.append((mask, 3, "white", "uniform", "mean"))
for mask in ("full", "quarter", "half"):
    specs.append((mask, 3, "corr0.5", "none", "mean"))
for spec in specs:
    rings = full_rows(*spec)
    if not rings:
        continue
    mask, order, noise, varmap, integ = spec
    exact = "exact_map" if varmap == "uniform" else "exact_white"
    label = f"{mask}, {'cubic' if order == 3 else 'bilinear'}, {integ}" + (", variance map" if varmap == "uniform" else "") + (", correlated noise (s=0.5 px)" if noise != "white" else "")
    out(
        f"| {label} | {cell([e['package_ratio'] for e in rings])} | {cell([e['ratio_vs_sma']['current'] for e in rings])} | "
        f"{cell([e['ratio_vs_sma'][exact] for e in rings])} | **{cell([e['ratio_vs_sma'][exact + '_geom'] for e in rings])}** | "
        f"{cell([e['ratio_vs_sma']['jackknife'] for e in rings])} |"
    )
    if noise != "white":
        out(f"| ... same, with the noise-correlation kernel supplied | | | {cell([e['ratio_vs_sma']['exact_corr'] for e in rings])} | **{cell([e['ratio_vs_sma']['exact_corr_geom'] for e in rings])}** | |")

out("\n## Table 2. Fixed (true) geometry: the sampling part alone\n")
out("Flat mock (constant + noise), 400 realisations per case, true geometry eps=0.4. Large rings: sma 12, 25, 50, 80; ")
out("small rings: sma 3 and 6 (64 samples each). Correlated noise: Gaussian-smoothed white noise, smoothing 0.5 or 1.0 px, ")
out("renormalised to the same per-pixel sigma; the variance map is then correct pixel by pixel but ignores the correlation.\n")
out("| case | rings | rms/sqrt(N) (current) | exact, no map | exact, map | exact + noise-correlation kernel | HAC, 8 lags | arc length x kernel | block jackknife |")
out("|---|---|---|---|---|---|---|---|---|")


def fixed_case(mask, order, noise, integ, signal="flat", varmap="uniform"):
    for c in fixed:
        if (c["mask"], c["order"], c["noise"], c["integrator"], c["signal"], c["varmap"]) == (mask, order, noise, integ, signal, varmap):
            return c
    return None


fspecs = []
for mask in ("full", "star", "quarter", "half", "edge"):
    fspecs.append((mask, 3, "white", "mean"))
fspecs.append(("full", 1, "white", "mean"))
fspecs.append(("half", 1, "white", "mean"))
fspecs.append(("full", 3, "white", "median"))
fspecs.append(("half", 3, "white", "median"))
fspecs.append(("full", 1, "white", "median"))
for noise in ("corr0.5", "corr1.0"):
    fspecs.append(("full", 3, noise, "mean"))
    fspecs.append(("half", 3, noise, "mean"))
    fspecs.append(("full", 3, noise, "median"))
for spec in fspecs:
    c = fixed_case(*spec)
    for group, sel in (("12-80", lambda a: a >= 10), ("3-6", lambda a: a < 10)):
        rings = [e for e in c["rings"] if sel(e["sma"])]
        mask, order, noise, integ = spec
        label = f"{mask}, {'cubic' if order == 3 else 'bilinear'}, {noise}, {integ}"
        r = lambda m: cell([e["ratio"][m][0] for e in rings if m in e["ratio"]])  # noqa: E731
        out(f"| {label} | {group} | {r('current')} | {r('exact_white')} | {r('exact_map')} | {r('exact_corr')} | {r('hac8')} | {r('arc_kernel')} | {r('jackknife')} |")
c = fixed_case("full", 3, "step", "mean", varmap="step")
for group, sel in (("12-80", lambda a: a >= 10), ("3-6", lambda a: a < 10)):
    rings = [e for e in c["rings"] if sel(e["sma"])]
    out(f"| full, cubic, depth step (variance x4 on one side), weighted mean | {group} | {cell([e['ratio']['current_map'][0] for e in rings])} (map form) | - | {cell([e['ratio']['exact_map'][0] for e in rings])} | - | - | - | - |")

out("\n## Table 3. Median integrator: exact correlated-sample factor vs the sqrt(pi/2) rule\n")
out("Fixed geometry, flat mock, white noise, variance map given (400 realisations). R = predicted Var(median)/Var(mean).\n")
out("| case | rings | R predicted (pi/2 = 1.571) | exact (arcsin) form | Var(mean) x pi/2 |")
out("|---|---|---|---|---|")
for mask, order in (("full", 1), ("full", 3), ("half", 3)):
    c = fixed_case(mask, order, "white", "median")
    for group, sel in (("12-80", lambda a: a >= 10), ("3-6", lambda a: a < 10)):
        rings = [e for e in c["rings"] if sel(e["sma"])]
        Rs = [e["diagnostics"]["median_ratio_R"] for e in rings]
        out(
            f"| {mask}, {'cubic' if order == 3 else 'bilinear'} | {group} | {min(Rs):.2f}-{max(Rs):.2f} | "
            f"{cell([e['ratio']['exact_map'][0] for e in rings])} | {cell([e['ratio']['exact_map_pi2'][0] for e in rings])} |"
        )

out("\n## Table 4. PSF-convolved galaxy (Gaussian FWHM 3.5 px), complete rings, full fits, 200 realisations\n")
out("| read | map | sma range | package `intens_err` | exact + geometry |")
out("|---|---|---|---|---|")
for key, label in (("o3_none", ("cubic", "no")), ("o1_none", ("bilinear", "no")), ("o3_uniform", ("cubic", "yes")), ("o1_uniform", ("bilinear", "yes"))):
    rows = psf[key]
    m = "exact_map_geom" if key.endswith("uniform") else "exact_white_geom"
    for lo, hi in ((1, 2), (2, 8), (8, 15), (15, 60)):
        sel = [r for r in rows if lo <= r["sma"] < hi]
        out(f"| {label[0]} | {label[1]} | {lo}-{hi} | {cell([r['package'] for r in sel])} | {cell([r[m] for r in sel])} |")

text = "\n".join(lines)
with open(os.path.join(HERE, "tables.md"), "w") as fh:
    fh.write(text + "\n")
print(text)
