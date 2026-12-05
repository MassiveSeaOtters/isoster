"""U5: score the synthetic suite before and after U5 and check that working fits are identical.

Success (as in the research study, exp08): no first-isophote failure, at least 20 usable rings
(stop code 0, 1, 2), and at sma >= 20 a median |eps - eps_ref| < 0.05 and a median
|PA - PA_true| < 5 deg. eps_ref from references_<which>.json (suite_references.py).
Identical: every ring of the two fits has the same sma, eps, pa, x0, y0, intens and stop code.

usage: suite_summarize.py {flat,normal,flat_mb,normal_mb} [BEFORE_LABEL AFTER_LABEL]   (default: before after)
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EVIDENCE_DATA", os.path.join(HERE, "..", "..", "..", "..", "outputs", "benchmark_prepaper_fixes", "rerun", "u5"))
os.makedirs(DATA, exist_ok=True)
RING_KEYS = ("sma", "eps", "pa", "x0", "y0", "intens", "code")


def case_key(r):
    return f"{r['kind']}|{r['eps_true']}|{r['pa_true']}|{r['psf']}|{r['snr']}"



def score(r, ref):
    """(success, median |eps - eps_ref|, median |dPA| deg) over usable rings at sma >= 20."""
    sma, eps, pa, code = (np.asarray(r[k], dtype=float) for k in ("sma", "eps", "pa", "code"))
    usable = np.isin(code, (0, 1, 2))
    outer = usable & (sma >= 20)
    if r["fail"] or not outer.any():
        return False, np.nan, np.nan
    eps_ref = np.full(outer.sum(), r["eps_true"]) if ref["sma"] is None else np.interp(sma[outer], ref["sma"], ref["eps"])
    deps = float(np.median(np.abs(eps[outer] - eps_ref)))
    d = (pa[outer] - r["pa_true"]) % np.pi
    dpa = float(np.degrees(np.median(np.minimum(d, np.pi - d))))
    return bool(usable.sum() >= 20 and deps < 0.05 and dpa < 5.0), deps, dpa


def identical(a, b):
    return all(
        len(a[k]) == len(b[k]) and np.array_equal(np.asarray(a[k], float), np.asarray(b[k], float), equal_nan=True)
        for k in RING_KEYS
    )


def main(which, before, after):
    # flat_mb / normal_mb (multiband_suite.py) are scored with the single-band references.
    with open(os.path.join(DATA, f"references_{which.split('_')[0]}.json")) as fh:
        refs = json.load(fh)
    runs = {}
    for label in (before, after):
        with open(os.path.join(DATA, f"suite_{which}_{label}.jsonl")) as fh:
            for line in fh:
                rec = json.loads(line)
                runs[(label, rec["variant"], case_key(rec))] = rec
    ref_labels = [v["label"] for v in refs.values()]
    print(f"[{which}] references: " + ", ".join(f"{lab} {ref_labels.count(lab)}" for lab in sorted(set(ref_labels))))
    variants = list(dict.fromkeys(k[1] for k in runs))
    keys = sorted({k[2] for k in runs})
    eps_values = sorted({float(k.split("|")[1]) for k in keys})
    kinds = list(dict.fromkeys(k.split("|")[0] for k in keys))

    scored = {}
    print(f"\n[{which}] first-isophote failures, good fits and rescued fits, of {len(keys)} cases")
    print(f"{'variant':8s} {'run':7s} {'fail':>5s} {'good':>5s} {'rescued':>8s} | failures at eps " + " ".join(f"{e:>5.2f}" for e in eps_values))
    for v in variants:
        for label in (before, after):
            recs = [runs[(label, v, k)] for k in keys]
            scored[(label, v)] = [score(r, refs[k]) for r, k in zip(recs, keys)]
            by_eps = [sum(r["fail"] for r, k in zip(recs, keys) if float(k.split("|")[1]) == e) for e in eps_values]
            print(
                f"{v:8s} {label:7s} {sum(r['fail'] for r in recs):5d} {sum(s[0] for s in scored[(label, v)]):5d} "
                f"{sum(r['rescued'] for r in recs):8d} | {'':15s}" + " ".join(f"{n:5d}" for n in by_eps)
            )

    print(f"\n[{which}] good fits by galaxy kind, {before} -> {after} (of {len(keys) // len(kinds)} each)")
    for v in variants:
        cells = []
        for kind in kinds:
            n = [sum(s[0] for s, k in zip(scored[(lab, v)], keys) if k.split("|")[0] == kind) for lab in (before, after)]
            cells.append(f"{kind} {n[0]} -> {n[1]}")
        print(f"  {v:8s} " + " | ".join(cells))

    print(f"\n[{which}] over good fits: median of the per-fit median |eps - eps_ref| and |dPA| (deg) at sma >= 20")
    for v in variants:
        for label in (before, after):
            good = [s for s in scored[(label, v)] if s[0]]
            if good:
                print(f"  {v:8s} {label:7s} n {len(good):3d}  |deps| {np.median([s[1] for s in good]):.4f}  |dPA| {np.median([s[2] for s in good]):.2f}")

    print(f"\n[{which}] {before} -> {after}: fits that worked {before} and are identical ring for ring {after}")
    for v in variants:
        worked = [k for k in keys if not runs[(before, v, k)]["fail"]]
        same = sum(identical(runs[(before, v, k)], runs[(after, v, k)]) for k in worked)
        fixed = sum(runs[(before, v, k)]["fail"] and not runs[(after, v, k)]["fail"] for k in keys)
        broken = sum(not runs[(before, v, k)]["fail"] and runs[(after, v, k)]["fail"] for k in keys)
        print(f"  {v:8s} worked {len(worked):3d}, identical {same:3d}; failures fixed {fixed}, new failures {broken}")

    if which.startswith("flat"):
        print(f"\n[flat] rescued fits ({after}) that are not good fits")
        for v in variants:
            rescued = [(k, s) for k, s in zip(keys, scored[(after, v)]) if runs[(after, v, k)]["rescued"]]
            not_good = [f"{k} (|deps| {s[1]:.3f}, |dPA| {s[2]:.1f})" for k, s in rescued if not s[0]]
            print(f"  {v:8s} rescued {len(rescued)}, good {len(rescued) - len(not_good)}, not good {len(not_good)}")
            for line in not_good:
                print(f"      {line}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], *(args[1:3] if len(args) >= 3 else ("before", "after")))
