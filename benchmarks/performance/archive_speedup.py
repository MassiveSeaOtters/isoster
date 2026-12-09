"""Promote a bench_vs_photutils run to the committed speedup archive.

``bench_vs_photutils.py`` writes its full results under ``outputs/``, which is
gitignored. This reduces that run to the summary the repository quotes --
median, quartiles, extremes, and the grid-coverage figures -- and writes it to
``reference_speedup.json`` beside this script, where it is tracked.

``check_speedup_claims.py`` then verifies that the pages quoting the number
(README, ``CLAUDE.md``, ``CITATION.cff``, the documentation home page, the
publication status table and the consistency audit) still match that archive,
including the isoster version and date each page names, and runs in the docs CI
job. The three files form the same contract ``benchmarks/draft_timings/``
implements for the technical chapter: measure, archive, and fail the build if
the prose drifts.

Coverage is archived, not just performance. Neither tool is guaranteed to fit
every configuration in the grid, and a summary that silently reported only the
survivors would read as though the grid were smaller than it is.

Provenance is archived from the run's own ``provenance`` block: the isoster
version and import path, the git commit of the scripts and of the package,
whether either tree had uncommitted changes, the date, the machine, the load
average and busiest processes at the start and the end, the protocol, the
repeat count and the warm-up. A run written before that block existed (the
isoster 1.1.0 sweep) archives without it, and the checker cannot then verify
the version labels.

Usage (session B, isoster 1.7.0)::

    uv run python benchmarks/performance/bench_vs_photutils.py --no-failure-plots \
        --output outputs/benchmark_session_b/b3/full
    uv run python benchmarks/performance/archive_speedup.py \
        --results outputs/benchmark_session_b/b3/full/benchmark_results.json \
        --compare-to <previous reference_speedup.json>

The isoster 1.1.0 sweep is ``bench_vs_photutils.py --protocol single-pass``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = REPO_ROOT / "outputs" / "benchmarks_performance" / "bench_vs_photutils" / "benchmark_results.json"
ARCHIVE = Path(__file__).resolve().parent / "reference_speedup.json"

WHAT = (
    "Wall-time ratio photutils.isophote / isoster on a synthetic Sersic grid. "
    "Every completed case also had to pass the script's accuracy criteria "
    "against the true profile. This is a synthetic sweep, not a real-image "
    "benchmark."
)


def _describe_tool_failures(tool: str, field: str, failures: list[dict], attempted: int) -> str:
    """One tool's failures, described from the records."""
    if not failures:
        return f"{tool} fitted all {attempted} attempted configurations."

    def _spread(key: str) -> str:
        values = sorted({f"{f[key]}" for f in failures})
        return values[0] if len(values) == 1 else "varies (" + ", ".join(values) + ")"

    exceptions = sorted({f"{f.get('exception_type', 'Unknown')}: {f.get('message', '')}" for f in failures})
    exception_text = exceptions[0] if len(exceptions) == 1 else "; ".join(exceptions)
    return (
        f"{tool} could not fit {len(failures)} of the {attempted} attempted configurations "
        f"(listed in {field}). Across those cases: n={_spread('n')}, R_e={_spread('R_e')}, "
        f"eps={_spread('eps')}, pa={_spread('pa')}, noise_snr={_spread('noise_snr')}. "
        f"Reported failure -- {exception_text}."
    )


def describe_failures(
    photutils_failures: list[dict],
    attempted: int,
    completed: int,
    isoster_failures: list[dict] | None = None,
) -> str:
    """Describe the excluded configurations *from the records*, not from memory.

    An earlier version hard-coded the failure pattern and the exception text.
    That is fine until a run fails differently, at which point the archive
    carries a confident description of something that did not happen.
    ``isoster_failures`` is None for a run that did not record them (before
    session B an isoster exception stopped the script instead).
    """
    excluded = attempted - completed
    parts = [_describe_tool_failures("photutils", "failed_configurations", photutils_failures, attempted)]
    if isoster_failures is None:
        parts.append("isoster failures were not recorded by this run.")
    else:
        parts.append(_describe_tool_failures("isoster", "isoster_failed_configurations", isoster_failures, attempted))
    if excluded == 0:
        parts.append("Nothing is excluded.")
    else:
        parts.append(
            f"The {excluded} configurations either tool could not fit are excluded from every "
            f"statistic here, which therefore describe the {completed} configurations both tools "
            f"fitted and say nothing about the {excluded} others. Read the parameter spread above "
            f"before assuming the exclusions are random: a value that does not vary is a "
            f"systematic gap in coverage."
        )
    return " ".join(parts)


# The isoster 1.1.0 sweep's protocol (bench_vs_photutils.py --protocol
# single-pass). Kept verbatim: compare_archives treats any change in this text
# as a change of protocol.
SINGLE_PASS_PROTOCOL_CAVEAT = (
    "Each configuration is timed ONCE per tool, isoster first and photutils "
    "second, with no warm-up, no repetition and no interleaving. The quartiles "
    "below are spread across grid CONFIGURATIONS, not across repeated timings "
    "of one configuration, so they do not characterise timing noise. This is "
    "an archived single sweep, not a controlled timing study of the kind "
    "benchmarks/draft_timings implements. The measured ratio is large enough "
    "(tens of times) that ordering and warm-up effects are unlikely to change "
    "its order of magnitude, but they have not been quantified. Quote the "
    "median and quartiles; treat the extremes as indicative only. Pass "
    "--compare-to <previous archive> to have the run-to-run drift measured "
    "and recorded here instead of assumed."
)


def protocol_caveat(provenance: dict | None) -> str:
    """What the timings mean under the protocol that produced them."""
    if not provenance or provenance.get("protocol") != "controlled":
        return SINGLE_PASS_PROTOCOL_CAVEAT
    return (
        f"Controlled protocol (bench_vs_photutils.py at git {provenance.get('git_head')}): one "
        "untimed fit of each tool before any timing (isoster's compiled kernels loaded from their "
        f"cache, photutils settled), then {provenance['repeats']} fits per tool and configuration. "
        "The tool that runs first alternates from one configuration to the next and from one round "
        "to the next. The per-configuration ratio is the median photutils time over the median "
        "isoster time; the quartiles below are spread across grid CONFIGURATIONS. Timing noise "
        "within a configuration is archived separately (ratio_spread_across_rounds), as is the "
        "effect of running order (order_effect_first_over_second). isoster runs with its package "
        "defaults apart from the ellipse start and the radius grid, so errors, harmonics and "
        "intens_err_with_geometry are computed; photutils gets the same start and grid, "
        "isoster's default clipping and integrmode 'bilinear' (build_isoster_config and "
        "build_photutils_arguments at that commit). Quote the median and quartiles; treat the "
        "extremes as indicative only."
    )


# The complete input identity of a configuration, including the seed: two runs
# differing only in seed are different inputs, not a repeat measurement.
CASE_KEYS = ("n", "R_e", "eps", "pa", "noise_snr", "image_size", "seed")

# Environment comparison is a DENY-list, not an allow-list. An allow-list only
# compares the fields someone thought to enumerate, so a newly recorded field --
# photutils' version, say, or the hardware model -- is silently ignored and two
# genuinely different environments compare equal. Everything recorded is
# compared except fields that are expected to differ between any two runs, or
# that are checked separately with a better message.
VOLATILE_ENVIRONMENT_KEYS = frozenset(
    {
        "generated_at_utc",  # a timestamp; differs by construction
        "git_sha",  # compared separately, as a code-revision blocker
        "git_worktree",  # compared separately, as a provenance blocker
    }
)


def case_identity(params: dict) -> tuple:
    """A configuration's identity, independent of dict ordering."""
    return tuple(params.get(key) for key in CASE_KEYS)


def fingerprint_cases(cases: list[tuple]) -> str:
    """Stable digest over a set of configurations.

    Counting cases is not the same as knowing which cases. Two runs can both
    complete 237 of 243 while disagreeing about *which* six photutils dropped,
    and comparing counts alone would call that a controlled pair.
    """
    payload = json.dumps(sorted(repr(case) for case in cases), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compare_archives(previous: dict, current: dict) -> dict:
    """Report drift between two archives, and whether it can be attributed.

    Two numbers differing is a *measurement*; saying why they differ is an
    *inference*, and the inference only holds if everything except the thing
    being blamed was held fixed. An earlier version of this function reported
    the numbers and then concluded that movement in the extremes "is the
    single-timing protocol showing, not a change in the software" -- without
    checking that the two archives came from the same code, the same grid, the
    same protocol, or clean trees. Run against a dirty archive from a different
    commit, it made that causal claim anyway.

    So: the differences are always reported, plainly. The interpretation is
    attached only when the comparison is controlled, and when it is not, the
    blockers are named instead.
    """
    old_speed, current_speed = previous["speedup"], current["speedup"]
    differences = {
        key: {
            "previous": old_speed[key],
            "current": current_speed[key],
            "delta": round(current_speed[key] - old_speed[key], 2),
        }
        for key in ("median", "q1", "q3", "min", "max")
    }

    def _env(archive: dict, key: str):
        return (archive.get("environment") or {}).get(key)

    def _clean(archive: dict) -> bool:
        return ((archive.get("environment") or {}).get("git_worktree") or {}).get("dirty") is False

    blockers = []
    if _env(previous, "git_sha") != _env(current, "git_sha"):
        blockers.append(f"different code revision ({_env(previous, 'git_sha')} vs {_env(current, 'git_sha')})")
    if not _clean(previous) or not _clean(current):
        which = [label for label, archive in (("previous", previous), ("current", current)) if not _clean(archive)]
        blockers.append(f"unreproducible provenance: {', '.join(which)} archive not from a clean tree")

    # Counts first, because they give the clearer message when they differ;
    # then identities, which catch the case where the counts agree but the
    # configurations behind them do not.
    for field, label in (
        ("attempted_cases", "grid size"),
        ("completed_cases", "completed-case count"),
        ("photutils_failures", "photutils excluded-case count"),
        ("isoster_failures", "isoster excluded-case count"),
    ):
        if previous.get(field) != current.get(field):
            blockers.append(f"different {label} ({previous.get(field)} vs {current.get(field)})")
    for field, label in (
        ("completed_fingerprint", "completed cases"),
        ("excluded_fingerprint", "excluded cases"),
    ):
        old_print, new_print = previous.get(field), current.get(field)
        if old_print is None or new_print is None:
            blockers.append(
                f"cannot verify {label}: one archive predates the {field} field, so the "
                "configurations behind the counts are unknown"
            )
        elif old_print != new_print:
            blockers.append(f"different {label} (same count, different configurations)")

    if previous.get("source") != current.get("source"):
        blockers.append("different benchmark script")
    if previous.get("protocol_caveat") != current.get("protocol_caveat"):
        blockers.append("different measurement protocol")

    # Every recorded environment field except the volatile ones. A NumPy or
    # photutils upgrade, a different machine model, or a change in thread count
    # all move timing ratios while the platform string stays put.
    previous_env = previous.get("environment") or {}
    current_env = current.get("environment") or {}
    for key in sorted((set(previous_env) | set(current_env)) - VOLATILE_ENVIRONMENT_KEYS):
        if previous_env.get(key) != current_env.get(key):
            blockers.append(f"different {key} ({previous_env.get(key)!r} vs {current_env.get(key)!r})")

    summary = ", ".join(
        f"{key} {value['previous']}x -> {value['current']}x ({value['delta']:+})" for key, value in differences.items()
    )

    if blockers:
        interpretation = (
            "NOT ATTRIBUTABLE. These archives are not a controlled comparison: "
            + "; ".join(blockers)
            + ". The differences above are reported as measurements only -- they cannot be "
            "assigned to timing noise, to the protocol, or to a change in the software, "
            "because more than one thing changed between the runs."
        )
    else:
        interpretation = (
            "Controlled comparison: same commit, both from clean trees, identical grid "
            "and identical completed/excluded configurations by fingerprint, same "
            "script and protocol, and every recorded environment field matching "
            "(Python, NumPy, SciPy, Numba, photutils, astropy, CPU, hardware model "
            "and threading). With the code and the inputs held fixed, the "
            "differences above are run-to-run variation of the measurement itself. "
            "Movement larger in the extremes than in the median and quartiles is "
            "consistent with timing each configuration once, though two runs cannot "
            "separate that from any other unrecorded variation."
        )

    return {
        "differences": differences,
        "summary": summary,
        "controlled": not blockers,
        "blockers": blockers,
        "interpretation": interpretation,
    }


CAVEAT = (
    "Absolute times are machine-specific. The ratio is less machine-dependent "
    "than absolute time, but it is not portable: hardware, BLAS, and library "
    "versions all change ratios too. One run on one machine."
)


# Configuration parameters the ratio is broken down by. The image size is one
# value (512 px) in this grid; R_e also sets the outer radius, maxsma =
# min(246, 6 R_e) px, so R_e = 20 px fits fewer isophotes than 50 and 100 px,
# which share the same outer radius.
BREAKDOWN_KEYS = ("n", "R_e", "eps", "pa", "noise_snr")

# Run-level diagnostics carried from the results file's summary when present.
DIAGNOSTIC_KEYS = (
    "deterministic_isophote_counts",
    "order_effect_first_over_second",
    "ratio_spread_across_rounds",
    "time_s",
)


def _breakdown(cases: list[dict], key: str) -> dict:
    """Median, quartiles and extremes of the ratio for each value of one parameter."""
    groups: dict[str, list[float]] = collections.defaultdict(list)
    for case in cases:
        groups[str(case["params"][key])].append(case["speedup"])

    def _order(item):
        try:
            return (0, float(item[0]))
        except ValueError:
            return (-1, 0.0)  # "None" (noiseless) first

    table = {}
    for value, ratios in sorted(groups.items(), key=_order):
        row = {"n": len(ratios), "median": round(statistics.median(ratios), 1)}
        if len(ratios) >= 2:
            quartiles = statistics.quantiles(ratios, n=4)
            row["q1"], row["q3"] = round(quartiles[0], 1), round(quartiles[2], 1)
        row["min"], row["max"] = round(min(ratios), 1), round(max(ratios), 1)
        table[value] = row
    return table


def _provenance_warning(run: dict) -> str | None:
    """Why the run's provenance is not reproducible, or None when it is."""
    reasons = []
    if (run["environment"].get("git_worktree") or {}).get("dirty") is not False:
        reasons.append(
            "the working tree did not match its recorded commit, or its state could not be "
            "determined (see environment.git_worktree)"
        )
    provenance = run.get("provenance") or {}
    if provenance.get("package_dirty"):
        reasons.append("isoster/ had uncommitted changes")
    if provenance.get("scripts_dirty"):
        reasons.append("the benchmark scripts had uncommitted changes")
    if not reasons:
        return None
    return "Produced from a tree where " + "; ".join(reasons) + ". Not reproducible provenance."


def summarize(results_path: Path, previous_archive: Path | None = None) -> dict:
    """Reduce one benchmark run to the archived summary."""
    run = json.loads(results_path.read_text())
    summary = run["summary"]
    provenance = run.get("provenance")
    if provenance and provenance.get("every", 1) != 1:
        raise SystemExit(
            f"this run timed every {provenance['every']}-th configuration only (a pilot); "
            "refusing to archive a subset as the sweep"
        )
    completed_cases = [case for case in run["test_cases"] if case.get("speedup")]
    speedups = sorted(case["speedup"] for case in completed_cases)
    if len(speedups) < 4:
        raise SystemExit(f"only {len(speedups)} timed cases; refusing to archive a summary this thin")
    quartiles = statistics.quantiles(speedups, n=4)

    attempted = summary["attempted_cases"]
    completed = len(speedups)
    photutils_failed = summary["failed_configurations"]
    # None for a run written before isoster failures were recorded.
    isoster_failed = summary.get("isoster_failed_configurations")
    excluded_identities = sorted(
        {case_identity(entry) for entry in photutils_failed + (isoster_failed or [])}, key=repr
    )
    if completed + len(excluded_identities) != attempted:
        raise SystemExit(
            f"run is internally inconsistent: {completed} completed + {len(excluded_identities)} "
            f"excluded != {attempted} attempted"
        )

    archived = {
        "source": "benchmarks/performance/bench_vs_photutils.py",
        "what": WHAT,
        # Who ran what, where and when: version, commits, date, machine, load,
        # protocol and repeats, copied from the run. None for a run written
        # before the block existed (the isoster 1.1.0 sweep).
        "provenance": provenance,
        "coverage_caveat": describe_failures(photutils_failed, attempted, completed, isoster_failed),
        "protocol_caveat": protocol_caveat(provenance),
        # Environment and worktree state are the BENCHMARK RUN's, carried over
        # from the results file -- not this script's. That is the provenance
        # that matters: it says whether the code that produced the timings can
        # be reconstructed from the recorded commit.
        "environment": run["environment"],
        "provenance_warning": _provenance_warning(run),
        "attempted_cases": attempted,
        "completed_cases": completed,
        "excluded_cases": len(excluded_identities),
        "photutils_failures": len(photutils_failed),
        "failed_configurations": photutils_failed,
        "isoster_failures": None if isoster_failed is None else len(isoster_failed),
        "isoster_failed_configurations": isoster_failed,
        # Identities, not just counts: see fingerprint_cases.
        "completed_fingerprint": fingerprint_cases([case_identity(case["params"]) for case in completed_cases]),
        "excluded_fingerprint": fingerprint_cases(excluded_identities),
        "all_completed_cases_passed": bool(summary["all_completed_cases_passed"]),
        "speedup": {
            "median": round(statistics.median(speedups), 1),
            "q1": round(quartiles[0], 1),
            "q3": round(quartiles[2], 1),
            "min": round(speedups[0], 1),
            "max": round(speedups[-1], 1),
        },
        "speedup_by_parameter": {key: _breakdown(completed_cases, key) for key in BREAKDOWN_KEYS},
        "run_diagnostics": {key: summary[key] for key in DIAGNOSTIC_KEYS if key in summary},
        "caveat": CAVEAT,
    }
    if previous_archive is not None:
        if not previous_archive.is_file():
            raise SystemExit(f"--compare-to archive not found: {previous_archive}")
        archived["run_to_run_drift"] = compare_archives(json.loads(previous_archive.read_text()), archived)
    return archived


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="Run to archive.")
    parser.add_argument(
        "--compare-to",
        type=Path,
        help=(
            "A previous reference_speedup.json. When given, the run-to-run drift "
            "between it and this run is measured and recorded in the archive. "
            "Without it no drift claim is made, because there is nothing to "
            "measure it against."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ARCHIVE,
        help="Where to write the archive (default: the tracked reference_speedup.json).",
    )
    args = parser.parse_args()

    if not args.results.is_file():
        raise SystemExit(f"results not found: {args.results}\nRun bench_vs_photutils.py first.")

    archived = summarize(args.results, previous_archive=args.compare_to)
    args.output.write_text(json.dumps(archived, indent=2) + "\n")
    print(f"archived {args.output}")
    print(json.dumps(archived["speedup"], indent=2))
    print(
        f"coverage: {archived['completed_cases']} completed of {archived['attempted_cases']} attempted; "
        f"{archived['photutils_failures']} photutils failures, {archived['isoster_failures']} isoster failures"
    )
    provenance = archived["provenance"] or {}
    print(
        f"provenance: isoster {provenance.get('isoster_version')} (package {provenance.get('package_commit')}), "
        f"scripts {provenance.get('git_head')}, {provenance.get('date')}, protocol {provenance.get('protocol')}, "
        f"{provenance.get('repeats')} repeats"
    )
    if archived["provenance_warning"]:
        print(f"WARNING: {archived['provenance_warning']}")


if __name__ == "__main__":
    main()
