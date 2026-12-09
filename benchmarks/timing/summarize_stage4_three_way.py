#!/usr/bin/env python
"""Read-only report of a Stage 4 three-way timing campaign: spreads, paired ratios, load.

For every configuration (scope, fixture, noise arm, harmonics) it prints

- each tool's median ``fit_plus_harness_s`` with its middle half (25-75 %) and 5-95 % range
  over all timing-eligible records, and the spread of its session medians;
- each tool ratio as August defined it (median / median over the configuration's records),
  plus the median and 5-95 % range of the ratios formed within each round (same session,
  same realization: the tools ran back to back in shuffled order);
- whether the ratio is settled: its three session values and its values from the quieter and
  the busier half of the rounds agree within the policy's tolerance (largest / smallest - 1).

It also prints the 1-minute load over the accepted attempt and, with ``--august``, each
photutils and AutoProf median divided by August's (both tools are unchanged since August, so
this is the slowdown from the shared machine). Records carry their finish time only since
session B; for older campaigns the load split is reported as unavailable.

Usage::

    uv run python benchmarks/timing/summarize_stage4_three_way.py RUN/campaign/stage4_timing_summary.json \\
        --august /Users/shuang/.cache/isoster/stage4_campaign_20260826/stage4_timing_summary.json \\
        --json outputs/benchmark_timing/three_way_report.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

DEFAULT_TOLERANCE = 0.10
DEFAULT_HIGH_LOAD = 15.0


def _config(record):
    return (record["scope"], record["fixture"], record["noise_arm"], bool(record["harmonics_enabled"]))


def _spread(values):
    return max(values) / min(values) - 1.0


def _range(values):
    p05, p25, p75, p95 = np.percentile(values, [5, 25, 75, 95])
    return {"median": statistics.median(values), "p25": p25, "p75": p75, "p05": p05, "p95": p95}


def _accepted_trace(summary):
    accepted = Path(summary["accepted_attempt"]).name
    for attempt in summary["attempts"]:
        if f"attempt_{attempt['attempt']:02d}" == accepted:
            return sorted(attempt["trace"], key=lambda sample: sample["time"])
    raise ValueError(f"accepted attempt {accepted} not found among the attempts")


def _nearest_load(trace_times, trace_loads, when):
    index = bisect.bisect_left(trace_times, when)
    neighbours = [i for i in (index - 1, index) if 0 <= i < len(trace_times)]
    return trace_loads[min(neighbours, key=lambda i: abs(trace_times[i] - when))]


def _pairs(tools):
    isoster_tools = sorted(tool for tool in tools if tool.startswith("isoster"))
    pairs = [(slow, fast) for slow in ("photutils", "autoprof") for fast in isoster_tools]
    return pairs + [("autoprof", "photutils")]


def report(summary, august=None, tolerance=DEFAULT_TOLERANCE, high_load=DEFAULT_HIGH_LOAD):
    records = [record for record in summary["records"] if record["timing_eligible"]]
    trace = _accepted_trace(summary)
    trace_times = [sample["time"] for sample in trace]
    trace_loads = [sample["load"] for sample in trace]
    has_times = all("finished_unix_time" in record for record in records)
    for record in records:
        record["_load"] = _nearest_load(trace_times, trace_loads, record["finished_unix_time"]) if has_times else None

    times = defaultdict(dict)  # (config, tool) -> {(session, realization): (seconds, load)}
    for record in records:
        key = (record["session_index"], record["realization_index"])
        times[(_config(record), record["tool"])][key] = (record["fit_plus_harness_s"], record["_load"])
    tools = sorted({tool for _, tool in times})
    configs = sorted({config for config, _ in times})

    arms = {}
    for (config, tool), by_round in sorted(times.items()):
        values = [seconds for seconds, _ in by_round.values()]
        session_medians = [
            statistics.median(seconds for (session, _), (seconds, _) in by_round.items() if session == index)
            for index in sorted({session for session, _ in by_round})
        ]
        arms["|".join(map(str, (config[0], tool, *config[1:])))] = {
            **_range(values),
            "records": len(values),
            "session_medians": session_medians,
            "session_spread": _spread(session_medians),
        }

    ratios = []
    for config in configs:
        for slow, fast in _pairs(tools):
            if (config, slow) not in times or (config, fast) not in times:
                continue
            slow_rounds, fast_rounds = times[(config, slow)], times[(config, fast)]
            rounds = sorted(set(slow_rounds) & set(fast_rounds))
            row = {
                "scope": config[0],
                "fixture": config[1],
                "noise_arm": config[2],
                "harmonics_enabled": config[3],
                "ratio": f"{slow}/{fast}",
                "ratio_of_medians": statistics.median(slow_rounds[r][0] for r in slow_rounds)
                / statistics.median(fast_rounds[r][0] for r in fast_rounds),
                "per_round": _range([slow_rounds[r][0] / fast_rounds[r][0] for r in rounds]),
            }
            session_ratios = [
                statistics.median(slow_rounds[r][0] for r in rounds if r[0] == session)
                / statistics.median(fast_rounds[r][0] for r in rounds if r[0] == session)
                for session in sorted({r[0] for r in rounds})
            ]
            row["session_ratios"] = session_ratios
            row["session_spread"] = _spread(session_ratios)
            if has_times:
                round_load = {r: (slow_rounds[r][1] + fast_rounds[r][1]) / 2 for r in rounds}
                by_load = sorted(rounds, key=lambda r: round_load[r])
                halves = (by_load[: len(by_load) // 2], by_load[len(by_load) // 2 :])
                row["half_ratios"] = [
                    statistics.median(slow_rounds[r][0] for r in half)
                    / statistics.median(fast_rounds[r][0] for r in half)
                    for half in halves
                ]
                row["half_median_loads"] = [statistics.median(round_load[r] for r in half) for half in halves]
                row["half_spread"] = _spread(row["half_ratios"])
                row["settled"] = row["session_spread"] <= tolerance and row["half_spread"] <= tolerance
            else:
                row["half_ratios"] = row["half_median_loads"] = row["half_spread"] = None
                row["settled"] = None
            ratios.append(row)

    across = defaultdict(list)
    for row in ratios:
        across[(row["scope"], row["ratio"])].append(row)
    across_configurations = {
        f"{scope}|{ratio}": {
            "configurations": len(rows),
            "min": min(row["ratio_of_medians"] for row in rows),
            "median": statistics.median(row["ratio_of_medians"] for row in rows),
            "max": max(row["ratio_of_medians"] for row in rows),
            "settled": sum(bool(row["settled"]) for row in rows) if has_times else None,
            # The same median over configurations, from each session's ratios and each load half's.
            "median_by_session": [
                statistics.median(row["session_ratios"][index] for row in rows)
                for index in range(min(len(row["session_ratios"]) for row in rows))
            ],
            "median_by_load_half": (
                [statistics.median(row["half_ratios"][index] for row in rows) for index in (0, 1)]
                if has_times
                else None
            ),
        }
        for (scope, ratio), rows in sorted(across.items())
    }

    loads = {
        **_range(trace_loads),
        "samples": len(trace_loads),
        "fraction_above_high_load": sum(load > high_load for load in trace_loads) / len(trace_loads),
        "records_above_high_load": sum(record["_load"] > high_load for record in records) if has_times else None,
        "high_load_flag": high_load,
    }

    calibration = None
    if august is not None:
        august_medians = defaultdict(list)
        for record in august["records"]:
            if record["timing_eligible"] and record["tool"] in ("photutils", "autoprof"):
                august_medians[(_config(record), record["tool"])].append(record["fit_plus_harness_s"])
        by_tool = defaultdict(list)
        for (config, tool), values in august_medians.items():
            if (config, tool) in times:
                now = statistics.median(seconds for seconds, _ in times[(config, tool)].values())
                by_tool[f"{config[0]}|{tool}"].append(now / statistics.median(values))
        calibration = {
            label: {"arms": len(v), "min": min(v), "median": statistics.median(v), "max": max(v)}
            for label, v in sorted(by_tool.items())
        }

    spreads = defaultdict(list)
    for label, arm in arms.items():
        scope, tool = label.split("|")[:2]
        spreads[f"{scope}|{tool}"].append(arm["session_spread"])
    session_spread_by_tool = {
        label: {"arms": len(v), "median": statistics.median(v), "max": max(v)} for label, v in sorted(spreads.items())
    }

    return {
        "eligible_records": len(records),
        "session_spread_by_tool": session_spread_by_tool,
        "tolerance": tolerance,
        "load_split_available": has_times,
        "load": loads,
        "arms": arms,
        "ratios": ratios,
        "across_configurations": across_configurations,
        "slowdown_against_august": calibration,
    }


def _markdown(result):
    """The record's per-configuration tables: tool medians [session-median range] and ratios."""
    arms = result["arms"]
    present = {label.split("|")[1] for label in arms}
    tools = [tool for tool in ("isoster", "isoster_bilinear", "photutils", "autoprof") if tool in present]
    ratios = {
        (r["scope"], r["fixture"], r["noise_arm"], r["harmonics_enabled"], r["ratio"]): r for r in result["ratios"]
    }
    short = {"isoster": "I", "isoster_bilinear": "Ib", "photutils": "P", "autoprof": "A"}
    ratio_names = [
        f"{slow}/{fast}"
        for slow, fast in [(s, f) for s in ("photutils", "autoprof") for f in tools if f.startswith("isoster")]
        + [("autoprof", "photutils")]
    ]
    ratio_labels = ["/".join(short[t] for t in name.split("/")) for name in ratio_names]
    lines = []
    for scope, unit, scale in (("fixed_aperture", "ms", 1e3), ("end_to_end", "s", 1.0)):
        lines += [
            f"### {scope.replace('_', ' ')} (times in {unit}; median [lowest, highest session median])",
            "",
            "| Fixture | Noise | H | " + " | ".join(tools) + " | " + " | ".join(ratio_labels) + " |",
            "|---|---|:---:|" + "---:|" * (len(tools) + len(ratio_names)),
        ]
        configs = sorted({tuple(label.split("|")[i] for i in (2, 3, 4)) for label in arms if label.startswith(scope)})
        for fixture, noise, harmonics in configs:
            cells = []
            for tool in tools:
                arm = arms[f"{scope}|{tool}|{fixture}|{noise}|{harmonics}"]
                low, high = min(arm["session_medians"]), max(arm["session_medians"])
                cells.append(f"{scale * arm['median']:.3f} [{scale * low:.3f}, {scale * high:.3f}]")
            for name in ratio_names:
                row = ratios[(scope, fixture, noise, harmonics == "True", name)]
                cells.append(f"{row['ratio_of_medians']:.2f}" + ("" if row["settled"] in (True, None) else "*"))
            noise_label = "Gaussian" if noise.startswith("gaussian") else noise
            lines.append(
                f"| `{fixture}` | {noise_label} | {'on' if harmonics == 'True' else 'off'} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")
    lines.append(
        "I = isoster (default read), Ib = isoster bilinear, P = photutils, A = AutoProf; ratios are medians "
        "over the configuration's records. `*`: not settled (session or load-half values differ by more than "
        f"{100 * result['tolerance']:.0f} %)."
    )
    return "\n".join(lines) + "\n"


def _print(result):
    load = result["load"]
    print(f"eligible records: {result['eligible_records']}")
    print(
        f"1-minute load over the accepted attempt ({load['samples']} samples): median {load['median']:.2f}, "
        f"middle half {load['p25']:.2f}-{load['p75']:.2f}, 5-95 % {load['p05']:.2f}-{load['p95']:.2f}; "
        f"{100 * load['fraction_above_high_load']:.1f} % of samples above {load['high_load_flag']:g}"
        + (
            f"; {load['records_above_high_load']} records finished above it"
            if load["records_above_high_load"] is not None
            else ""
        )
    )
    print("\nratio of medians across configurations (August definition); settled = sessions and load halves agree")
    print(f"{'scope':15s} {'ratio':28s} {'n':>3s} {'min':>9s} {'median':>9s} {'max':>9s} {'settled':>8s}")
    for label, row in result["across_configurations"].items():
        scope, ratio = label.split("|")
        settled = "n/a" if row["settled"] is None else f"{row['settled']}/{row['configurations']}"
        print(
            f"{scope:15s} {ratio:28s} {row['configurations']:3d} {row['min']:9.2f} "
            f"{row['median']:9.2f} {row['max']:9.2f} {settled:>8s}"
        )
    print("\nthe same median over configurations from each session, and from the quieter / busier half")
    for label, row in result["across_configurations"].items():
        scope, ratio = label.split("|")
        halves = row["median_by_load_half"]
        print(
            f"{scope:15s} {ratio:28s} sessions "
            + " ".join(f"{v:8.2f}" for v in row["median_by_session"])
            + ("   halves " + " ".join(f"{v:8.2f}" for v in halves) if halves else "")
        )
    print("\nper configuration: ratio of medians; per-round median [5-95 %]; session spread; load-half spread")
    for row in result["ratios"]:
        per_round = row["per_round"]
        half = "n/a" if row["half_spread"] is None else f"{100 * row['half_spread']:.1f} %"
        print(
            f"{row['scope']:14s} {row['fixture']:18s} {row['noise_arm']:18s} H={'on ' if row['harmonics_enabled'] else 'off'} "
            f"{row['ratio']:28s} {row['ratio_of_medians']:9.2f}  {per_round['median']:9.2f} "
            f"[{per_round['p05']:.2f}, {per_round['p95']:.2f}]  {100 * row['session_spread']:5.1f} %  {half}"
        )
    print("\nspread of each arm's three session medians (largest / smallest - 1), over the tool's arms")
    for label, row in result["session_spread_by_tool"].items():
        print(f"{label:30s} {row['arms']:3d} arms  median {100 * row['median']:.1f} %  max {100 * row['max']:.1f} %")
    if result["slowdown_against_august"]:
        print("\nslowdown against August (this run's median / August's median, per arm)")
        for label, row in result["slowdown_against_august"].items():
            print(
                f"{label:25s} {row['arms']:3d} arms  min {row['min']:.3f}  median {row['median']:.3f}  max {row['max']:.3f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary", type=Path, help="stage4_timing_summary.json of the campaign")
    parser.add_argument("--august", type=Path, help="August's stage4_timing_summary.json, for the slowdown")
    parser.add_argument("--json", type=Path, help="also write the full report here")
    parser.add_argument("--markdown", type=Path, help="also write the per-configuration tables here")
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    policy = summary.get("machine_policy") or {}
    result = report(
        summary,
        json.loads(args.august.read_text()) if args.august else None,
        tolerance=float(policy.get("settled_tolerance", DEFAULT_TOLERANCE)),
        high_load=float(policy.get("high_load_flag", DEFAULT_HIGH_LOAD)),
    )
    _print(result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2))
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(result))


if __name__ == "__main__":
    main()
