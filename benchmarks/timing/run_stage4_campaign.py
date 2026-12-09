#!/usr/bin/env python
"""Run the frozen Part B Stage 4 three-way timing campaign.

The plan defaults to the amended Stage 3 parameters (``frozen_stage3_parameters_v2.json``,
isoster timed with its cubic default and with the bilinear read); ``--parameters`` with
``frozen_stage3_parameters.json`` reproduces the August plan. ``--dry-run`` only prints the
plan. ``--shared-machine-policy shared_machine_policy.json`` replaces the August quiet-machine
gate (session B amendment): a higher preflight load ceiling, named processes recorded instead of
stopping a session, only a thermal warning stops one. The session B launch wrapper is
``launch_stage4_session_b.sh``.
"""

from __future__ import annotations

import argparse
import functools
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.timing.accuracy_thresholds import CONTAMINATION, benchmark_host_mismatches  # noqa: E402
from benchmarks.timing.preflight import (  # noqa: E402
    baseline,
    busiest_processes,
    competing_processes,
    evaluate,
    load_machine_policy,
    observed_benchmark_host,
    thermal_warnings,
)
from benchmarks.timing.run_stage2_calibration import (  # noqa: E402
    MAX_RETRIES,
    THREAD_LIMITS,
    _arm_label,
    _indicator_sample,
    _interpreter_calibration,
    _json_default,
    _mark_attempt_contaminated,
    _run_monitored_session,
    _set_accuracy_outcomes,
    _summary,
    _wait_for_clean_retry,
    isoster_provenance_without_import,
)
from benchmarks.timing.stage3_parameters import (  # noqa: E402
    FROZEN_STAGE3_PARAMETERS,
    isoster_config_by_tool,
    load_stage3_parameters,
    plan_tools,
)

#: Packages whose versions the summary embeds (the August record had to reconstruct them).
PROVENANCE_PACKAGES = ("isoster", "numpy", "scipy", "astropy", "photutils", "numba", "llvmlite")


def _timing_summaries(records):
    grouped = defaultdict(list)
    for record in records:
        if record["timing_eligible"]:
            grouped[_arm_label(record)].append(record)
    summaries = {}
    for label, arm_records in sorted(grouped.items()):
        session_medians = []
        for session_index in sorted({record["session_index"] for record in arm_records}):
            session_medians.append(
                statistics.median(
                    record["fit_plus_harness_s"] for record in arm_records if record["session_index"] == session_index
                )
            )
        summaries[label] = {
            "fit_only_s": _summary(record["fit_only_s"] for record in arm_records),
            "fit_plus_harness_s": _summary(record["fit_plus_harness_s"] for record in arm_records),
            "session_medians_s": session_medians,
            "session_median_interval_s": [min(session_medians), max(session_medians)],
            "calls_per_batch": arm_records[0]["calls_per_batch"],
            "ring_count_median": statistics.median(record["ring_count"] for record in arm_records),
            "coverage_fraction_min": min(record["coverage_fraction"] for record in arm_records),
        }
    return summaries


def _set_timing_eligibility(records):
    for record in records:
        record["timing_eligible"] = (
            record["execution_status"] == "ok"
            and record["coverage_status"] == "complete"
            and record["contamination_status"] == "clean"
        )


def _source_commit():
    """Commit of the code this runner was started from.

    A frozen ``git archive`` export carries it in ``SOURCE_COMMIT`` (written by the launch
    wrapper); a git checkout answers ``git rev-parse``, flagged when the tree is not clean.
    """
    stamp = REPO_ROOT / "SOURCE_COMMIT"
    if stamp.is_file():
        return {"commit": stamp.read_text().strip(), "source": "SOURCE_COMMIT of a git archive export"}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=REPO_ROOT).returncode != 0
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "source": "unknown: neither SOURCE_COMMIT nor a git checkout"}
    return {"commit": commit, "source": "git checkout with uncommitted changes" if dirty else "clean git checkout"}


def _project_provenance():
    """Interpreter, package versions and source commit, recorded before any session runs."""
    from isoster.config import IsosterConfig  # the parent is never timed; sessions import isoster themselves

    packages = {}
    for name in PROVENANCE_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "packages": packages,
        **isoster_provenance_without_import(),
        "isoster_default_sampling_interpolation": IsosterConfig().sampling_interpolation,
        "runner_root": str(REPO_ROOT),
        "source": _source_commit(),
        "session_thread_limits": THREAD_LIMITS,
    }


def _print_plan(parameters, path):
    batches = parameters["calls_per_batch_by_arm"]
    sessions_times_repetitions = parameters["sessions"] * parameters["repetitions_per_session"]
    expected_records = len(batches) * sessions_times_repetitions
    expected_calls = sum(batches.values()) * sessions_times_repetitions
    print(f"[stage4] plan: {path} (fingerprint {parameters['fingerprint']}, frozen {parameters['frozen_on']})")
    if "amends" in parameters:
        amends = parameters["amends"]
        print(f"[stage4] amends {amends['file']} (fingerprint {amends['fingerprint']}); see its 'amendment' field")
    print(f"[stage4] isoster configuration by tool: {json.dumps(isoster_config_by_tool(parameters), sort_keys=True)}")
    arms_by_tool = Counter()
    calls_by_tool = Counter()
    for label, count in batches.items():
        scope, tool = label.split("|")[:2]
        arms_by_tool[(scope, tool)] += 1
        calls_by_tool[(scope, tool)] += count * sessions_times_repetitions
    for scope in ("fixed_aperture", "end_to_end"):
        for tool in plan_tools(parameters):
            print(
                f"[stage4]   {scope:14s} {tool:16s} {arms_by_tool[(scope, tool)]:3d} arms, "
                f"{arms_by_tool[(scope, tool)] * sessions_times_repetitions:5d} records, "
                f"{calls_by_tool[(scope, tool)]:6d} timed calls"
            )
    print(
        f"[stage4] frozen plan: {len(batches)} arms, {expected_records} records, {expected_calls} timed calls",
        flush=True,
    )
    return expected_records


def _preflight(output, shared_machine_policy=None):
    rules = shared_machine_policy or CONTAMINATION
    sample_count = int(rules["baseline_samples"])
    interval_s = float(rules["baseline_interval_s"])
    load_limit = float(rules["baseline_median_max"])
    print(f"[stage4] preflight: {sample_count} load samples at {interval_s:g} s, ceiling {load_limit:g}", flush=True)
    readings = baseline(sample_count, interval_s)
    processes = [] if shared_machine_policy else competing_processes()
    thermal = thermal_warnings()
    host = observed_benchmark_host()
    problems = evaluate(readings, processes, thermal, benchmark_host_mismatches(host), load_limit=load_limit)
    payload = {**readings, "load_limit": load_limit, "processes": processes, "thermal": thermal, "host": host}
    if shared_machine_policy:
        payload["busiest_processes"] = busiest_processes(int(shared_machine_policy["busiest_processes_recorded"]))
    (output / "baseline.json").write_text(json.dumps(payload, indent=2))
    if problems:
        raise SystemExit("Stage 4 preflight failed: " + "; ".join(problems))
    print(f"[stage4] preflight passed; load median {readings['median']:.2f}", flush=True)
    return payload


def _run(args):
    parameters = load_stage3_parameters(args.parameters)
    expected_records = _print_plan(parameters, args.parameters)
    policy = load_machine_policy(args.shared_machine_policy) if args.shared_machine_policy else None
    sampler = functools.partial(_indicator_sample, policy) if policy else _indicator_sample
    print(
        f"[stage4] machine rules: {args.shared_machine_policy or 'August contract (quiet machine)'}"
        + (
            f"; preflight ceiling {policy['baseline_median_max']}, high-load flag {policy['high_load_flag']}"
            if policy
            else ""
        ),
        flush=True,
    )
    if args.dry_run:
        return
    if args.output.exists():
        raise SystemExit(f"Stage 4 output already exists: {args.output}")
    host_problems = benchmark_host_mismatches(observed_benchmark_host())
    if host_problems:
        raise SystemExit("Stage 4 host does not match the frozen contract: " + "; ".join(host_problems))
    first_sample = sampler()
    if first_sample["contaminated"]:
        raise SystemExit(
            "Stage 4 preflight found a thermal warning or competing process: "
            f"processes {first_sample['processes'] or 'none'}; thermal {first_sample['thermal']}"
        )
    provenance = _project_provenance()
    print(
        f"[stage4] isoster {provenance['isoster_version']} from {provenance['isoster_file']}; "
        f"source {provenance['source']['commit']} ({provenance['source']['source']})",
        flush=True,
    )
    args.output.mkdir(parents=True)
    preflight = _preflight(args.output, policy)

    attempts = []
    accepted = None
    session_runner = Path(__file__).with_name("run_stage2_calibration.py")
    for attempt_index in range(MAX_RETRIES + 1):
        attempt_dir = args.output / f"attempt_{attempt_index + 1:02d}"
        attempt_dir.mkdir()
        trace = [sampler()]
        attempt = {"attempt": attempt_index + 1, "trace": trace, "status": "running"}
        attempts.append(attempt)
        if attempt_index:
            _wait_for_clean_retry(trace, sampler)
        status = "contaminated" if trace[-1]["contaminated"] else "clean"
        interpreter = None
        if status == "clean":
            try:
                interpreter = _interpreter_calibration(args.autoprof_python)
            except Exception as error:  # noqa: BLE001
                status = "failed"
                attempt["error"] = f"interpreter calibration failed: {type(error).__name__}: {error}"
        for session_index in range(parameters["sessions"]):
            if status != "clean":
                break
            print(f"[stage4] starting session {session_index}", flush=True)
            session_output = attempt_dir / f"session_{session_index:02d}.json"
            command = [
                sys.executable,
                str(session_runner),
                "--session-index",
                str(session_index),
                "--repetitions",
                str(parameters["repetitions_per_session"]),
                "--session-output",
                str(session_output),
                "--stage",
                "campaign",
                "--timing-parameters",
                str(args.parameters),
            ]
            if args.autoprof_python:
                command.extend(["--autoprof-python", args.autoprof_python])
            status = _run_monitored_session(command, trace, sampler)
            print(f"[stage4] session {session_index} finished with status: {status}", flush=True)
        attempt.update({"status": status, "interpreter": interpreter})
        if status == "contaminated":
            _mark_attempt_contaminated(attempt_dir)
        (attempt_dir / "attempt.json").write_text(json.dumps(attempt, indent=2))
        if status == "clean":
            accepted = attempt_dir
            break
        if status == "failed":
            raise SystemExit("Stage 4 session failed; inspect the retained attempt")
    if accepted is None:
        raise SystemExit("Stage 4 remained contaminated after three retries")

    records = []
    sessions = []
    for path in sorted(accepted.glob("session_*.json")):
        payload = json.loads(path.read_text())
        sessions.append({key: value for key, value in payload.items() if key != "records"})
        records.extend(payload["records"])
    _set_timing_eligibility(records)
    accuracy_failures = _set_accuracy_outcomes(records)
    summary = {
        "stage": "Part B Stage 4 three-way timing campaign",
        "note": "It is not a survey; accuracy is descriptive and remains separate from timing eligibility.",
        "parameters": parameters,
        "parameters_path": str(args.parameters),
        "provenance": provenance,
        "host": observed_benchmark_host(),
        "baseline": preflight,
        "machine_policy_path": str(args.shared_machine_policy) if policy else None,
        "machine_policy": policy,
        "attempts": attempts,
        "accepted_attempt": str(accepted),
        "sessions": sessions,
        "records": records,
        "accuracy_evaluation_failures": accuracy_failures,
        "timing_summaries": _timing_summaries(records),
    }
    summary_path = args.output / "stage4_timing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=_json_default, allow_nan=True))
    eligible = sum(record["timing_eligible"] for record in records)
    print(f"[stage4] retained {len(records)} records; {eligible} timing-eligible", flush=True)
    print(f"[stage4] summary: {summary_path}", flush=True)
    if len(records) != expected_records or eligible != expected_records:
        raise SystemExit("Stage 4 execution, coverage, or contamination check failed")
    if len(summary["timing_summaries"]) != len(parameters["calls_per_batch_by_arm"]):
        raise SystemExit("Stage 4 timing summary is missing one or more arms")
    print("[stage4] campaign complete; accuracy outcomes are retained descriptively", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, default=FROZEN_STAGE3_PARAMETERS)
    parser.add_argument("--autoprof-python")
    parser.add_argument("--shared-machine-policy", type=Path, help="e.g. benchmarks/timing/shared_machine_policy.json")
    parser.add_argument("--dry-run", action="store_true")
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
