#!/usr/bin/env python
"""Where a Stage 4 campaign's wall time went, by scope and tool (read-only).

Reads the accepted attempt of a Stage 4 campaign folder: each session file's records
and last-write time, and the attempt's monitoring trace. Prints

- per scope and tool: arms, records, timed calls, and the summed timed batches
  (``batch_fit_plus_harness_s``, the primary measurement times the batch count);
- per session: wall time (from the previous session's last write, or the first
  monitoring sample for session 0, to this session's last write), timed batches, and
  the rest, which is untimed bookkeeping (image rendering, accuracy inputs, rewriting
  the growing session file after every record, AutoProf worker start-up).

Usage::

    uv run python benchmarks/timing/summarize_stage4_wall_time.py \\
        /Volumes/galaxy/isophote/isoster/benchmarks/stage4_campaign_20260826
"""

from __future__ import annotations

import argparse
import datetime
import json
from collections import defaultdict
from pathlib import Path


def _utc(timestamp: float) -> str:
    return datetime.datetime.fromtimestamp(timestamp, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def summarize(campaign: Path, attempt_name: str | None = None) -> None:
    if attempt_name is None:
        summary_path = campaign / "stage4_timing_summary.json"
        attempts = sorted(path.name for path in campaign.glob("attempt_*") if path.is_dir())
        if not attempts:
            raise SystemExit(f"no attempt folder in {campaign}")
        attempt_name = attempts[-1]
        print(f"attempt: {attempt_name} (last of {len(attempts)}; summary present: {summary_path.is_file()})")
    attempt_dir = campaign / attempt_name
    attempt = json.loads((attempt_dir / "attempt.json").read_text())
    trace = attempt["trace"]
    print(f"attempt status: {attempt['status']}; monitoring samples: {len(trace)}")
    print(
        f"monitoring: {_utc(trace[0]['time'])} to {_utc(trace[-1]['time'])}, "
        f"{(trace[-1]['time'] - trace[0]['time']) / 3600:.3f} h"
    )

    timed_by_tool = defaultdict(float)
    records_by_tool = defaultdict(int)
    calls_by_tool = defaultdict(int)
    arms_by_tool = defaultdict(set)
    previous_end = trace[0]["time"]
    print()
    print(f"{'session':8s} {'records':>7s} {'wall s':>9s} {'timed s':>9s} {'untimed s':>9s}  last write")
    for session_path in sorted(attempt_dir.glob("session_*.json")):
        payload = json.loads(session_path.read_text())
        session_end = session_path.stat().st_mtime
        session_timed = 0.0
        for record in payload["records"]:
            key = (record["scope"], record["tool"])
            batch_s = record.get("batch_fit_plus_harness_s", 0.0)
            timed_by_tool[key] += batch_s
            session_timed += batch_s
            records_by_tool[key] += 1
            calls_by_tool[key] += record.get("calls_per_batch", 0)
            arms_by_tool[key].add((record["fixture"], record["noise_arm"], record["harmonics_enabled"]))
        wall = session_end - previous_end
        print(
            f"{session_path.stem:8s} {len(payload['records']):7d} {wall:9.1f} {session_timed:9.1f} "
            f"{wall - session_timed:9.1f}  {_utc(session_end)}"
        )
        previous_end = session_end

    print()
    print(f"{'scope':15s} {'tool':17s} {'arms':>4s} {'records':>7s} {'calls':>7s} {'timed s':>10s} {'timed h':>8s}")
    for key in sorted(timed_by_tool):
        print(
            f"{key[0]:15s} {key[1]:17s} {len(arms_by_tool[key]):4d} {records_by_tool[key]:7d} "
            f"{calls_by_tool[key]:7d} {timed_by_tool[key]:10.1f} {timed_by_tool[key] / 3600:8.3f}"
        )
    total = sum(timed_by_tool.values())
    print(f"all timed batches: {total:.1f} s = {total / 3600:.3f} h")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign", type=Path, help="Stage 4 campaign folder (the one holding attempt_NN/)")
    parser.add_argument("--attempt", help="attempt folder name; default: the last one")
    args = parser.parse_args()
    summarize(args.campaign, args.attempt)


if __name__ == "__main__":
    main()
