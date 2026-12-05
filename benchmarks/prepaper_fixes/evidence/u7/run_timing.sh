#!/bin/bash
# Alternating timing of frozen checkouts for U7. Usage: run_timing.sh ROUNDS DIR1 DIR2 ...
set -u
ROUNDS=$1; shift
ISOSTER=$(cd "$(dirname "$0")/../../../.." && pwd)
export SGA_ISOSTER_ROOT=${SGA_ISOSTER_ROOT:-/Volumes/galaxy/isophote/sga2020}
for round in $(seq 1 "$ROUNDS"); do
  for checkout in "$@"; do
    echo "=== round $round: $checkout"
    (cd "$checkout" && uv run --project "$ISOSTER" --extra dev python "$ISOSTER/benchmarks/prepaper_fixes/evidence/u7/timing.py")
  done
done
