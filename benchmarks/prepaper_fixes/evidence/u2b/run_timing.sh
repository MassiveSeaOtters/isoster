#!/bin/bash
# Alternating timing of three frozen checkouts: pre-U2 (ac94373), U2 (a3181f0), U2b.
# Usage: run_timing.sh ROUNDS PRE_U2_DIR U2_DIR U2B_DIR
# Prints the 57-ring fit (timing.py, run from each checkout) and, from ../sga_isoster,
# the 40-galaxy SGA timing (default settings) and step times (default and loose validity).
set -u
ROUNDS=$1; shift
CHECKOUTS=("$@")
ISOSTER=$(cd "$(dirname "$0")/../../../.." && pwd)
SGA=${SGA_ISOSTER_REPO:?set SGA_ISOSTER_REPO to the sga_isoster checkout}
export SGA_ISOSTER_ROOT=${SGA_ISOSTER_ROOT:-/Volumes/galaxy/isophote/sga2020}
for round in $(seq 1 "$ROUNDS"); do
  for checkout in "${CHECKOUTS[@]}"; do
    echo "=== round $round: 57-ring fit, $checkout"
    (cd "$checkout" && uv run --project "$ISOSTER" --extra dev python "$ISOSTER/benchmarks/prepaper_fixes/evidence/u2b/timing.py")
  done
  for checkout in "${CHECKOUTS[@]}"; do
    echo "=== round $round: SGA joint vs separate, $checkout"
    (cd "$SGA" && PYTHONPATH=scripts uv run --with-editable "$checkout" --with numba python \
      "$ISOSTER/benchmarks/multiband_harmonics/timing_joint_vs_separate.py" 40 g,r)
  done
  for setting in "" "loose_validity=True"; do
    for checkout in "${CHECKOUTS[@]}"; do
      echo "=== round $round: SGA step times ${setting:-default}, $checkout"
      (cd "$SGA" && PYTHONPATH=scripts uv run --with-editable "$checkout" --with numba python \
        "$ISOSTER/benchmarks/multiband_speed/step_times.py" 40 g,r $setting)
    done
  done
done
