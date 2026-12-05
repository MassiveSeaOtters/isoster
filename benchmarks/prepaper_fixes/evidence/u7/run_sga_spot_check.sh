#!/bin/bash
# SGA-2020 cubic spot check (data residual near and away from masks) on b0d815f and on the live tree.
set -u
R=$(cd "$(dirname "$0")/../../../.." && pwd)
BASE=${1:?usage: run_sga_spot_check.sh BASE_CHECKOUT (a copy of commit b0d815f)}
O=$R/outputs/benchmark_prepaper_fixes/rerun/u7/sga_spot_check
mkdir -p $O
run() {
  cd "$1" && PYTHONPATH="$1" uv run --project $R --extra dev python -c "import isoster; print(isoster.__file__)" > $O/$2.log 2>&1
  cd "$1" && PYTHONPATH="$1" uv run --project $R --extra dev python benchmarks/sga2020/cubic_spot_check.py --repeats 1 --output $O/$2 >> $O/$2.log 2>&1
}
run $R live &
run "$BASE" b0d815f &
wait
