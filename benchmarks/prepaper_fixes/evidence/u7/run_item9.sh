#!/bin/bash
# Re-run the review probes behind the item-9 documentation (live code, numba on).
set -u
R=$(cd "$(dirname "$0")/../../../.." && pwd)
RS=$R/benchmarks/prepaper_fixes/evidence/u7/review_scripts
O=$R/outputs/benchmark_prepaper_fixes/rerun/u7/item9
mkdir -p $O
cd $R
PYTHONPATH=$R:$RS uv run --extra dev python $RS/rescue_attack.py > $O/rescue_attack.log 2>&1 &
PYTHONPATH=$R:$RS uv run --extra dev python $RS/r04_interr_calibration.py 60 > $O/r04_interr_calibration.log 2>&1 &
PYTHONPATH=$R:$RS uv run --extra dev python $RS/sb_err_calibration.py > $O/sb_err_calibration.log 2>&1 &
PYTHONPATH=$R:$RS uv run --extra dev python $RS/t04_ols_pooled_intens_err.py > $O/t04_ols_pooled_intens_err.log 2>&1 &
PYTHONPATH=$R:$RS uv run --extra dev python $RS/t04b_ols_pooled_intens_err_fixed.py > $O/t04b_ols_pooled_intens_err_fixed.log 2>&1 &
wait
