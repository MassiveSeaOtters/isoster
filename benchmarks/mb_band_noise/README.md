# Multi-band fits independent of each band's flux units (1.7.0): evidence

Scripts behind `band_noise_normalization` (design: `docs/specs/2026-12-05-mb-band-noise-weights.md`;
user documentation: `docs/10-multiband.md`, section "Fits independent of each band's flux units").
Every output goes to `outputs/benchmark_mb_band_noise/`; the `spacing1_*` files there are
the same runs with the first estimator (second differences of neighbouring pixels),
before the switch to pixels two apart (user decision, 2026-12-05). Run from the checkout under test;
each script prints the version and path of the isoster it imported.

```bash
export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020   # read-only SGA-2020 cutouts
OUT=outputs/benchmark_mb_band_noise
mkdir -p $OUT

# 1. Does the geometry move when one band's flux unit changes? (switch off = 1.6.0, then on)
uv run --extra dev python benchmarks/mb_band_noise/rescale_mocks.py | tee $OUT/rescale_mocks.log

# 2. Geometry against the truth, before and after, with and without maps (960 fits, ~1 min on 16 cores)
uv run --extra dev python benchmarks/mb_band_noise/accuracy_mocks.py $OUT/accuracy.csv
uv run --extra dev python benchmarks/mb_band_noise/summarise_accuracy.py $OUT/accuracy.csv | tee $OUT/accuracy_summary.txt

# 3. Accuracy and cost of the noise estimate (mocks, 8 SGA-2020 galaxies, 256^2 to 4000^2 px)
uv run --extra dev python benchmarks/mb_band_noise/noise_estimate.py 8 | tee $OUT/noise_estimate.log

# 3b. Blank areas filled with zeros or a constant (review fix): the estimate with every stencil kept,
#     live (blank runs left out) and with the area masked; integer images; SGA cutouts with zero pixels
uv run --extra dev python benchmarks/mb_band_noise/blank_runs.py | tee $OUT/blank_runs.log

# 4. Harness (benchmarks/prepaper_fixes): switch off against a frozen copy of 1.6.0, then the default
H=benchmarks/prepaper_fixes
MB_SETS="mb_sga_default mb_sga_loose mb_sga_perband mb_mock mb_mock_loose mb_mock_fixed"
(cd <frozen copy of 1ccde25> && uv run --extra dev python <this checkout>/$H/run_fit_sets.py \
    --out <this checkout>/outputs/benchmark_prepaper_fixes/frozen_1ccde25 --sets $MB_SETS)
uv run --extra dev python $H/run_fit_sets.py --out outputs/benchmark_prepaper_fixes/band_noise_off \
    --sets $MB_SETS --mb-config '{"band_noise_normalization": false}'
uv run --extra dev python $H/compare.py outputs/benchmark_prepaper_fixes/frozen_1ccde25 \
    outputs/benchmark_prepaper_fixes/band_noise_off            # identical in 1.7.0; rounding differences since 1.8.0
uv run --extra dev python $H/run_fit_sets.py --out outputs/benchmark_prepaper_fixes/after_band_noise
uv run --extra dev python $H/compare.py outputs/benchmark_prepaper_fixes/after_u7_taxicab \
    outputs/benchmark_prepaper_fixes/after_band_noise | tee $OUT/compare_after_band_noise.log
uv run --extra dev python benchmarks/mb_band_noise/mock_truth_1d.py \
    outputs/benchmark_prepaper_fixes/after_u7_taxicab outputs/benchmark_prepaper_fixes/after_band_noise \
    | tee $OUT/mock_truth_1d.log

# 5. Timing: alternate two frozen copies (git archive, distinct dev versions), five rounds
#    (zsh: the loop variable is one word, no splitting needed)
for round in 1 2 3 4 5; do
  for copy in <frozen 1ccde25> <frozen branch head>; do
    (cd $copy && uv run --extra dev python <this checkout>/benchmarks/mb_band_noise/timing.py 40) \
      >> $OUT/timing_$(basename $copy).log
  done
done
uv run --extra dev python benchmarks/mb_band_noise/summarise_timing.py $OUT/timing_*.log | tee $OUT/timing_summary.txt
uv run --extra dev python benchmarks/mb_band_noise/overhead.py | tee $OUT/overhead.log   # the normalization alone
```

| script | what it prints |
|---|---|
| `rescale_mocks.py` | worst change of eps and centre, and rings whose iteration count or stop code changed, when band r is multiplied by 0.5, 2 or 10 (five mocks; maps on/off; `nclip` 0/1); `EXTRA_CONFIG` adds settings |
| `accuracy_mocks.py`, `summarise_accuracy.py` | eps, PA and centre error against the truth on eight two-band scenarios, 30 noise draws, switch off/on, maps off/on |
| `noise_estimate.py` | the grid estimate against the whole-image value and the injected noise (mocks), against the map on 8 SGA-2020 galaxies plus three northern ones (with each galaxy's declination), the image-to-map ratio at second-difference spacings 1, 2, 3, 4 and 6, and the cost |
| `blank_runs.py` | a noise-2 band with 0-54.5 % of its columns zero-filled (estimate with every stencil kept, live, and with the strip masked); how often dropping identical triplets or runs of five changes the estimate of integer images (noise 0.5-6 counts); SGA-2020 cutouts with at least 1 % exactly-zero pixels. The re-run of `noise_estimate.py` after this fix is `noise_estimate_blank_runs.log`: only PGC3080469 changed (0.6 % zero pixels in r) |
| `mock_truth_1d.py` | 1-D geometry error against the truth for two harness runs on `mb_mock` and `mb_mock_loose` |
| `overhead.py` | the cost of the normalization alone on the 2001 x 2001 px mock (switch on, raw input, against switch off, pre-divided input; same geometry) |
| `timing.py`, `summarise_timing.py` | wall time of default two-band fits: the 57-ring mock, 40 SGA-2020 galaxies with and without maps, a 2001 x 2001 px mock |
