# Pre-paper fixes: comparison harness (unit H)

Two scripts compare the fits of two isoster checkouts on the same inputs. They compare the
1-D profiles and the rendered 2-D models. The 2-D models are judged against the noise-free
truth on mocks and against the image on real galaxies. The design is in
`docs/specs/2026-12-04-prepaper-fixes.md`.

## Commands

```bash
export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020   # read-only SGA-2020 cutouts
HARNESS=<this checkout>/benchmarks/prepaper_fixes

# 1. Fit with one checkout: run from that checkout's root, so its isoster is the one imported.
cd <isoster checkout>
uv run --extra dev python $HARNESS/run_fit_sets.py --out outputs/benchmark_prepaper_fixes/<label>
#    --sets sb_mock mb_mock_fixed   only some sets      --limit 4          first 4 cases per set
#    --mb-mock-seeds 4              fewer mock seeds    --save-models      also keep every 2-D model
#    --mb-config '{"band_noise_normalization": false}'   extra IsosterConfigMB settings for every
#                                   multi-band fit (recorded in meta.json; one setting per output folder)

# 2. Compare: prints the report and writes NEW_DIR/compare_with_<OLD_DIR name>.md
uv run --extra dev python $HARNESS/compare.py outputs/benchmark_prepaper_fixes/baseline_1_5_3 \
    outputs/benchmark_prepaper_fixes/<label>
```

The script prints the version and path of the isoster it imported. It warns when that isoster
is not inside the current folder. It refuses to add sets from a different isoster to an
existing output folder. `compare.py` exits with status 0 only when everything is identical.

The baseline for 1.5.3 is in `outputs/benchmark_prepaper_fixes/baseline_1_5_3/`. A
self-check with the unchanged code (`selfcheck_1_6_0_dev43/`) came out identical in every
set, so any later difference comes from the code under test and not from the harness.

## Fit sets

The wall times below are from the 1.5.3 baseline (16 worker processes, 20-core machine).
A full run takes about 1.5 minutes.

| set | content | cases | wall time |
|---|---|---|---|
| `sb_mock` | single-band Sersic mocks with known truth: 3 galaxies (n = 1, 4, and 1.5 with a planted b4) x 9 cases: clean, 12 masked stars, a quarter and a half of the image masked, centre 30 px from the edge (partial rings), variance map, integer image, default centre, start centre 3 px off | 27 | 2.3 s |
| `sb_sga` | 40 SGA-2020 galaxies, r band, mask and variance map (the cutouts used by `harmonic_gradient/sga_bare_fit.py`) | 40 | 4.8 s |
| `mb_sga_default` | the 96 SGA-2020 demo galaxies, g, r, z jointly, default settings | 96 | 13.9 s |
| `mb_sga_loose` | the same with `loose_validity=True` | 96 | 12.1 s |
| `mb_sga_perband` | the same with one copy of the mask per band | 96 | 10.4 s |
| `mb_mock` | the noisy mocks of `multiband_speed/mock_rings.py` (n = 1, 2, 4; eps 0.3, 0.6; 20 seeds) | 120 | 12.7 s |
| `mb_mock_loose` | the same with `MOCK_LOOSE=1` (third band, per-band masks, loose validity) | 120 | 23.1 s |
| `mb_mock_fixed` | centre, eps and PA fixed at the truth; g : r : z flux 1 : 0.01 : 100; `geometry_parameterized_solve` True and False | 4 | 2.4 s |

The SGA images, masks and start geometry are read exactly as the `sga_dr9` adapter of
`sga_isoster` reads them (checked equal, array by array, on sample galaxies). The
multi-band mocks are bit-identical to the ones `mock_rings.py` fits.

## Output (`DIR/<set>/`)

- `rings.csv`: every scalar column of every ring (one row per ring).
- `cases.csv`: one row per galaxy or mock: ring count, fit time, checksums of every input
  array, and the error message if the fit raised.
- `scores.csv`: the residual statistics of the 2-D model, one row per galaxy, band and region.
- `meta.json`, and `truth/` for the mocks (noise-free images, float32).

Every table records `isoster_version` and `isoster_file`. `DIR/meta.json` records the run.

## How the 2-D models are scored

The model is drawn with isoster's own renderer (`build_isoster_model`, log-linear radial
interpolation, harmonics above the renderer's default S/N cut). Multi-band fits are drawn
per band through the row lists used by the multi-band QA figure.

- **Residual**: model minus truth on mocks; model minus image on real galaxies. Only
  unmasked pixels are used.
- **Zones**: the round-2 residual zones of `sga_isoster` (`per_arm_metrics.py`). They use
  the elliptical radius r about a fixed reference ellipse: the truth on mocks, the SGA
  catalogue start on real galaxies.
  - inner: r < 0.5 R_ref;
  - mid: 0.5 to 1.5 R_ref;
  - outer: 1.5 R_ref to min(maxsma, 3 R_ref);
  - all: the three zones together.

  R_ref is the SGA D25 semi-major radius on real galaxies and 2 R_e on mocks. The zones do
  not depend on the fit, so both versions are scored on the same pixels.
- **Pixel subsets** (inside the outer limit):
  - `near_mask`: unmasked pixels within 4 px of a masked pixel;
  - `near_edge`: pixels within 4 px of the image border;
  - `centre`: pixels within 3 px of the reference centre;
  - `under_mask` (mocks only): the masked pixels themselves, where the truth is still known.

### What each statistic means

- `n`: the number of pixels in the region. `n_frac`: the number of those pixels used for the
  fractional residual.
- `med_abs_frac`: the typical fractional error of the model surface brightness. It is the
  median of |model - reference| / reference.
  - On mocks it uses every pixel, because the truth is positive everywhere.
  - On real galaxies it uses only pixels brighter than 3 sigma. Fainter pixels are mostly
    noise, and dividing by them is meaningless.
- `med_abs_sig`: the typical size of the residual in units of the pixel noise. It is the
  median of |residual| / sigma.
  - On a mock the reference has no noise, so 0 is a perfect model.
  - On a real galaxy the image's own noise is included. A perfect model of Gaussian noise
    scores about 0.67, and an imperfect model scores higher.
- `med_sig`: the signed median of residual / sigma. It shows a systematic bias: positive
  means the model is too bright.
- In `compare.py`, a galaxy is **better** (or **worse**) in a region when `med_abs_frac` or
  `med_abs_sig` falls (or rises) by more than 1 % of its old value (`--threshold`). The
  tables give the median of each statistic over galaxies, old and new.

## How the 1-D profiles are compared

Rings are matched by sma within each galaxy: an exact match first, otherwise the mutually
nearest ring within 1 % in sma. Every common column is compared exactly, with NaN counted
as equal to NaN. A changed value is also given in units of the old ring's own 1-sigma error
where one exists (`x_err`, `x_error`, `x_err_<band>`). The report also lists:

- the rings found in only one run, and the stop-code changes;
- the cases whose ring count changed;
- the largest changes, with their galaxy and sma;
- columns added or removed.

When nothing differs, the report says "identical". As a safety check, the report also
compares the input checksums. If they differ, the two runs did not fit the same data.
