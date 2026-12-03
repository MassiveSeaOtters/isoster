"""Multi-band stored harmonics against a known answer: two-band Sersic mocks with one planted harmonic.

Multi-band counterpart of ``benchmarks/harmonic_gradient/mock_truth.py``. Each mock has
two bands with one planted deviation (a3, b3, a4 or b4 = 0.02). Band ``r`` is band ``g``
times 0.5 (same shape, other flux units) or, in the "two radii" cases, a Sersic profile
with a smaller effective radius, so that the two bands have different gradients at every
ring. The reference is ``integrated_harmonic_truth`` of each band. For every judged ring
the script prints the stored harmonic of each band divided by its reference.

Acceptance, fixed before the first run (2026-12-02, the single-band limits): on noiseless
mocks the ratio is within 1 % of 1 on rings whose logarithmic slope ``-dlnI/dlna`` is
below 3, and within 2 % up to a slope of 5. Judged rings: stop code 0, semi-minor axis at
least 12 px, radial step at most 10 % of sma. A geometric step above 0.1 is reported only.

``shared`` mode stores raw amplitudes; they are normalized here as the plots do,
``-raw / (sma * grad_harmonic_<b>)``.

Usage::

    uv run python benchmarks/multiband_harmonics/mock_truth_mb.py            # noiseless grid
    uv run python benchmarks/multiband_harmonics/mock_truth_mb.py --noise    # plus 20 noisy seeds
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import isoster  # noqa: E402
from benchmarks.utils.sersic_model import (  # noqa: E402
    compute_bn,
    create_sersic_image_with_harmonics,
    integrated_harmonic_truth,
)
from isoster import numba_kernels  # noqa: E402
from isoster.multiband import IsosterConfigMB, fit_image_multiband  # noqa: E402

PLANTED_AMPLITUDE = 0.02
SHAPE = (801, 801)
EFFECTIVE_RADIUS = {"g": 40.0, "r": 40.0}
SECOND_BAND_RADIUS = 30.0
MINIMUM_SEMI_MINOR_AXIS = 12.0
MAXIMUM_RELATIVE_STEP = 0.1
POSITION_ANGLE = 0.5
BANDS = ("g", "r")
MODES = [(3, "sin"), (3, "cos"), (4, "sin"), (4, "cos")]


def fit_ratios(sersic_index, ellipticity, mode, overrides, two_radii=False, noise_sigma=0.0, seed=0):
    """Fit one two-band mock.

    Returns (rows, n_zeroed): one row (band index, logarithmic slope, stored / true) per
    judged ring and band, and the number of judged ring-bands stored as zero.
    """
    order, kind = mode
    radii = {"g": EFFECTIVE_RADIUS["g"], "r": SECOND_BAND_RADIUS if two_radii else EFFECTIVE_RADIUS["r"]}
    images, metas = [], {}
    for band in BANDS:
        image, metas[band] = create_sersic_image_with_harmonics(
            sersic_index, radii[band], 1000.0, ellipticity, POSITION_ANGLE, SHAPE, {mode: PLANTED_AMPLITUDE}
        )
        if band == "r":
            image = 0.5 * image
        if noise_sigma > 0:
            scale = 0.5 if band == "r" else 1.0
            image = image + np.random.default_rng([seed, BANDS.index(band)]).normal(0.0, noise_sigma * scale, SHAPE)
        images.append(image)
    config = IsosterConfigMB(
        bands=list(BANDS),
        reference_band="g",
        x0=SHAPE[1] / 2.0,
        y0=SHAPE[0] / 2.0,
        eps=ellipticity,
        pa=POSITION_ANGLE,
        sma0=20.0,
        minsma=3.0,
        maxsma=300.0,
        use_eccentric_anomaly=False,
        debug=True,
        **overrides,
    )
    result = fit_image_multiband(images, config=config)
    stored_key = ("a" if kind == "sin" else "b") + str(order)
    truth_key = "a_bender" if kind == "sin" else "b_bender"
    rows, n_zeroed = [], 0
    for iso in result["isophotes"]:
        sma = iso["sma"]
        relative_step = config.astep / sma if config.linear_growth else config.astep
        if iso["stop_code"] != 0 or sma * (1.0 - ellipticity) < MINIMUM_SEMI_MINOR_AXIS:
            continue
        if config.linear_growth and relative_step > MAXIMUM_RELATIVE_STEP:
            continue
        for band_index, band in enumerate(BANDS):
            stored = iso[f"{stored_key}_{band}"]
            if stored == 0.0:
                n_zeroed += 1
                continue
            if result["harmonics_shared"]:
                stored = -stored / (sma * iso[f"grad_harmonic_{band}"])
            truth = integrated_harmonic_truth(metas[band], sma, [order])[order][truth_key]
            slope = compute_bn(sersic_index) / sersic_index * (sma / radii[band]) ** (1.0 / sersic_index)
            rows.append((band_index, slope, stored / truth))
    return np.array(rows).reshape(-1, 3), n_zeroed


def worst_deviation(rows, slope_low, slope_high):
    selected = rows[(rows[:, 1] >= slope_low) & (rows[:, 1] < slope_high)]
    return (float(np.max(np.abs(selected[:, 2] - 1.0))), len(selected)) if len(selected) else (np.nan, 0)


def noiseless_grid():
    settings = [
        ("default", {}, False),
        ("astep=0.05", {"astep": 0.05}, False),
        ("astep=0.2", {"astep": 0.2}, False),
        ("linear, 2 px", {"linear_growth": True, "astep": 2.0}, False),
        ("two radii", {}, True),
        ("shared", {"multiband_higher_harmonics": "shared"}, False),
        ("shared, two radii", {"multiband_higher_harmonics": "shared"}, True),
        ("lazy gradient off", {"use_lazy_gradient": False}, False),
    ]
    print("Noiseless: largest |stored / true - 1| over the judged rings and both bands of each mock")
    print(
        f"{'n':>2} {'eps':>4} {'mode':>5} {'setting':>18}   {'slope < 3':>9} {'rings':>5}   "
        f"{'slope 3-5':>9} {'rings':>5}   {'slope > 5':>9} {'rings':>5}   {'zeroed':>6}"
    )
    failures = total_zeroed = 0
    for sersic_index in (1, 2, 4):
        for ellipticity in (0.3, 0.6):
            for mode in MODES:
                for label, overrides, two_radii in settings:
                    # The variants run on one planted mode per profile; the default runs on all four.
                    if label != "default" and mode != (4, "cos"):
                        continue
                    rows, n_zeroed = fit_ratios(sersic_index, ellipticity, mode, overrides, two_radii)
                    total_zeroed += n_zeroed
                    low, n_low = worst_deviation(rows, 0.0, 3.0)
                    mid, n_mid = worst_deviation(rows, 3.0, 5.0)
                    high, n_high = worst_deviation(rows, 5.0, np.inf)
                    judged = overrides.get("astep", 0.1) <= 0.1 or overrides.get("linear_growth", False)
                    failed = judged and ((n_low and low > 0.01) or (n_mid and mid > 0.02))
                    failures += bool(failed)
                    print(
                        f"{sersic_index:>2} {ellipticity:>4} {mode[1] + str(mode[0]):>5} {label:>18}   "
                        f"{low:9.4f} {n_low:5d}   {mid:9.4f} {n_mid:5d}   {high:9.4f} {n_high:5d}   {n_zeroed:6d}"
                        + ("   <-- outside acceptance" if failed else "")
                    )
    print(f"\nmocks outside the acceptance: {failures}")
    print(f"judged ring-bands stored without harmonics (noiseless grid): {total_zeroed}")
    return failures


def noisy_series(n_seeds=20, noise_sigma=20.0):
    """Median and scatter of stored b4 / true over noise realizations (band g: sigma = I_e / 50 per pixel)."""
    print(
        f"\nNoisy (sigma = {noise_sigma} in g, half that in r, I_e = 1000 and 500, {n_seeds} seeds): "
        "stored b4 / true, median (half the 16-84 range), per slope interval and band"
    )
    for sersic_index in (1, 2, 4):
        for ellipticity in (0.3, 0.6):
            stack, zeroed = [], 0
            for seed in range(n_seeds):
                rows, n_zeroed = fit_ratios(
                    sersic_index, ellipticity, (4, "cos"), {}, noise_sigma=noise_sigma, seed=seed
                )
                stack.append(rows)
                zeroed += n_zeroed
            rows = np.concatenate(stack)
            for low, high in ((0, 3), (3, 5), (5, 99)):
                parts = []
                for band_index, band in enumerate(BANDS):
                    values = rows[(rows[:, 0] == band_index) & (rows[:, 1] >= low) & (rows[:, 1] < high), 2]
                    if len(values) < 10:
                        parts.append(f"{band}: too few rings")
                        continue
                    half_range = (np.percentile(values, 84) - np.percentile(values, 16)) / 2
                    parts.append(f"{band}: {np.median(values):6.3f} ({half_range:5.3f}) n={len(values):4d}")
                print(f"  n={sersic_index} eps={ellipticity} slope {low}-{high}:  " + "   ".join(parts))
            print(f"  n={sersic_index} eps={ellipticity}: judged ring-bands stored as zero: {zeroed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--noise", action="store_true", help="also run the noisy series")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    print(f"isoster {isoster.__version__} at {isoster.__file__}; numba available: {numba_kernels.NUMBA_AVAILABLE}")
    n_failures = noiseless_grid()
    if arguments.noise:
        noisy_series()
    sys.exit(1 if n_failures else 0)
