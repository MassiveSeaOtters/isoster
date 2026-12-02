"""Stored harmonics against a known answer: Sersic mocks with one planted harmonic.

Each mock is a Sersic image whose isophotes carry one planted deviation (a3, b3, a4 or
b4 = 0.02). The reference is ``integrated_harmonic_truth``: the raw amplitude and the
true radial derivative, both from the analytic profile. For every converged ring the
script prints the stored harmonic divided by that reference.

Acceptance, fixed before the first run (2026-12-02): on noiseless mocks the ratio is
within 1 % of 1 on rings whose logarithmic slope ``-dlnI/dlna`` is below 3, and within
2 % up to a slope of 5.

Which rings are judged was changed once, after the first run, and the thresholds were
not. The first run left out rings with sma < 8 px. At ellipticity 0.6 that keeps rings
whose minor axis is 3 to 6 px, where the cubic read cannot follow the cusp of the
profile: the raw amplitude is then off by up to 27 % at fixed, planted geometry, with
the old and the new gradient alike. Rings are now judged when the semi-minor axis is at
least 12 px and the radial step is at most 10 % of sma (a linear step of 2 px is a 25 %
step at 8 px; no difference formula is accurate there).

Each line also gives the value isoster 1.3.0 stored, rebuilt from the two debug
gradients as ``stored * grad_harmonic / grad``.

The harmonics are planted in polar angle, so the fits use ``use_eccentric_anomaly=False``.

Usage::

    uv run python benchmarks/harmonic_gradient/mock_truth.py            # noiseless grid
    uv run python benchmarks/harmonic_gradient/mock_truth.py --noise    # plus 30 noisy seeds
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
from isoster.config import IsosterConfig  # noqa: E402

PLANTED_AMPLITUDE = 0.02
SHAPE = (801, 801)
EFFECTIVE_RADIUS = 40.0
MINIMUM_SEMI_MINOR_AXIS = 12.0
MAXIMUM_RELATIVE_STEP = 0.1
POSITION_ANGLE = 0.5
ZEROED_RINGS = []  # judged rings whose harmonic was stored as zero (not measured)
MODES = [(3, "sin"), (3, "cos"), (4, "sin"), (4, "cos")]


def fit_ratios(sersic_index, ellipticity, mode, config_overrides, noise_sigma=0.0, seed=0):
    """Fit one mock; return (sma, logarithmic slope, stored / true, 1.3.0 value / true) per judged ring."""
    order, kind = mode
    image, meta = create_sersic_image_with_harmonics(
        sersic_index, EFFECTIVE_RADIUS, 1000.0, ellipticity, POSITION_ANGLE, SHAPE, {mode: PLANTED_AMPLITUDE}
    )
    if noise_sigma > 0:
        image = image + np.random.default_rng(seed).normal(0.0, noise_sigma, image.shape)
    config = IsosterConfig(
        x0=SHAPE[1] / 2.0,
        y0=SHAPE[0] / 2.0,
        eps=ellipticity,
        pa=POSITION_ANGLE,
        sma0=20.0,
        minsma=3.0,
        maxsma=300.0,
        use_eccentric_anomaly=False,
        debug=True,
        **config_overrides,
    )
    stored_key = ("a" if kind == "sin" else "b") + str(order)
    truth_key = "a_bender" if kind == "sin" else "b_bender"
    rows = []
    for iso in isoster.fit_image(image, config=config)["isophotes"]:
        sma = iso["sma"]
        relative_step = config.astep / sma if config.linear_growth else config.astep
        resolved = sma * (1.0 - ellipticity) >= MINIMUM_SEMI_MINOR_AXIS
        # The step limit applies to linear growth only; a geometric astep above 0.1 is a reported case.
        if iso["stop_code"] != 0 or not resolved:
            continue
        if iso[stored_key] == 0.0:
            # A converged, resolved ring without harmonics would hide a failure if skipped silently.
            ZEROED_RINGS.append((sersic_index, ellipticity, mode, sma))
            continue
        if config.linear_growth and relative_step > MAXIMUM_RELATIVE_STEP:
            continue
        truth = integrated_harmonic_truth(meta, sma, [order])[order][truth_key]
        log_slope = compute_bn(sersic_index) / sersic_index * (sma / EFFECTIVE_RADIUS) ** (1.0 / sersic_index)
        previous_release = iso[stored_key] * iso["grad_harmonic"] / iso["grad"]
        rows.append((sma, log_slope, iso[stored_key] / truth, previous_release / truth))
    return np.array(rows)


def worst_deviation(rows, slope_low, slope_high):
    """Largest |ratio - 1| in a slope interval (this code, 1.3.0), and the number of rings."""
    selected = rows[(rows[:, 1] >= slope_low) & (rows[:, 1] < slope_high)]
    if len(selected) == 0:
        return np.nan, np.nan, 0
    return float(np.max(np.abs(selected[:, 2] - 1.0))), float(np.max(np.abs(selected[:, 3] - 1.0))), len(selected)


def noiseless_grid():
    step_settings = [
        ("astep=0.1", {}),
        ("astep=0.05", {"astep": 0.05}),
        ("astep=0.2", {"astep": 0.2}),
        ("linear, 2 px", {"linear_growth": True, "astep": 2.0}),
        ("in-loop ISOFIT", {"simultaneous_harmonics": True}),
        ("lazy gradient off", {"use_lazy_gradient": False}),
    ]
    print("Noiseless: largest |stored / true - 1| over the judged rings of each mock; (1.3.0 in brackets)")
    print(
        f"{'n':>2} {'eps':>4} {'mode':>7} {'setting':>18}   "
        f"{'slope < 3':>17} {'rings':>5}   {'slope 3-5':>17} {'rings':>5}   {'slope > 5':>17} {'rings':>5}"
    )
    failures = 0
    for sersic_index in (1, 2, 4):
        for ellipticity in (0.3, 0.6):
            for mode in MODES:
                for label, overrides in step_settings:
                    # The step-size and solver variants are run on one mode per profile; the
                    # default setting is run on all four.
                    if label != "astep=0.1" and mode != (4, "cos"):
                        continue
                    rows = fit_ratios(sersic_index, ellipticity, mode, overrides)
                    low, low_old, n_low = worst_deviation(rows, 0.0, 3.0)
                    mid, mid_old, n_mid = worst_deviation(rows, 3.0, 5.0)
                    high, high_old, n_high = worst_deviation(rows, 5.0, np.inf)
                    # The 1 % / 2 % acceptance is defined for astep <= 0.1; a larger step is reported only.
                    judged = overrides.get("astep", 0.1) <= 0.1 or overrides.get("linear_growth", False)
                    failed = judged and ((n_low and low > 0.01) or (n_mid and mid > 0.02))
                    failures += bool(failed)
                    print(
                        f"{sersic_index:>2} {ellipticity:>4} {mode[1] + str(mode[0]):>7} {label:>18}   "
                        f"{low:8.4f} ({low_old:6.4f}) {n_low:5d}   {mid:8.4f} ({mid_old:6.4f}) {n_mid:5d}   "
                        f"{high:8.4f} ({high_old:6.4f}) {n_high:5d}" + ("   <-- outside acceptance" if failed else "")
                    )
    print(f"\nmocks outside the acceptance: {failures}")
    print(f"converged, resolved rings stored without harmonics (noiseless grid): {len(ZEROED_RINGS)}")
    return failures


def noisy_series(n_seeds=30, noise_sigma=20.0):
    """Median and scatter of stored / true over noise realizations (sigma = I_e / 50 per pixel)."""
    print(
        f"\nNoisy (sigma = {noise_sigma}, I_e = 1000, {n_seeds} seeds): median (half the 16-84 range) of stored b4 / true"
    )
    for sersic_index in (1, 4):
        stack = {}
        for seed in range(n_seeds):
            for sma, _, ratio, _ in fit_ratios(sersic_index, 0.3, (4, "cos"), {}, noise_sigma=noise_sigma, seed=seed):
                stack.setdefault(round(sma, 2), []).append(ratio)
        print(f"  Sersic n = {sersic_index}")
        for sma in sorted(stack)[::4]:
            values = np.array(stack[sma])
            if len(values) < n_seeds * 2 // 3:
                continue
            half_range = (np.percentile(values, 84) - np.percentile(values, 16)) / 2
            print(
                f"    sma {sma:6.1f} ({sma / EFFECTIVE_RADIUS:4.2f} R_e)  seeds {len(values):2d}  "
                f"{np.median(values):6.3f} ({half_range:5.3f})"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--noise", action="store_true", help="also run the noisy series")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    print(f"isoster {isoster.__version__}")
    n_failures = noiseless_grid()
    if arguments.noise:
        noisy_series()
    sys.exit(1 if n_failures else 0)
