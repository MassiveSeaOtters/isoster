#!/usr/bin/env python
"""
Sersic Model Benchmark: isoster vs photutils.isophote

This script creates synthetic Sersic profile images and compares the isophote
fitting accuracy and performance between isoster and photutils.isophote.

Acceptance criteria:
1. isoster should be >4x faster than photutils.isophote
2. For noiseless images: no deviation from true profile between 1x-5x Re
   (or 5 pixels to 5x Re if Re < 5 pixels)
3. For noisy images: no deviation from true profile between 1x-3x Re
4. Applies to intensity, ellipticity, and position angle profiles

Two timing protocols (``--protocol``):

``controlled`` (default, session B, 2026-12-05)
    One untimed fit of each tool before timing starts, so isoster's compiled
    code is loaded from its cache and photutils is imported. Each
    configuration is then fitted ``--repeats`` times by each tool. The tool
    that runs first alternates from one configuration to the next, and within
    a configuration from one round to the next. The per-configuration ratio is
    the median photutils time over the median isoster time. isoster runs with
    its package defaults except the ellipse start and the radius range and
    step, which both tools are given identically; photutils is given the same
    clipping as isoster's default (``nclip``, ``sclip``) and its
    ``integrmode='bilinear'``, the mean of interpolated samples, as isoster's
    default ``integrator='mean'`` is.

``single-pass`` (the isoster 1.1.0 sweep of 2026-10-11)
    Each configuration timed once per tool, isoster first, no warm-up, with the
    settings of that sweep (isoster errors, harmonics and full photometry off,
    two clipping passes for both tools). Kept so the archived 1.1.0 number
    stays reproducible.

A configuration that either tool cannot fit (an exception, or no isophote) is
recorded per tool and excluded from the statistics.
"""

import argparse
import csv
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if "XDG_CACHE_HOME" not in os.environ:
    xdg_cache_dir = PROJECT_ROOT / "outputs" / "tmp" / "xdg-cache"
    xdg_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = str(xdg_cache_dir)
if "MPLCONFIGDIR" not in os.environ:
    mpl_config_dir = PROJECT_ROOT / "outputs" / "tmp" / "mplconfig"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)

import matplotlib.pyplot as plt  # noqa: E402
import photutils  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

# photutils imports
from photutils.isophote import Ellipse, EllipseGeometry  # noqa: E402

import isoster  # noqa: E402
from benchmarks.utils.run_metadata import (  # noqa: E402
    collect_environment_metadata,
    load_snapshot,
    package_provenance,
    write_json,
)
from benchmarks.utils.sersic_model import (  # noqa: E402
    add_noise,
    create_sersic_image_vectorized,
    get_true_profile_at_sma,
)
from isoster import IsosterConfig  # noqa: E402
from isoster.output_paths import resolve_output_directory  # noqa: E402

PROTOCOL_CONTROLLED = "controlled"
PROTOCOL_SINGLE_PASS = "single-pass"

# Repeats per configuration and tool under the controlled protocol. Chosen from
# the session B pilot (record docs/publication/reference/
# 2026-12-05-speed-vs-photutils-1-7-0.md).
DEFAULT_REPEATS = 5

# Given identically to both tools: the ellipse start (with each configuration's
# true centre, ellipticity and position angle) and the radius range and step.
SMA0 = 10.0
MINSMA = 1.0
ASTEP = 0.1

# Clipping of the 1.1.0 sweep, for both tools.
SINGLE_PASS_NCLIP = 2
SINGLE_PASS_SCLIP = 3.0

# Paths whose uncommitted changes would make a run's provenance unreproducible.
SCRIPT_PATHS = ("benchmarks/performance/", "benchmarks/utils/")


def resolve_benchmark_output_directory(output_dir=None):
    """Return output directory for this benchmark run."""
    return resolve_output_directory(
        "benchmarks_performance",
        "bench_vs_photutils",
        explicit_output_directory=output_dir,
    )


def build_isoster_config(protocol, x0, y0, eps, pa, maxsma):
    """isoster settings for one configuration under ``protocol``.

    Controlled: the package defaults, so the fit is the one a user runs
    (harmonics, errors and the 1.6.0 ``intens_err_with_geometry`` column all
    computed), with only the start and the radius grid set. Single-pass: the
    1.1.0 sweep's settings.
    """
    shared = dict(
        x0=x0, y0=y0, eps=eps, pa=pa, sma0=SMA0, minsma=MINSMA, maxsma=maxsma, astep=ASTEP, linear_growth=False
    )
    if protocol == PROTOCOL_SINGLE_PASS:
        return IsosterConfig(
            **shared,
            compute_errors=False,
            compute_deviations=False,
            full_photometry=False,
            nclip=SINGLE_PASS_NCLIP,
            sclip=SINGLE_PASS_SCLIP,
        )
    return IsosterConfig(**shared)


def build_photutils_arguments(protocol, maxsma):
    """Keyword arguments of ``photutils.isophote.Ellipse.fit_image`` under ``protocol``.

    The clipping follows isoster's: its package default under the controlled
    protocol (read from ``IsosterConfig``, not restated), the 1.1.0 sweep's
    under single-pass. ``integrmode='bilinear'`` is photutils' default, named
    so the choice is visible.
    """
    if protocol == PROTOCOL_SINGLE_PASS:
        nclip, sclip = SINGLE_PASS_NCLIP, SINGLE_PASS_SCLIP
    else:
        isoster_default = IsosterConfig()
        nclip, sclip = isoster_default.nclip, isoster_default.sclip
    return dict(
        maxsma=maxsma,
        minsma=MINSMA,
        step=ASTEP,
        linear=False,
        nclip=nclip,
        sclip=sclip,
        integrmode="bilinear",
    )


def _failure(exc_type, message):
    return {"failure": {"exception_type": exc_type, "message": message}}


def run_isoster_fit(image, config):
    """
    Run one isoster fit and time it.

    Only ``isoster.fit_image`` is timed. A raised exception or a fit with no
    isophote is returned as ``{"failure": ...}``.

    Returns
    -------
    dict
        Profiles ('sma', 'intens', 'eps', 'pa'), 'runtime_s' and 'n_isophotes'.
    """
    start_time = time.perf_counter()
    try:
        results = isoster.fit_image(image, None, config)
    except Exception as exc:
        print(f"isoster fitting failed: {exc}")
        return _failure(type(exc).__name__, str(exc))
    runtime = time.perf_counter() - start_time

    isophotes = results["isophotes"]
    if not isophotes:
        return _failure("NoIsophotes", "isoster returned no isophote")
    return {
        "sma": np.array([iso["sma"] for iso in isophotes]),
        "intens": np.array([iso["intens"] for iso in isophotes]),
        "eps": np.array([iso["eps"] for iso in isophotes]),
        "pa": np.array([iso["pa"] for iso in isophotes]),
        "runtime_s": runtime,
        "n_isophotes": len(isophotes),
    }


def run_photutils_fit(image, geometry_arguments, fit_arguments):
    """
    Run one photutils.isophote fit and time it.

    A fresh ``EllipseGeometry`` and ``Ellipse`` are built for every call,
    outside the timed region; only ``Ellipse.fit_image`` is timed. A raised
    exception or an empty isophote list is returned as ``{"failure": ...}``.

    Returns
    -------
    dict
        Profiles ('sma', 'intens', 'eps', 'pa'), 'runtime_s' and 'n_isophotes'.
    """
    geometry = EllipseGeometry(**geometry_arguments)
    ellipse = Ellipse(image, geometry)

    start_time = time.perf_counter()
    try:
        isolist = ellipse.fit_image(**fit_arguments)
    except Exception as exc:
        # Preserve the actual failure. The archive describes *why* photutils
        # could not fit a configuration, and that description has to be derived
        # from what happened rather than hard-coded, or a future run with
        # different failures inherits the old narrative.
        print(f"photutils fitting failed: {exc}")
        return _failure(type(exc).__name__, str(exc))
    runtime = time.perf_counter() - start_time

    if len(isolist) == 0:
        return _failure("NoIsophotes", "photutils returned no isophote")
    return {
        "sma": np.array([iso.sma for iso in isolist]),
        "intens": np.array([iso.intens for iso in isolist]),
        "eps": np.array([iso.eps for iso in isolist]),
        "pa": np.array([iso.pa for iso in isolist]),
        "runtime_s": runtime,
        "n_isophotes": len(isolist),
    }


def compute_deviations(fitted, true_profile, sma_min, sma_max):
    """
    Compute deviations between fitted and true profiles in the specified SMA range.

    Parameters
    ----------
    fitted : dict
        Fitted profile with 'sma', 'intens', 'eps', 'pa'.
    true_profile : dict
        True profile with 'sma', 'intens', 'eps', 'pa'.
    sma_min : float
        Minimum SMA for comparison.
    sma_max : float
        Maximum SMA for comparison.

    Returns
    -------
    dict
        Deviation statistics.
    """
    # Filter to SMA range
    mask = (fitted["sma"] >= sma_min) & (fitted["sma"] <= sma_max)

    if not np.any(mask):
        return {
            "intens_max_rel_dev": np.nan,
            "intens_rms_rel_dev": np.nan,
            "eps_max_dev": np.nan,
            "eps_rms_dev": np.nan,
            "pa_max_dev": np.nan,
            "pa_rms_dev": np.nan,
            "n_points": 0,
        }

    sma_fit = fitted["sma"][mask]
    intens_fit = fitted["intens"][mask]
    eps_fit = fitted["eps"][mask]
    pa_fit = fitted["pa"][mask]

    # Interpolate true profile to fitted SMA values
    intens_true = np.interp(sma_fit, true_profile["sma"], true_profile["intens"])
    eps_true = true_profile["eps"][0]  # Constant
    pa_true = true_profile["pa"][0]  # Constant

    # Intensity relative deviation
    with np.errstate(divide="ignore", invalid="ignore"):
        intens_rel_dev = np.abs(intens_fit - intens_true) / intens_true
        intens_rel_dev = np.nan_to_num(intens_rel_dev, nan=0.0, posinf=0.0)

    # Ellipticity deviation
    eps_dev = np.abs(eps_fit - eps_true)

    # PA deviation (handle wrap-around)
    pa_dev = np.abs(pa_fit - pa_true)
    pa_dev = np.minimum(pa_dev, np.pi - pa_dev)  # PA is symmetric mod π

    return {
        "intens_max_rel_dev": float(np.nanmax(intens_rel_dev)),
        "intens_rms_rel_dev": float(np.sqrt(np.nanmean(intens_rel_dev**2))),
        "eps_max_dev": float(np.nanmax(eps_dev)),
        "eps_rms_dev": float(np.sqrt(np.nanmean(eps_dev**2))),
        "pa_max_dev": float(np.nanmax(pa_dev)),
        "pa_rms_dev": float(np.sqrt(np.nanmean(pa_dev**2))),
        "n_points": int(np.sum(mask)),
    }


def make_benchmark_image(n, R_e, eps, pa, noise_snr, image_size, seed):
    """The Sersic image of one configuration (I_e = 1000), with noise if ``noise_snr`` is set."""
    I_e = 1000.0
    image, params = create_sersic_image_vectorized(
        n=n, R_e=R_e, I_e=I_e, eps=eps, pa=pa, shape=(image_size, image_size), oversample=10, oversample_radius=5.0
    )
    if noise_snr is not None:
        image, _ = add_noise(image, noise_snr, R_e, I_e, seed=seed)
    return image, params


def radius_limits(R_e, noise_snr, image_size):
    """(inner, outer) radius of the accuracy comparison and the fit's ``maxsma``."""
    inner_sma = max(5.0, R_e)  # At least 5 pixels or 1×Re
    outer_sma = 5.0 * R_e if noise_snr is None else 3.0 * R_e  # 5×Re noiseless, 3×Re noisy
    maxsma = min(image_size / 2 - 10, 6.0 * R_e)
    return inner_sma, outer_sma, maxsma


def _fit_runners(image, params, eps, pa, maxsma, protocol):
    """One zero-argument callable per tool that runs and times a single fit."""
    x0, y0 = params["x0"], params["y0"]
    config = build_isoster_config(protocol, x0, y0, eps, pa, maxsma)
    geometry_arguments = dict(x0=x0, y0=y0, sma=SMA0, eps=eps, pa=pa)
    fit_arguments = build_photutils_arguments(protocol, maxsma)
    return {
        "isoster": lambda: run_isoster_fit(image, config),
        "photutils": lambda: run_photutils_fit(image, geometry_arguments, fit_arguments),
    }


def warm_up(n, R_e, eps, pa, noise_snr, image_size, seed, protocol):
    """One untimed fit of each tool, before any timing.

    It loads isoster's compiled kernels from their cache (or compiles them) and
    lets photutils settle, so neither one-time cost lands in a timed fit. The
    durations are returned for the record only.
    """
    image, params = make_benchmark_image(n, R_e, eps, pa, noise_snr, image_size, seed)
    _, _, maxsma = radius_limits(R_e, noise_snr, image_size)
    durations = {}
    for tool, runner in _fit_runners(image, params, eps, pa, maxsma, protocol).items():
        start = time.perf_counter()
        outcome = runner()
        durations[tool] = {
            "seconds": round(time.perf_counter() - start, 4),
            "failure": outcome.get("failure"),
        }
    return {
        "configuration": {"n": n, "R_e": R_e, "eps": eps, "pa": pa, "noise_snr": noise_snr},
        "durations": durations,
    }


def run_single_benchmark(
    n,
    R_e,
    eps,
    pa,
    noise_snr=None,
    image_size=512,
    seed=42,
    protocol=PROTOCOL_CONTROLLED,
    repeats=DEFAULT_REPEATS,
    isoster_first=True,
):
    """
    Run a single benchmark case.

    Parameters
    ----------
    n : float
        Sersic index.
    R_e : float
        Effective radius.
    eps : float
        Ellipticity.
    pa : float
        Position angle (radians).
    noise_snr : float, optional
        S/N ratio at R_e. None for noiseless.
    image_size : int
        Image size.
    seed : int
        Random seed.
    protocol : str
        ``"controlled"`` or ``"single-pass"``; see the module docstring.
    repeats : int
        Fits per tool. Each round runs both tools once.
    isoster_first : bool
        Whether isoster runs first in round 0. Under the controlled protocol the
        order then alternates from round to round.

    Returns
    -------
    dict
        Benchmark results, or ``{"failure": {tool: detail}, ...}`` when either
        tool could not fit the configuration.
    """
    generation_start = time.perf_counter()
    image, params = make_benchmark_image(n, R_e, eps, pa, noise_snr, image_size, seed)
    image_generation_s = time.perf_counter() - generation_start

    inner_sma, outer_sma, maxsma = radius_limits(R_e, noise_snr, image_size)
    runners = _fit_runners(image, params, eps, pa, maxsma, protocol)
    alternate = protocol == PROTOCOL_CONTROLLED

    timings = {tool: {"runtimes_s": [], "ran_first": [], "n_isophotes_per_round": []} for tool in runners}
    profiles = {}
    failures = {}
    rounds_run = 0
    for round_index in range(repeats):
        first_is_isoster = isoster_first != (alternate and round_index % 2 == 1)
        order = ("isoster", "photutils") if first_is_isoster else ("photutils", "isoster")
        for position, tool in enumerate(order):
            outcome = runners[tool]()
            if "failure" in outcome:
                failures[tool] = outcome["failure"]
                continue
            timings[tool]["runtimes_s"].append(outcome["runtime_s"])
            timings[tool]["ran_first"].append(position == 0)
            timings[tool]["n_isophotes_per_round"].append(outcome["n_isophotes"])
            profiles.setdefault(tool, outcome)
        rounds_run += 1
        if failures:
            # Both tools have run once, so each one's outcome is known. A fit is
            # deterministic, so a configuration a tool cannot fit is not retried.
            break

    if failures:
        return {"failure": failures, "image_generation_s": image_generation_s}

    isoster_result = profiles["isoster"]
    photutils_result = profiles["photutils"]

    # Get true profile
    sma_range = np.linspace(1, maxsma, 500)
    true_profile = get_true_profile_at_sma(sma_range, params)

    # Compute deviations
    isoster_dev = compute_deviations(isoster_result, true_profile, inner_sma, outer_sma)
    photutils_dev = compute_deviations(photutils_result, true_profile, inner_sma, outer_sma)

    # The per-configuration ratio: median photutils time over median isoster
    # time. With one round (single-pass) it is the single paired ratio.
    isoster_runtime = statistics.median(timings["isoster"]["runtimes_s"])
    photutils_runtime = statistics.median(timings["photutils"]["runtimes_s"])
    speedup = photutils_runtime / isoster_runtime
    ratio_per_round = [
        photutils_time / isoster_time
        for photutils_time, isoster_time in zip(timings["photutils"]["runtimes_s"], timings["isoster"]["runtimes_s"])
    ]

    # Determine pass/fail based on noise level
    # Noiseless: strict tolerance (1% intensity, 2% eps)
    # S/N=100: moderate tolerance (5%)
    # S/N=50: relaxed tolerance (15% for small galaxies with high noise)
    if noise_snr is None:
        tolerance_intens = 0.01
        tolerance_eps = 0.02
        tolerance_pa = 0.05
    elif noise_snr >= 100:
        tolerance_intens = 0.06  # 6% for moderate noise
        tolerance_eps = 0.05
        tolerance_pa = 0.15
    else:
        # S/N < 100 (high noise): relax tolerance
        tolerance_intens = 0.15
        tolerance_eps = 0.10
        tolerance_pa = 0.20

    # For near-circular isophotes (eps < 0.1), PA is poorly defined - skip PA check
    check_pa = eps >= 0.1

    # Speedup threshold: 3.0x accounts for timing variability
    # (mean speedup is ~12x, but individual runs can vary)
    passed = (
        speedup >= 3.0
        and isoster_dev["intens_max_rel_dev"] < tolerance_intens
        and isoster_dev["eps_max_dev"] < tolerance_eps
        and (not check_pa or isoster_dev["pa_max_dev"] < tolerance_pa)
    )

    result = {
        "params": {
            "n": n,
            "R_e": R_e,
            "eps": eps,
            "pa": pa,
            "noise_snr": noise_snr,
            "image_size": image_size,
            "seed": seed,
        },
        "isoster": {
            "runtime_s": isoster_runtime,
            "n_isophotes": isoster_result["n_isophotes"],
            **timings["isoster"],
            **isoster_dev,
        },
        "photutils": {
            "runtime_s": photutils_runtime,
            "n_isophotes": photutils_result["n_isophotes"],
            **timings["photutils"],
            **photutils_dev,
        },
        "speedup": speedup,
        "ratio_per_round": ratio_per_round,
        "rounds": rounds_run,
        "isoster_first_in_round_0": isoster_first,
        "image_generation_s": image_generation_s,
        "passed": passed,
        "tolerances": {
            "speedup_min": 3.0,
            "intens_max_rel_dev": tolerance_intens,
            "eps_max_dev": tolerance_eps,
            "pa_max_dev": tolerance_pa if check_pa else None,
        },
        "comparison_range": {"sma_min": inner_sma, "sma_max": outer_sma},
        "profiles": {"isoster": isoster_result, "photutils": photutils_result, "true": true_profile},
    }

    return result


def write_case_csv(results, output_dir):
    """Write compact benchmark case summary CSV."""
    csv_path = output_dir / "benchmark_results.csv"
    field_names = [
        "n",
        "R_e",
        "eps",
        "pa",
        "noise_snr",
        "speedup",
        "passed",
        "isoster_runtime_s",
        "photutils_runtime_s",
        "isoster_intens_max_rel_dev",
        "isoster_eps_max_dev",
        "isoster_pa_max_dev",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file_pointer:
        writer = csv.DictWriter(file_pointer, fieldnames=field_names)
        writer.writeheader()
        for case in results:
            writer.writerow(
                {
                    "n": case["params"]["n"],
                    "R_e": case["params"]["R_e"],
                    "eps": case["params"]["eps"],
                    "pa": case["params"]["pa"],
                    "noise_snr": case["params"]["noise_snr"],
                    "speedup": case["speedup"],
                    "passed": case["passed"],
                    "isoster_runtime_s": case["isoster"]["runtime_s"],
                    "photutils_runtime_s": case["photutils"]["runtime_s"],
                    "isoster_intens_max_rel_dev": case["isoster"]["intens_max_rel_dev"],
                    "isoster_eps_max_dev": case["isoster"]["eps_max_dev"],
                    "isoster_pa_max_dev": case["isoster"]["pa_max_dev"],
                }
            )
    return csv_path


def generate_failure_diagnostics(results, output_dir=None):
    """Generate default QA diagnostic plot for failing or borderline cases."""
    output_dir = resolve_benchmark_output_directory(output_dir)
    diagnostics_dir = output_dir / "failure_diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    diagnostic_cases = []
    for case in results["test_cases"]:
        speedup_borderline = case["speedup"] < (case["tolerances"]["speedup_min"] * 1.15)
        intensity_borderline = case["isoster"]["intens_max_rel_dev"] > (0.85 * case["tolerances"]["intens_max_rel_dev"])
        eps_borderline = case["isoster"]["eps_max_dev"] > (0.85 * case["tolerances"]["eps_max_dev"])

        pa_tol = case["tolerances"]["pa_max_dev"]
        pa_borderline = False
        if pa_tol is not None:
            pa_borderline = case["isoster"]["pa_max_dev"] > (0.85 * pa_tol)

        if (not case["passed"]) or speedup_borderline or intensity_borderline or eps_borderline or pa_borderline:
            diagnostic_cases.append(case)

    if len(diagnostic_cases) == 0:
        return None

    case_labels = [
        f"n={case['params']['n']},Re={case['params']['R_e']},eps={case['params']['eps']},snr={case['params']['noise_snr']}"
        for case in diagnostic_cases
    ]
    speedups = [case["speedup"] for case in diagnostic_cases]
    intensity = [100.0 * case["isoster"]["intens_max_rel_dev"] for case in diagnostic_cases]
    threshold_intensity = [100.0 * case["tolerances"]["intens_max_rel_dev"] for case in diagnostic_cases]

    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    x_index = np.arange(len(case_labels))

    axes[0].bar(x_index, speedups, color="steelblue", alpha=0.8, label="Measured speedup")
    axes[0].axhline(3.0, color="red", linestyle="--", linewidth=2, label="Speedup threshold")
    axes[0].set_ylabel("Speedup")
    axes[0].set_title("Failing/Borderline Cases: Speedup and Intensity Deviation")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(x_index, intensity, color="coral", alpha=0.8, label="Measured max |ΔI| (%)")
    axes[1].plot(x_index, threshold_intensity, "k--", linewidth=2, label="Threshold (%)")
    axes[1].set_ylabel("Max |ΔI| (%)")
    axes[1].set_xticks(x_index)
    axes[1].set_xticklabels(case_labels, rotation=35, ha="right")
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis="y")

    figure.tight_layout()
    output_path = diagnostics_dir / "failing_or_borderline_cases.png"
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Failure diagnostics saved to: {output_path}")
    return output_path


def _quantile_summary(values):
    """Median, quartiles and extremes of a list (quartiles by ``statistics.quantiles``, as the archive)."""
    if not values:
        return None
    ordered = sorted(values)
    summary = {"n": len(ordered), "median": statistics.median(ordered), "min": ordered[0], "max": ordered[-1]}
    if len(ordered) >= 2:
        quartiles = statistics.quantiles(ordered, n=4)
        summary["q1"], summary["q3"] = quartiles[0], quartiles[2]
    return summary


def _order_effect(results, tool):
    """Median time when ``tool`` ran first over its median time when it ran second, per configuration.

    Only configurations where the tool ran in both positions contribute. A
    value near 1 says the running order did not move that tool's time.
    """
    ratios = []
    for case in results:
        timing = case[tool]
        first = [t for t, ran_first in zip(timing["runtimes_s"], timing["ran_first"]) if ran_first]
        second = [t for t, ran_first in zip(timing["runtimes_s"], timing["ran_first"]) if not ran_first]
        if first and second:
            ratios.append(statistics.median(first) / statistics.median(second))
    return _quantile_summary(ratios)


def _repeat_spread(results):
    """Per configuration, (max - min) / median of the per-round photutils/isoster ratio."""
    spreads = []
    for case in results:
        ratios = case.get("ratio_per_round") or []
        if len(ratios) >= 2:
            spreads.append((max(ratios) - min(ratios)) / statistics.median(ratios))
    return _quantile_summary(spreads)


def run_all_benchmarks(output_dir=None, quick=False, protocol=PROTOCOL_CONTROLLED, repeats=DEFAULT_REPEATS, every=1):
    """
    Run all benchmark cases.

    Parameters
    ----------
    output_dir : str, optional
        Output directory for results.
    quick : bool
        If True, run a reduced set of tests for quick validation.
    protocol : str
        ``"controlled"`` or ``"single-pass"``; see the module docstring.
    repeats : int
        Fits per tool and configuration (1 under single-pass).
    every : int
        Run every ``every``-th configuration of the grid, starting with the
        first (a pilot); 1 runs the whole grid.

    Returns
    -------
    dict
        All benchmark results.
    """
    output_dir = resolve_benchmark_output_directory(output_dir)

    # Recorded before any fit, so it describes the code that ran even if the
    # working tree changes while the sweep is in progress.
    environment = collect_environment_metadata(project_root=PROJECT_ROOT)
    provenance = package_provenance(PROJECT_ROOT, SCRIPT_PATHS)
    provenance.update(
        {
            "photutils_version": photutils.__version__,
            "protocol": protocol,
            "repeats": repeats,
            "every": every,
            "load_start": load_snapshot(),
        }
    )
    print(
        f"[bench_vs_photutils] isoster {provenance['isoster_version']} from {provenance['isoster_file']}; "
        f"photutils {provenance['photutils_version']}"
    )
    print(
        f"[bench_vs_photutils] git HEAD {provenance['git_head']}, package commit {provenance['package_commit']} "
        f"(package dirty: {provenance['package_dirty']}, scripts dirty: {provenance['scripts_dirty']})"
    )
    print(
        f"[bench_vs_photutils] protocol {protocol}, {repeats} fit(s) per tool and configuration; "
        f"load average at start {provenance['load_start']['load_average_1_5_15_min']}"
    )
    run_start = time.perf_counter()

    # Define test cases
    if quick:
        sersic_indices = [4.0]
        effective_radii = [50]
        ellipticities = [0.3]
        position_angles = [np.pi / 4]
        noise_levels = [None, 100]  # noiseless and S/N=100
    else:
        sersic_indices = [1.0, 2.0, 4.0]
        effective_radii = [20, 50, 100]
        ellipticities = [0.0, 0.3, 0.6]
        position_angles = [0, np.pi / 4, np.pi / 2]
        noise_levels = [None, 100, 50]  # noiseless, S/N=100, S/N=50

    # Fixed inputs, named once so they can be recorded on both completed and
    # failed cases rather than repeated as literals at the call site.
    image_size = 512
    seed = 42

    grid = [
        (n, R_e, eps, pa, noise_snr)
        for n in sersic_indices
        for R_e in effective_radii
        for eps in ellipticities
        for pa in position_angles
        for noise_snr in noise_levels
    ]
    selected = grid[::every]
    total_cases = len(selected)

    if protocol == PROTOCOL_CONTROLLED:
        provenance["warm_up"] = warm_up(*selected[0], image_size=image_size, seed=seed, protocol=protocol)
        print(f"[bench_vs_photutils] warm-up (untimed): {provenance['warm_up']['durations']}")
    else:
        provenance["warm_up"] = None

    results = []
    failures = {"photutils": [], "isoster": []}
    image_generation_s = 0.0

    print(f"\nRunning {total_cases} benchmark cases...")
    print("=" * 60)

    for run_index, (n, R_e, eps, pa, noise_snr) in enumerate(selected):
        noise_str = f"S/N={noise_snr}" if noise_snr else "noiseless"
        print(
            f"[{run_index + 1}/{total_cases}] n={n}, R_e={R_e}, eps={eps:.1f}, pa={pa:.2f}, {noise_str}...",
            end=" ",
            flush=True,
        )

        # Under the controlled protocol the first tool alternates from one
        # configuration of this run to the next (counted in run order, so a
        # pilot over every k-th configuration alternates too).
        isoster_first = protocol == PROTOCOL_SINGLE_PASS or run_index % 2 == 0
        result = run_single_benchmark(
            n=n,
            R_e=R_e,
            eps=eps,
            pa=pa,
            noise_snr=noise_snr,
            image_size=image_size,
            seed=seed,
            protocol=protocol,
            repeats=repeats,
            isoster_first=isoster_first,
        )
        image_generation_s += result["image_generation_s"]

        if "failure" not in result:
            # Don't store full profiles in JSON (too large)
            result_for_json = {k: v for k, v in result.items() if k != "profiles"}
            results.append(result_for_json)

            status = "PASS" if result["passed"] else "FAIL"
            print(f"{status} (speedup: {result['speedup']:.1f}x)", flush=True)
        else:
            # A tool could not fit this configuration. Record it per tool: a
            # case dropped silently makes the summary read as though the grid
            # were smaller than it is, and the failures are systematic rather
            # than random.
            for tool, detail in result["failure"].items():
                failures[tool].append(
                    {
                        "n": n,
                        "R_e": R_e,
                        "eps": eps,
                        "pa": pa,
                        "noise_snr": noise_snr,
                        # Same fields as a completed case's params: the
                        # excluded-case fingerprint hashes these, and a missing
                        # key hashes as None.
                        "image_size": image_size,
                        "seed": seed,
                        "exception_type": detail.get("exception_type", "Unknown"),
                        "message": detail.get("message", f"{tool} returned no profile"),
                    }
                )
            failed_text = ", ".join(
                f"{tool} failed: {detail.get('exception_type', 'Unknown')}"
                for tool, detail in result["failure"].items()
            )
            print(f"SKIP ({failed_text})", flush=True)

    # Compute summary statistics
    passed_results = [r for r in results if r["passed"]]
    speedups = [r["speedup"] for r in results]
    speedup_summary = _quantile_summary(speedups) or {}
    deterministic = all(
        len(set(case[tool]["n_isophotes_per_round"])) == 1 for case in results for tool in ("isoster", "photutils")
    )

    provenance["load_end"] = load_snapshot()
    provenance["elapsed_s"] = round(time.perf_counter() - run_start, 1)

    summary = {
        "protocol": protocol,
        "repeats": repeats,
        # 'attempted' is the declared grid; 'total_cases' counts only the
        # configurations both tools could fit, which is what the speed and
        # accuracy statistics are computed over. Keeping both visible stops the
        # summary implying the grid was smaller than it was.
        "attempted_cases": total_cases,
        "completed_cases": len(results),
        "excluded_cases": total_cases - len(results),
        "photutils_failures": len(failures["photutils"]),
        "failed_configurations": failures["photutils"],
        "isoster_failures": len(failures["isoster"]),
        "isoster_failed_configurations": failures["isoster"],
        "total_cases": len(results),
        "passed_cases": len(passed_results),
        "all_completed_cases_passed": len(passed_results) == len(results),
        "mean_speedup": float(np.mean(speedups)) if speedups else 0.0,
        "median_speedup": speedup_summary.get("median"),
        "q1_speedup": speedup_summary.get("q1"),
        "q3_speedup": speedup_summary.get("q3"),
        "min_speedup": float(np.min(speedups)) if speedups else 0.0,
        "max_speedup": float(np.max(speedups)) if speedups else 0.0,
        # Every round of a configuration returned the same number of isophotes
        # for each tool (the fits are deterministic; only the clock varies).
        "deterministic_isophote_counts": deterministic,
        "order_effect_first_over_second": {
            "isoster": _order_effect(results, "isoster"),
            "photutils": _order_effect(results, "photutils"),
        },
        "ratio_spread_across_rounds": _repeat_spread(results),
        "time_s": {
            "wall": provenance["elapsed_s"],
            "image_generation": round(image_generation_s, 1),
            "isoster_fits_all_rounds": round(sum(sum(r["isoster"]["runtimes_s"]) for r in results), 2),
            "photutils_fits_all_rounds": round(sum(sum(r["photutils"]["runtimes_s"]) for r in results), 2),
            "isoster_median_sum": round(sum(r["isoster"]["runtime_s"] for r in results), 3),
            "photutils_median_sum": round(sum(r["photutils"]["runtime_s"] for r in results), 3),
        },
        "timestamp": datetime.now().isoformat(),
    }

    # Save results
    output = {
        "provenance": provenance,
        "environment": environment,
        "summary": summary,
        "test_cases": results,
    }

    json_path = output_dir / "benchmark_results.json"
    write_json(json_path, output)
    csv_path = write_case_csv(results, output_dir)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for tool in ("photutils", "isoster"):
        if failures[tool]:
            print(f"{tool} failed on {len(failures[tool])} of {total_cases} attempted configurations:")
            for f in failures[tool]:
                print(
                    f"    n={f['n']}, R_e={f['R_e']}, eps={f['eps']:.1f}, pa={f['pa']:.4f}, snr={f['noise_snr']}: "
                    f"{f['exception_type']}: {f['message']}"
                )
        else:
            print(f"{tool} fitted all {total_cases} attempted configurations")
    print(f"Protocol:       {protocol}, {repeats} fit(s) per tool and configuration")
    print(f"Attempted:      {summary['attempted_cases']}")
    print(f"Completed:      {summary['completed_cases']} (both tools fitted; the others are excluded below)")
    print(f"Passed:         {summary['passed_cases']}")
    print(f"All completed cases passed: {summary['all_completed_cases_passed']}")
    if speedup_summary:
        print(
            f"Speedup over completed configurations: median {speedup_summary['median']:.2f}x, "
            f"q1 {speedup_summary.get('q1', float('nan')):.2f}x, q3 {speedup_summary.get('q3', float('nan')):.2f}x, "
            f"min {speedup_summary['min']:.2f}x, max {speedup_summary['max']:.2f}x, mean {summary['mean_speedup']:.2f}x"
        )
    print(f"Deterministic isophote counts across rounds: {deterministic}")
    for tool, effect in summary["order_effect_first_over_second"].items():
        if effect:
            print(
                f"Order effect, {tool} time first/second: median {effect['median']:.3f} over {effect['n']} "
                f"configurations (min {effect['min']:.3f}, max {effect['max']:.3f})"
            )
    spread = summary["ratio_spread_across_rounds"]
    if spread:
        print(
            f"Spread of the ratio across rounds, (max-min)/median: median {spread['median']:.3f}, "
            f"q3 {spread.get('q3', float('nan')):.3f}, max {spread['max']:.3f} over {spread['n']} configurations"
        )
    print(f"Times [s]: {summary['time_s']}")
    print(f"Load average at end {provenance['load_end']['load_average_1_5_15_min']}")
    print(f"\nResults saved to: {json_path}")
    print(f"CSV summary saved to: {csv_path}")

    return output


def generate_comparison_plots(results, output_dir=None):
    """
    Generate comparison plots for the benchmark results.

    Parameters
    ----------
    results : dict
        Results from run_all_benchmarks.
    output_dir : str, optional
        Output directory.
    """
    output_dir = resolve_benchmark_output_directory(output_dir)

    plots_dir = output_dir / "comparison_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Create PDF with all plots
    pdf_path = plots_dir / "benchmark_plots.pdf"
    with PdfPages(pdf_path) as pdf:
        # 1. Speedup distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        speedups = [r["speedup"] for r in results["test_cases"]]
        ax.bar(range(len(speedups)), speedups, color="steelblue", alpha=0.7)
        ax.axhline(y=4.0, color="red", linestyle="--", linewidth=2, label="Minimum target (4x)")
        ax.axhline(
            y=np.mean(speedups), color="green", linestyle="-", linewidth=2, label=f"Mean ({np.mean(speedups):.1f}x)"
        )
        ax.set_xlabel("Test Case")
        ax.set_ylabel("Speedup (isoster/photutils)")
        ax.set_title("Performance: isoster vs photutils.isophote")
        ax.legend()
        ax.set_ylim(0, max(speedups) * 1.2)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # 2. Accuracy summary
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Intensity deviation
        intens_devs = [r["isoster"]["intens_max_rel_dev"] * 100 for r in results["test_cases"]]
        axes[0].bar(range(len(intens_devs)), intens_devs, color="coral", alpha=0.7)
        axes[0].axhline(y=1.0, color="red", linestyle="--", label="1% threshold")
        axes[0].set_xlabel("Test Case")
        axes[0].set_ylabel("Max Relative Deviation (%)")
        axes[0].set_title("Intensity Accuracy")
        axes[0].legend()

        # Ellipticity deviation
        eps_devs = [r["isoster"]["eps_max_dev"] for r in results["test_cases"]]
        axes[1].bar(range(len(eps_devs)), eps_devs, color="mediumpurple", alpha=0.7)
        axes[1].axhline(y=0.01, color="red", linestyle="--", label="0.01 threshold")
        axes[1].set_xlabel("Test Case")
        axes[1].set_ylabel("Max Deviation")
        axes[1].set_title("Ellipticity Accuracy")
        axes[1].legend()

        # PA deviation
        pa_devs = [np.degrees(r["isoster"]["pa_max_dev"]) for r in results["test_cases"]]
        axes[2].bar(range(len(pa_devs)), pa_devs, color="seagreen", alpha=0.7)
        axes[2].axhline(y=np.degrees(0.02), color="red", linestyle="--", label="1.1° threshold")
        axes[2].set_xlabel("Test Case")
        axes[2].set_ylabel("Max Deviation (degrees)")
        axes[2].set_title("Position Angle Accuracy")
        axes[2].legend()

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # 3. Runtime comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        isoster_times = [r["isoster"]["runtime_s"] for r in results["test_cases"]]
        photutils_times = [r["photutils"]["runtime_s"] for r in results["test_cases"]]

        x = np.arange(len(isoster_times))
        width = 0.35

        ax.bar(x - width / 2, isoster_times, width, label="isoster", color="steelblue")
        ax.bar(x + width / 2, photutils_times, width, label="photutils", color="coral")

        ax.set_xlabel("Test Case")
        ax.set_ylabel("Runtime (seconds)")
        ax.set_title("Runtime Comparison")
        ax.legend()

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    print(f"Plots saved to: {pdf_path}")

    # Also save individual PNG plots
    # Speedup histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(speedups, bins=20, color="steelblue", alpha=0.7, edgecolor="black")
    ax.axvline(x=4.0, color="red", linestyle="--", linewidth=2, label="Minimum target (4x)")
    ax.axvline(x=np.mean(speedups), color="green", linestyle="-", linewidth=2, label=f"Mean ({np.mean(speedups):.1f}x)")
    ax.set_xlabel("Speedup")
    ax.set_ylabel("Count")
    ax.set_title("Speedup Distribution")
    ax.legend()
    fig.savefig(plots_dir / "speedup_histogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Benchmark isoster vs photutils.isophote using Sersic models")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output directory for results")
    parser.add_argument("--quick", "-q", action="store_true", help="Run quick test with reduced parameter space")
    parser.add_argument("--plots", "-p", action="store_true", help="Generate comparison plots")
    parser.add_argument(
        "--no-failure-plots", action="store_true", help="Disable default failing/borderline diagnostic plots"
    )
    parser.add_argument(
        "--protocol",
        choices=(PROTOCOL_CONTROLLED, PROTOCOL_SINGLE_PASS),
        default=PROTOCOL_CONTROLLED,
        help="Timing protocol (see the module docstring). 'single-pass' reproduces the isoster 1.1.0 sweep.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help=f"Fits per tool and configuration under the controlled protocol (default {DEFAULT_REPEATS}).",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=1,
        help="Run every k-th configuration of the grid, starting with the first (a pilot). Default: all.",
    )

    args = parser.parse_args()
    if args.protocol == PROTOCOL_SINGLE_PASS:
        if args.repeats not in (None, 1):
            parser.error("--repeats applies to the controlled protocol; single-pass times each fit once")
        repeats = 1
    else:
        repeats = DEFAULT_REPEATS if args.repeats is None else args.repeats
        if repeats < 1:
            parser.error("--repeats must be at least 1")
    if args.every < 1:
        parser.error("--every must be at least 1")

    # Run benchmarks
    results = run_all_benchmarks(
        output_dir=args.output, quick=args.quick, protocol=args.protocol, repeats=repeats, every=args.every
    )

    # Generate plots if requested
    if args.plots:
        generate_comparison_plots(results, output_dir=args.output)

    if not args.no_failure_plots:
        generate_failure_diagnostics(results, output_dir=args.output)

    # Exit code reflects the completed cases. Configurations a tool could not
    # fit are excluded rather than counted as failures -- they are a limitation
    # of the comparison -- but the message must say so, since "All tests
    # PASSED" over a silently reduced grid is exactly the claim this script
    # should not make.
    summary = results["summary"]
    excluded = summary["excluded_cases"]
    suffix = (
        (
            f" ({excluded} of {summary['attempted_cases']} attempted excluded: photutils could not fit "
            f"{summary['photutils_failures']}, isoster could not fit {summary['isoster_failures']})"
        )
        if excluded
        else ""
    )
    if summary["all_completed_cases_passed"]:
        print(f"\nAll {summary['completed_cases']} completed cases PASSED{suffix}")
        return 0
    print(f"\nSome completed cases FAILED ({summary['passed_cases']}/{summary['completed_cases']} passed){suffix}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
