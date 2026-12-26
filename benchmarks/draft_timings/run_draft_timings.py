"""Reproduce every timing quoted in the publication technical draft.

Each block backs one table or number in ``docs/publication/draft``. The point is
that a reader on different hardware can re-run this and get their own numbers
rather than trusting ours: absolute times are machine-specific, so the draft
quotes ratios wherever a ratio is what the argument needs, and this script
reports a spread alongside every median so a reader can see when a ratio is too
noisy to lean on.

Measurement protocol
--------------------
Sessions are separate *processes*: ``--sessions N`` fans out N interpreters,
each with its own arm-ordering seed, because repeating the blocks inside one
process would share the Python imports, module state, warmed allocators and arm
ordering that make two measurements agree. Note what this does *not* isolate:
the operating system's filesystem page cache is machine-wide, as is the
machine's thermal and load state, so sessions are independent of each other's
*process* state only. Within a session, short operations are **batched** to a
floor duration before timing, because a
sub-millisecond call timed one at a time is dominated by clock and dispatch
overhead. Repetitions of the configurations being compared are **interleaved**
rather than run in blocks, so that a machine that warms up or throttles part-way
through does not bias one arm relative to another. Every raw repetition is
retained in the JSON output, and the median is reported with an interquartile
range.

Blocks
------
``lazy_gradient``
    Section 1.3.2: gradient-evaluation and iteration counts, wall time and the
    geometry difference between the cached and uncached paths, in units of each
    isophote's own reported uncertainty.
``snr_sweep``
    Section 1.3.2: the same cached-versus-uncached geometry difference at three
    noise levels, which is what the accuracy table in that section quotes. The
    quantity is a difference between two converged fits rather than a time, so
    each session draws its own noise realisation --- see ``bench_snr_sweep``.
``interpolation``
    Sections 1.3.2, 1.3.3 and 1.6.5: the whole-fit cost of the default cubic
    read against the bilinear one, with and without harmonics, and the one-time
    spline prefilter on both fixtures (per image and per megapixel).
``ea_isofit``
    Section 1.4.1.4: the 2x2 of eccentric-anomaly sampling and ISOFIT.
``multiband_bands``
    Section 1.6.5: the whole default multi-band fit (``fit_image_multiband``)
    against the number of bands, in OLS and WLS, beside the single-band fit of
    one band's image. Replaces ``joint_solve_bands`` (isoster 1.1.0 archive),
    which timed the separate joint-solve function that the default multi-band
    fit has not called since 1.5.1.
``maxsma``
    Section 1.6.5: whole-fit cost against ``maxsma``, with the ring count, the
    *instrumented* ring-read and sampled-point totals, and a stop-code and
    iteration summary. The last is essential: a fit whose outer rings fail after
    two iterations is cheap for the wrong reason, and reading its wall time as
    evidence about sampling cost would be an error.
``cold_start``
    Sections 1.3.2 and 1.6.5: package import, first dispatch against a *warm*
    Numba cache, and first dispatch against an explicitly **empty** cache, which
    is the only one of the three that measures compilation.
``numba_fallback``
    Section 1.6.5: the steady-state cost of the pure-NumPy fallback against the
    compiled kernels. Combined with ``cold_start``'s compilation figure this
    gives the fit count at which compiling starts to pay, which is what the
    draft's advice about the fallback turns on.

Provenance
----------
Every results file carries the isoster version and the path it was imported
from, the git commit of the scripts (``git_head``) and the last commit that
changed the package (``package_commit``, first-parent history of ``isoster/``),
whether either tree had uncommitted changes, the date, the machine model and
CPU count, and the load average with the busiest processes at the start and
at the end of the run. ``--archive`` refuses to run with uncommitted changes
under ``isoster/`` or ``benchmarks/draft_timings/``, so the commits it records
are the code that ran.

Usage::

    uv run python benchmarks/draft_timings/run_draft_timings.py
    uv run python benchmarks/draft_timings/run_draft_timings.py --only maxsma
    uv run python benchmarks/draft_timings/run_draft_timings.py --sessions 18 --archive

Results go to ``outputs/benchmark_draft_timings/timings.json`` (or
``--output-dir``) together with the environment needed to interpret them.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isoster import fit_image  # noqa: E402
from isoster.config import IsosterConfig  # noqa: E402
from isoster.output_paths import resolve_output_directory  # noqa: E402

# Two fixtures, because one cannot serve both purposes. The compact fixture is
# the reference for the whole-fit comparisons. The wide fixture exists solely so
# that the maxsma block can reach 400 px with every ring still converging --- on
# the compact fixture the outer rings fail with stop_code=-1 after two or three
# iterations, which makes the fit cheap for a reason that has nothing to do with
# the scaling question being asked.
FIXTURE_COMPACT = dict(R_e=30.0, n=2.0, I_e=100.0, eps=0.4, pa=0.6, noise_snr=50.0, seed=7)
FIXTURE_WIDE = dict(R_e=80.0, n=2.0, I_e=100.0, eps=0.4, pa=0.6, noise_snr=200.0, seed=7)

# Noise levels for the accuracy table in section 1.3.2. The middle one is the
# compact fixture's own S/N, so the sweep's centre row and the ``lazy_gradient``
# block describe the same galaxy at the same noise level -- though not the same
# noise *realisation*, since the sweep redraws one per session (see
# ``bench_snr_sweep``) and ``lazy_gradient`` keeps the fixture's fixed seed.
SNR_SWEEP_LEVELS = (200.0, 50.0, 10.0)

# Outer limit for the cached-versus-uncached comparison, shared by the
# ``lazy_gradient`` and ``snr_sweep`` blocks so their S/N = 50 numbers refer to
# the same fit rather than to two fits that merely resemble each other.
LAZY_PAIR_MAXSMA = 120.0

# Band counts for the multi-band block. Each band is the compact fixture with its
# own noise realisation, so B = 24 holds 24 images of 900 x 900 pixels.
MULTIBAND_BAND_COUNTS = (3, 6, 12, 24)

REPEATS = 9
MIN_BATCH_SECONDS = 0.02
ORDER_SEED = 20260816
COLD_START_PAIRS = 3

# The committed archive backs the manuscript's numbers, so promoting a run to
# it is a deliberate act. A partial or single-session run must not be able to
# replace it by accident.
ARCHIVE_MIN_SESSIONS = 18

# Set once from ``--seed``. A session's arm-visiting order derives from it, so
# two sessions sharing a seed visit the arms identically and cannot reveal
# order-dependent variability.
ACTIVE_SEED = ORDER_SEED


def _summarize(samples_ms: Sequence[float]) -> Dict[str, object]:
    """Median with an interquartile range, plus the raw repetitions."""
    ordered = sorted(samples_ms)
    median = statistics.median(ordered)
    if len(ordered) >= 4:
        q1, q3 = statistics.quantiles(ordered, n=4)[0], statistics.quantiles(ordered, n=4)[2]
    else:
        q1, q3 = ordered[0], ordered[-1]
    return {
        "median_ms": round(median, 4),
        "iqr_ms": [round(q1, 4), round(q3, 4)],
        "spread_pct": round(100.0 * (q3 - q1) / median, 1) if median else None,
        "raw_ms": [round(value, 4) for value in ordered],
    }


def _batch_size(call: Callable[[], object]) -> int:
    """How many calls to run per timed batch so the batch clears the clock.

    Timing a sub-millisecond call individually measures the timer as much as the
    work; this grows the batch until it takes at least ``MIN_BATCH_SECONDS``.
    """
    call()
    start = time.perf_counter()
    call()
    single = time.perf_counter() - start
    if single <= 0:
        return 1000
    return max(1, int(MIN_BATCH_SECONDS / single) + 1)


def _time_interleaved(
    calls: Dict[str, Callable[[], object]],
    repeats: int = REPEATS,
    seed: int | None = None,
) -> Dict[str, object]:
    """Time several configurations, interleaving *and reordering* repetitions.

    Running arm A's repetitions and then arm B's would let a thermal or
    background-load trend masquerade as a difference between the arms.
    Interleaving alone is not enough either: if every repetition visits the arms
    in the same order, whichever arm always runs last absorbs any
    within-repetition drift. That biases exactly the comparisons this script
    exists to make, since the arms sort by band count and the largest always
    ran last. Each repetition therefore visits the arms in a freshly shuffled
    order, drawn from a seeded generator so the sequence is reproducible.
    """
    labels = list(calls)
    batches = {label: _batch_size(calls[label]) for label in labels}
    samples: Dict[str, List[float]] = {label: [] for label in labels}
    rng = np.random.default_rng(ACTIVE_SEED if seed is None else seed)

    for _ in range(repeats):
        for label in rng.permutation(labels):
            call, batch = calls[label], batches[label]
            start = time.perf_counter()
            for _ in range(batch):
                call()
            elapsed = time.perf_counter() - start
            samples[label].append(elapsed / batch * 1e3)

    out: Dict[str, object] = {}
    for label in labels:
        entry = _summarize(samples[label])
        entry["calls_per_batch"] = batches[label]
        out[label] = entry
    return out


def _ratio(numerator: Dict[str, object], denominator: Dict[str, object]) -> Dict[str, object]:
    """Ratio of medians, with the range implied by the two interquartile ranges."""
    num_med = float(numerator["median_ms"])  # type: ignore[arg-type]
    den_med = float(denominator["median_ms"])  # type: ignore[arg-type]
    num_iqr = numerator["iqr_ms"]  # type: ignore[index]
    den_iqr = denominator["iqr_ms"]  # type: ignore[index]
    return {
        "median": round(num_med / den_med, 3),
        "plausible_range": [
            round(float(num_iqr[0]) / float(den_iqr[1]), 3),
            round(float(num_iqr[1]) / float(den_iqr[0]), 3),
        ],
    }


def _build_fixture(spec: Dict[str, object]):
    from tests.fixtures.sersic_factory import create_sersic_model

    image, _, _ = create_sersic_model(**spec)  # type: ignore[arg-type]
    return image, float(image.shape[0] // 2)


def _config(centre: float, **overrides) -> IsosterConfig:
    base = dict(
        sma0=10.0,
        x0=centre,
        y0=centre,
        eps=0.3,
        pa=0.5,
        compute_deviations=True,
        harmonic_orders=[3, 4],
    )
    base.update(overrides)
    return IsosterConfig(**base)


def _lazy_pair_configs(centre: float) -> Dict[str, IsosterConfig]:
    """The cached and uncached configurations that §1.3.2 compares."""
    return {
        "lazy": _config(centre, maxsma=LAZY_PAIR_MAXSMA, use_lazy_gradient=True),
        "classical": _config(centre, maxsma=LAZY_PAIR_MAXSMA, use_lazy_gradient=False),
    }


def _pa_difference(lazy_pa: float, exact_pa: float) -> float:
    """Absolute position-angle difference, taken modulo pi.

    An ellipse's position angle is defined only up to a half turn, so a raw
    subtraction can report a difference of nearly pi for two orientations that
    are in fact identical. This folds the difference into [-pi/2, pi/2] before
    taking its size.
    """
    delta = (lazy_pa - exact_pa + np.pi / 2.0) % np.pi - np.pi / 2.0
    return abs(delta)


def _geometry_difference(lazy_profile, classical_profile) -> Dict[str, object]:
    """Summarise how far the cached-gradient geometry lands from the exact one.

    Returns the four quantities the §1.3.2 accuracy table quotes: the median and
    the maximum disagreement in units of each isophote's *own* reported
    uncertainty --- pooled over ``x0``, ``y0``, ``eps`` and PA, because the
    normalisation makes them commensurable --- plus the largest absolute centre
    and position-angle shifts, which are the two a reader can picture directly.
    """
    # The two profiles are compared ring by ring, so they have to *be* the same
    # rings. Nothing guarantees that: the two modes run independent fits, and a
    # divergent stopping point would leave ``zip`` silently truncating one
    # profile and pairing rings at different radii from there on. That failure
    # would look like a large approximation error rather than like a bug, so it
    # is checked rather than assumed.
    if len(lazy_profile) != len(classical_profile):
        raise RuntimeError(
            f"cached and uncached fits returned different ring counts "
            f"({len(lazy_profile)} vs {len(classical_profile)}); the geometry "
            "comparison assumes one shared ring sequence"
        )

    in_sigma: List[float] = []
    centre_shift: List[float] = []
    pa_shift: List[float] = []

    for index, (lazy_iso, exact_iso) in enumerate(zip(lazy_profile, classical_profile)):
        lazy_sma = float(lazy_iso.get("sma") or 0.0)
        exact_sma = float(exact_iso.get("sma") or 0.0)
        # The SMA grid is set before fitting and is not one of the fitted
        # parameters, so the two modes should agree on it exactly. A loose
        # tolerance still catches a misalignment without asserting bit equality
        # of a value neither mode computes.
        if abs(lazy_sma - exact_sma) > 1e-9 * max(1.0, abs(exact_sma)):
            raise RuntimeError(
                f"cached and uncached fits disagree on ring {index}'s semi-major "
                f"axis ({lazy_sma} vs {exact_sma}); the comparison would be "
                "between different radii"
            )
        if not lazy_sma:
            continue
        for key, err_key in (("x0", "x0_err"), ("y0", "y0_err"), ("eps", "eps_err"), ("pa", "pa_err")):
            if key == "pa":
                delta = _pa_difference(float(lazy_iso[key]), float(exact_iso[key]))
                pa_shift.append(delta)
            else:
                delta = abs(float(lazy_iso[key]) - float(exact_iso[key]))
                if key == "x0":
                    centre_shift.append(delta)
            sigma = float(exact_iso.get(err_key) or 0.0)
            if sigma > 0:
                in_sigma.append(delta / sigma)

    return {
        "median_abs_delta_sigma": float(np.median(in_sigma)),
        "max_abs_delta_sigma": float(np.max(in_sigma)),
        "max_abs_dx0_px": float(np.max(centre_shift)),
        "max_abs_dpa_rad": float(np.max(pa_shift)),
        "n_comparisons": len(in_sigma),
        "n_isophotes": len(centre_shift),
    }


def bench_lazy_gradient() -> Dict[str, object]:
    """Section 1.3.2: what the gradient cache saves, and what it costs."""
    import isoster.fitting as fitting_module

    image, centre = _build_fixture(FIXTURE_COMPACT)
    configs = _lazy_pair_configs(centre)

    original = fitting_module.compute_gradient
    original_loop = getattr(fitting_module, "ring_loop", None)
    counter = {"n": 0}

    def counted(*args, **kwargs):
        counter["n"] += 1
        return original(*args, **kwargs)

    out: Dict[str, object] = {}
    profiles = {}
    for label, cfg in configs.items():
        fitting_module.compute_gradient = counted
        # The compiled loop measures gradients out of sight of the counter. The Python
        # loop, which gives the same rings, takes over while they are counted.
        fitting_module.ring_loop = None
        counter["n"] = 0
        profiles[label] = fit_image(image, config=cfg)["isophotes"]
        gradient_calls = counter["n"]
        fitting_module.compute_gradient = original
        fitting_module.ring_loop = original_loop
        rings = [iso for iso in profiles[label] if iso.get("sma")]
        out[label] = {
            "gradient_evaluations": gradient_calls,
            # Summed over the rings: the saving is in sampling passes per
            # iteration, and this is what shows the iteration count unchanged.
            "total_iterations": sum(int(iso.get("niter") or 0) for iso in rings),
            "n_isophotes": len(rings),
        }

    timings = _time_interleaved({label: (lambda c=cfg: fit_image(image, config=c)) for label, cfg in configs.items()})
    for label in configs:
        out[label].update(timings[label])  # type: ignore[union-attr]
    # A ratio of runtimes, not a fractional saving: 0.75 means the lazy path
    # takes three-quarters of the time, i.e. saves a quarter.
    out["runtime_ratio_vs_classical"] = _ratio(timings["lazy"], timings["classical"])
    out["geometry_difference"] = _geometry_difference(profiles["lazy"], profiles["classical"])
    return out


def bench_snr_sweep() -> Dict[str, object]:
    """Section 1.3.2: the cached-gradient accuracy cost against noise level.

    The same compact fixture and the same pair of configurations as
    ``lazy_gradient``, at three signal-to-noise ratios, because the size of the
    approximation is the thing that depends on noise: a cached gradient is least
    representative exactly where the gradient is poorly measured.

    Unlike every other block here the measured quantity is not a time but the
    difference between two converged fits, which is fully determined by the
    image. Repeating it across sessions with one fixed noise realisation would
    therefore return the identical number eighteen times and report an
    interquartile range of exactly zero --- a spurious claim of precision. Each
    session instead draws its own noise realisation from its session seed, so
    the across-session spread is a spread over noise realisations, which is the
    variability a reader of the table actually needs to know about.
    """
    out: Dict[str, object] = {"noise_seed": ACTIVE_SEED, "levels": list(SNR_SWEEP_LEVELS)}
    for snr in SNR_SWEEP_LEVELS:
        image, centre = _build_fixture(dict(FIXTURE_COMPACT, noise_snr=snr, seed=ACTIVE_SEED))
        profiles = {
            label: fit_image(image, config=cfg)["isophotes"] for label, cfg in _lazy_pair_configs(centre).items()
        }
        out[f"snr={snr:g}"] = _geometry_difference(profiles["lazy"], profiles["classical"])
    return out


def bench_interpolation() -> Dict[str, object]:
    """Sections 1.3.2, 1.3.3 and 1.6.5: what the default cubic read costs.

    A cubic read costs more than a bilinear one in two places: once per image,
    the spline prefilter that turns the pixels into B-spline coefficients
    (``sampling.prepare_sampling_image``, the step the driver runs, proportional
    to the image area), and on every ring, a 4 x 4 instead of a 2 x 2 pixel
    footprint per sample. The whole-fit ratio carries both, so the prefilter is
    timed on its own as well, on the compact fixture the fits use and on the
    wide fixture of the ``maxsma`` block, whose 5.76 megapixels give the cleaner
    per-area figure. "Bare" fits skip the higher harmonics
    (``compute_deviations=False``), which is where the reads weigh most.
    """
    from isoster.sampling import prepare_sampling_image

    image, centre = _build_fixture(FIXTURE_COMPACT)
    wide_image, _ = _build_fixture(FIXTURE_WIDE)
    configs = {
        "cubic_harmonics": _config(centre, maxsma=120.0),
        "bilinear_harmonics": _config(centre, maxsma=120.0, sampling_interpolation="bilinear"),
        "cubic_bare": _config(centre, maxsma=120.0, compute_deviations=False),
        "bilinear_bare": _config(centre, maxsma=120.0, compute_deviations=False, sampling_interpolation="bilinear"),
    }
    calls: Dict[str, Callable[[], object]] = {
        label: (lambda c=cfg: fit_image(image, config=c)) for label, cfg in configs.items()
    }
    calls["prefilter_compact"] = lambda: prepare_sampling_image(image, "cubic")
    calls["prefilter_wide"] = lambda: prepare_sampling_image(wide_image, "cubic")
    timings = _time_interleaved(calls)

    out: Dict[str, object] = dict(timings)
    out["cubic_over_bilinear_harmonics"] = _ratio(timings["cubic_harmonics"], timings["bilinear_harmonics"])
    out["cubic_over_bilinear_bare"] = _ratio(timings["cubic_bare"], timings["bilinear_bare"])
    for label, array in (("compact", image), ("wide", wide_image)):
        megapixels = array.size / 1e6
        out[f"prefilter_{label}_image_px"] = list(array.shape)
        out[f"prefilter_{label}_ms_per_megapixel"] = round(
            float(timings[f"prefilter_{label}"]["median_ms"]) / megapixels, 3
        )
    return out


def bench_ea_isofit() -> Dict[str, object]:
    """Section 1.4.1.4: eccentric anomaly and ISOFIT are separable costs."""
    image, centre = _build_fixture(FIXTURE_COMPACT)
    configs = {
        "default_phi_posthoc": _config(centre, maxsma=120.0),
        "eccentric_anomaly_only": _config(centre, maxsma=120.0, use_eccentric_anomaly=True),
        "isofit_in_loop_only": _config(centre, maxsma=120.0, simultaneous_harmonics=True, isofit_mode="in_loop"),
        "eccentric_anomaly_plus_isofit": _config(
            centre, maxsma=120.0, use_eccentric_anomaly=True, simultaneous_harmonics=True, isofit_mode="in_loop"
        ),
    }
    timings = _time_interleaved({label: (lambda c=cfg: fit_image(image, config=c)) for label, cfg in configs.items()})
    baseline = timings["default_phi_posthoc"]
    out: Dict[str, object] = {}
    for label, entry in timings.items():
        entry = dict(entry)
        entry["ratio_to_default"] = _ratio(timings[label], baseline)
        out[label] = entry
    return out


def bench_multiband_bands() -> Dict[str, object]:
    """Section 1.6.5: the default multi-band fit against the number of bands.

    Times the whole fit a user runs, ``fit_image_multiband`` with the default
    ``IsosterConfigMB`` (and the same ellipse, SMA range and harmonic orders as
    the single-band ``_config``), on ``B`` copies of the compact fixture that
    differ only in their noise realisation. OLS fits pass no variance maps; WLS
    fits pass each band the fixture's own noise variance. The single-band
    ``fit_image`` of the first band's image is timed in the same interleaved set,
    as the reference a joint fit is compared with.

    What runs: after 1.7.0 the whole loop of a ring is one compiled call
    (``ring_loop_mb.joint_ring_loop``), built on the iteration described next, which
    ran on its own before. Since 1.5.1 every iteration of the default fit (joint intercepts,
    shared validity) is one compiled call, ``numba_kernels_mb.joint_ring_iteration``,
    which reads the ring in all bands, clips, and accumulates the ``(B + 4)``
    normal equations sample by sample, so its cost per iteration is linear in
    ``B`` plus one small ``(B + 4) x (B + 4)`` solve. Since 1.6.0 (``c2c8856``)
    every iteration, the first included, solves in geometry steps with per-band
    gradients measured on the ring's starting ellipse; no iteration uses the
    shared-amplitude form. The separate solver
    ``fit_first_and_second_harmonics_joint``, which the first version of this
    block (``joint_solve_bands``) timed on its own, now runs only where the
    compiled call does not: decoupled intercepts
    (``fit_per_band_intens_jointly=False``, which the median integrator
    requires), no Numba, and an iteration the compiled call hands back. It is not timed here.

    Every band is prefiltered for the cubic read, so the fit carries ``B``
    prefilters of the 900 x 900 image (see ``bench_interpolation``).
    """
    import warnings

    from isoster.multiband import IsosterConfigMB, fit_image_multiband

    images = []
    centre = 0.0
    for band_index in range(max(MULTIBAND_BAND_COUNTS)):
        band_image, centre = _build_fixture(dict(FIXTURE_COMPACT, seed=int(FIXTURE_COMPACT["seed"]) + band_index))
        images.append(band_image)
    noise_sigma = float(FIXTURE_COMPACT["I_e"]) / float(FIXTURE_COMPACT["noise_snr"])
    variance = np.full_like(images[0], noise_sigma**2)
    single_config = _config(centre, maxsma=120.0)

    def multiband_config(n_bands: int) -> IsosterConfigMB:
        bands = [f"b{index}" for index in range(n_bands)]
        return IsosterConfigMB(
            bands=bands,
            reference_band=bands[0],
            sma0=10.0,
            maxsma=120.0,
            x0=centre,
            y0=centre,
            eps=0.3,
            pa=0.5,
            compute_deviations=True,
            harmonic_orders=[3, 4],
        )

    calls: Dict[str, Callable[[], object]] = {
        "single_band_ols": lambda: fit_image(images[0], config=single_config),
        "single_band_wls": lambda: fit_image(images[0], config=single_config, variance_map=variance),
    }
    for n_bands in MULTIBAND_BAND_COUNTS:
        cfg = multiband_config(n_bands)
        calls[f"ols_B={n_bands}"] = lambda c=cfg, n=n_bands: fit_image_multiband(images[:n], config=c)
        calls[f"wls_B={n_bands}"] = lambda c=cfg, n=n_bands: fit_image_multiband(
            images[:n], config=c, variance_maps=[variance] * n
        )

    # The default configuration is supported and does not warn; a UserWarning
    # (an experimental mode, a delegation to the single-band fit) would mean the
    # block times something other than the default fit. Checked once per arm
    # before timing, so a warning cannot end a long run part-way through.
    for label, call in calls.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        user_warnings = [str(item.message) for item in caught if issubclass(item.category, UserWarning)]
        if user_warnings:
            raise RuntimeError(f"{label} warned, so it is not the default fit: {user_warnings[0][:200]}")
    timings = _time_interleaved(calls, repeats=7)

    out: Dict[str, object] = {"band_counts": list(MULTIBAND_BAND_COUNTS), "image_px": list(images[0].shape)}
    for mode in ("ols", "wls"):
        single = timings[f"single_band_{mode}"]
        block: Dict[str, object] = {"single_band": dict(single)}
        previous = None
        for n_bands in MULTIBAND_BAND_COUNTS:
            entry = dict(timings[f"{mode}_B={n_bands}"])
            if previous is not None:
                entry["ratio_to_previous"] = _ratio(timings[f"{mode}_B={n_bands}"], previous)
            # Cost per band against one single-band fit: below 1 means a joint
            # fit of B bands is cheaper than B separate single-band fits.
            entry["per_band_over_single_band"] = round(
                float(entry["median_ms"]) / n_bands / float(single["median_ms"]), 4
            )
            block[f"B={n_bands}"] = entry
            previous = timings[f"{mode}_B={n_bands}"]
        out[mode] = block
    return out


def bench_maxsma() -> Dict[str, object]:
    """Section 1.6.5: rings grow logarithmically; sampling work does not.

    Uses the wide fixture so that every ring out to 400 px still converges. The
    stop-code and iteration summary is reported alongside, because a block of
    outer rings failing early would make the fit cheap for a reason unrelated to
    the scaling question. The sampling totals are *instrumented* --- counted from
    the actual reads, which include every iteration and the extra rings read for
    gradients --- rather than inferred from one nominal pass per output ring,
    which undercounts by a large factor.

    Three kinds of read are counted, because the default fit reads its rings
    where a wrapper around the reference read cannot see them (the fitted rings
    since 1.4.1, the gradient rings in the versions after 1.7.0):

    - ``compiled_reads``: calls of ``numba_kernels.ring_iteration``, the compiled
      iteration that reads, clips and fits a ring in one call. Its points are
      taken from its own return value (element 3, the usable samples read before
      clipping), so no read is inferred.
    - ``comparison_reads``: calls of ``numba_kernels.read_clipped_ring_samples``,
      the compiled read of the gradient rings and of the centred harmonic
      gradient. It returns the samples left after clipping, so the points are
      counted by a second, unclipped read of the same ring (this pass is not
      timed). Zero on versions without that routine.
    - ``reference_reads``: calls of ``sampling.extract_isophote_data``, which the
      fit uses for any ring the compiled calls do not take or hand back (up to
      1.7.0 also for every gradient ring). Its points are the usable samples it
      returns, the same quantity.

    ``sampling_calls`` and ``sampled_points`` are the sums. The first version of
    this block wrapped only ``extract_isophote_data``; on 1.4.1 and later it
    therefore missed every compiled read (169 reads instead of 579 at 100 px on
    isoster 1.7.0). An iteration whose compiled call raises is counted as a
    compiled read without points, and its redo as a reference read.
    """
    import isoster.fitting as fitting_module

    image, centre = _build_fixture(FIXTURE_WIDE)
    configs = {f"maxsma={value:g}": _config(centre, maxsma=value) for value in (100.0, 200.0, 400.0)}

    original_read = fitting_module.extract_isophote_data
    original_kernel = fitting_module.ring_iteration
    original_comparison = getattr(fitting_module, "read_clipped_ring_samples", None)
    original_loop = getattr(fitting_module, "ring_loop", None)
    tally: Counter = Counter()

    def counted_read(*args, **kwargs):
        data = original_read(*args, **kwargs)
        tally["reference_reads"] += 1
        tally["reference_points"] += int(np.size(data.intens))
        return data

    def counted_kernel(*args, **kwargs):
        tally["compiled_reads"] += 1
        kernel_result = original_kernel(*args, **kwargs)
        tally["compiled_points"] += int(kernel_result[3])
        return kernel_result

    def counted_comparison(*args):
        tally["comparison_reads"] += 1
        tally["comparison_points"] += int(np.size(original_comparison(*args[:-1], 0)[0]))
        return original_comparison(*args)

    out: Dict[str, object] = {"fixture": "wide", "compiled_iteration_available": original_kernel is not None}
    for label, cfg in configs.items():
        fitting_module.extract_isophote_data = counted_read
        # The compiled loop reads its rings out of sight of these counters; the Python
        # loop reads the same ones.
        fitting_module.ring_loop = None
        if original_kernel is not None:
            fitting_module.ring_iteration = counted_kernel
        if original_comparison is not None:
            fitting_module.read_clipped_ring_samples = counted_comparison
        tally.clear()
        try:
            result = fit_image(image, config=cfg)
        finally:
            fitting_module.extract_isophote_data = original_read
            fitting_module.ring_iteration = original_kernel
            fitting_module.ring_loop = original_loop
            if original_comparison is not None:
                fitting_module.read_clipped_ring_samples = original_comparison
        sampling = dict(tally)

        isophotes = [iso for iso in result["isophotes"] if iso.get("sma")]
        iterations = [int(iso.get("niter") or 0) for iso in isophotes]
        out[label] = {
            "n_isophotes": len(isophotes),
            "stop_codes": dict(Counter(int(iso["stop_code"]) for iso in isophotes)),
            "median_iterations": statistics.median(iterations) if iterations else None,
            "total_iterations": sum(iterations),
            "sampling_calls": sum(sampling.get(f"{kind}_reads", 0) for kind in ("compiled", "comparison", "reference")),
            "sampled_points": sum(
                sampling.get(f"{kind}_points", 0) for kind in ("compiled", "comparison", "reference")
            ),
            "compiled_reads": sampling.get("compiled_reads", 0),
            "compiled_points": sampling.get("compiled_points", 0),
            "comparison_reads": sampling.get("comparison_reads", 0),
            "comparison_points": sampling.get("comparison_points", 0),
            "reference_reads": sampling.get("reference_reads", 0),
            "reference_points": sampling.get("reference_points", 0),
        }

    timings = _time_interleaved({label: (lambda c=cfg: fit_image(image, config=c)) for label, cfg in configs.items()})
    for label in configs:
        out[label].update(timings[label])  # type: ignore[union-attr]
    return out


_COLD_START_CHILD = r"""
import json, sys, time
sys.path.insert(0, {repo!r})
t0 = time.perf_counter()
import numpy as np
from isoster import fit_image
from isoster.config import IsosterConfig
import_s = time.perf_counter() - t0

rng = np.random.default_rng(0)
yy, xx = np.indices((200, 200))
image = 100.0 * np.exp(-np.hypot(yy - 100, xx - 100) / 30.0) + rng.normal(0, 0.1, (200, 200))
cfg = IsosterConfig(sma0=10.0, maxsma=60.0, x0=100.0, y0=100.0)

t = time.perf_counter(); fit_image(image, config=cfg); first_s = time.perf_counter() - t
t = time.perf_counter(); fit_image(image, config=cfg); second_s = time.perf_counter() - t
print(json.dumps({{"import_s": import_s, "first_fit_s": first_s, "second_fit_s": second_s}}))
"""


def bench_cold_start() -> Dict[str, object]:
    """Sections 1.3.2 / 1.6.5: import, cache load, and actual compilation.

    Three different costs get conflated as "the JIT cost", and they call for
    different responses. Running the child process against an empty
    ``NUMBA_CACHE_DIR`` is the only way to observe genuine compilation: with a
    populated cache, first dispatch merely loads objects from disk, which is
    much cheaper and is what a user sees on every run *after* the first.

    Unlike the in-process blocks this one cannot be batched — each observation
    costs a whole interpreter start — so it takes independent empty/populated
    *pairs* instead, and reports the same median-and-IQR summary over them.
    ``COLD_START_PAIRS`` is small, so treat these as one-significant-figure
    quantities.
    """
    child = _COLD_START_CHILD.format(repo=str(REPO_ROOT))

    def run(cache_dir: str) -> Dict[str, float]:
        env = dict(os.environ)
        env["NUMBA_CACHE_DIR"] = cache_dir
        proc = subprocess.run(
            [sys.executable, "-c", child], capture_output=True, text=True, cwd=str(REPO_ROOT), env=env
        )
        if proc.returncode != 0:
            raise RuntimeError(f"cold-start child failed: {proc.stderr[-2000:]}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    imports_ms: List[float] = []
    compile_ms: List[float] = []
    cache_load_ms: List[float] = []
    startup_ms: List[float] = []
    pairs: List[Dict[str, object]] = []

    for _ in range(COLD_START_PAIRS):
        with tempfile.TemporaryDirectory() as cache_dir:
            fresh = run(cache_dir)  # empty cache: compiles
            warm = run(cache_dir)  # same dir, now populated: loads
        pairs.append({"fresh": fresh, "warm": warm})
        imports_ms.append(warm["import_s"] * 1e3)
        compile_ms.append((fresh["first_fit_s"] - warm["first_fit_s"]) * 1e3)
        cache_load_ms.append((warm["first_fit_s"] - warm["second_fit_s"]) * 1e3)
        # The whole one-time cost an empty-cache process pays above its own
        # steady state. This is *not* ``compilation`` as decomposed above:
        # that term is measured against the warm first fit, so it nets off a
        # cache load the fresh run never performs. Anything comparing the
        # compiled path against one that neither compiles nor loads a cache --
        # the NumPy fallback -- needs this total, not the component.
        startup_ms.append((fresh["first_fit_s"] - warm["second_fit_s"]) * 1e3)

    return {
        "import": _summarize(imports_ms),
        "compilation": _summarize(compile_ms),
        "cache_load": _summarize(cache_load_ms),
        "empty_cache_startup": _summarize(startup_ms),
        "pairs": pairs,
        "note": (
            "compilation is the extra first-fit cost against an empty cache; "
            "cache_load is the extra first-fit cost once the cache exists. Only "
            "the former is compilation, and it recurs whenever the cache is "
            "invalidated (a Numba or ISOSTER upgrade), not only at first install."
        ),
    }


_NUMBA_FALLBACK_CHILD = r"""
import json, statistics, sys, time
sys.path.insert(0, {repo!r})
import numpy as np
from isoster import fit_image
from isoster.config import IsosterConfig
from isoster.numba_kernels import check_numba_available

rng = np.random.default_rng(0)
yy, xx = np.indices((200, 200))
image = 100.0 * np.exp(-np.hypot(yy - 100, xx - 100) / 30.0) + rng.normal(0, 0.1, (200, 200))
cfg = IsosterConfig(sma0=10.0, maxsma=60.0, x0=100.0, y0=100.0)

fit_image(image, config=cfg)  # warm up: compile or first-touch, not measured
samples = []
for _ in range({repeats}):
    t = time.perf_counter(); fit_image(image, config=cfg); samples.append(time.perf_counter() - t)
print(json.dumps({{"numba_available": bool(check_numba_available()),
                  "median_fit_s": statistics.median(samples),
                  "raw_s": samples}}))
"""


def bench_numba_fallback() -> Dict[str, object]:
    """Section 1.6.5: when the pure-NumPy fallback is the cheaper choice.

    Every Numba kernel has a NumPy fallback, reachable by setting
    ``NUMBA_DISABLE_JIT=1``. It skips compilation but runs the hot kernels
    slower, so which is cheaper depends on how many fits the process performs.
    The draft advises on that trade-off, and the advice needs the break-even
    point rather than an intuition about it.

    Both arms are *steady-state* medians, taken after a warm-up fit, so this
    measures the ongoing penalty rather than the start-up cost --- the start-up
    cost is what ``cold_start`` measures, and the break-even below combines the
    two. Both run in child processes because the fallback is selected from the
    environment at import time.

    ``numba_available`` is reported for each arm and checked: if the fallback
    arm were to keep using the compiled kernels the penalty would come out at
    zero, and a zero penalty is indistinguishable from a fast fallback.

    The two arms are visited in a **shuffled order** within each paired
    observation, for the same reason the in-process blocks interleave: the
    penalty is a small difference between two timings, so an arm that always
    ran second would absorb any thermal or background-load drift and report it
    as a property of the fallback. Running both arms once each and always in
    the same order --- as the first version of this block did --- cannot
    distinguish the two.

    The pairing is then carried through the *analysis*: the penalty and the
    slowdown are formed within each observation and only then reduced to a
    median. Taking each arm's median first and subtracting them afterwards
    would throw away the very drift cancellation the pairing was arranged to
    buy, since the two marginal medians can come from different observations.

    Every child's raw repetitions are retained in the returned record, not just
    its median, because the draft claims that of the harness as a whole.
    """
    repeats = 7
    observations = 3

    def run(disable_jit: bool) -> Dict[str, object]:
        env = dict(os.environ)
        env["NUMBA_DISABLE_JIT"] = "1" if disable_jit else "0"
        child = _NUMBA_FALLBACK_CHILD.format(repo=str(REPO_ROOT), repeats=repeats)
        proc = subprocess.run(
            [sys.executable, "-c", child], capture_output=True, text=True, cwd=str(REPO_ROOT), env=env
        )
        if proc.returncode != 0:
            raise RuntimeError(f"numba-fallback child failed: {proc.stderr[-2000:]}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    rng = np.random.default_rng(ACTIVE_SEED)
    records: List[Dict[str, object]] = []

    for _ in range(observations):
        order = [str(arm) for arm in rng.permutation(["compiled", "fallback"])]
        arms: Dict[str, Dict[str, object]] = {}
        for arm in order:
            result = run(disable_jit=(arm == "fallback"))
            if arm == "compiled" and not result["numba_available"]:
                raise RuntimeError("the compiled arm reported Numba unavailable; there is nothing to compare against")
            if arm == "fallback" and result["numba_available"]:
                raise RuntimeError(
                    "NUMBA_DISABLE_JIT=1 did not select the NumPy fallback; the penalty would read as zero"
                )
            arms[arm] = result

        compiled_i = float(arms["compiled"]["median_fit_s"])
        fallback_i = float(arms["fallback"]["median_fit_s"])
        records.append(
            {
                "arm_order": order,
                # Whole child results, raw repetitions included.
                "compiled": arms["compiled"],
                "fallback": arms["fallback"],
                "penalty_s": fallback_i - compiled_i,
                "slowdown": fallback_i / compiled_i if compiled_i else None,
            }
        )

    # Paired reductions: formed within an observation, then reduced.
    penalty_s = statistics.median([float(record["penalty_s"]) for record in records])
    slowdown = statistics.median([float(record["slowdown"]) for record in records])
    # Reported for orientation only. The penalty is *not* their difference,
    # and quoting these as though it were would reintroduce the unpaired
    # comparison the observations above were arranged to avoid.
    compiled_s = statistics.median([float(record["compiled"]["median_fit_s"]) for record in records])
    fallback_s = statistics.median([float(record["fallback"]["median_fit_s"]) for record in records])

    return {
        "compiled_fit_s": round(compiled_s, 6),
        "fallback_fit_s": round(fallback_s, 6),
        "fallback_penalty_s": round(penalty_s, 6),
        "fallback_slowdown": round(slowdown, 3),
        "repeats": repeats,
        "observations": records,
        "n_observations": len(records),
        "note": (
            "steady-state timings after a warm-up fit, on the same 200x200 "
            "fixture the cold_start block uses, over paired observations whose "
            "arm order is shuffled. fallback_penalty_s and fallback_slowdown "
            "are medians of the *per-observation* paired differences and "
            "ratios; compiled_fit_s and fallback_fit_s are per-arm medians "
            "given for orientation and are not the terms of that comparison. "
            "The break-even fit count is derived across sessions against "
            "cold_start's empty_cache_startup -- the compiled path's whole "
            "excess over steady state, since a fallback process neither "
            "compiles nor loads a cache."
        ),
    }


BLOCKS: Dict[str, Callable[[], Dict[str, object]]] = {
    "lazy_gradient": bench_lazy_gradient,
    "snr_sweep": bench_snr_sweep,
    "interpolation": bench_interpolation,
    "ea_isofit": bench_ea_isofit,
    "multiband_bands": bench_multiband_bands,
    "maxsma": bench_maxsma,
    "cold_start": bench_cold_start,
    "numba_fallback": bench_numba_fallback,
}


def _environment() -> Dict[str, object]:
    try:
        import numba

        numba_version = numba.__version__
    except ImportError:
        numba_version = None

    try:
        config = np.__config__.show(mode="dicts")  # type: ignore[call-arg]
        blas = {name: info.get("name") for name, info in config.get("Build Dependencies", {}).items()}
    except Exception:
        blas = {"note": "numpy build configuration unavailable"}

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "numba": numba_version,
        "blas": blas,
        "repeats": REPEATS,
        "min_batch_seconds": MIN_BATCH_SECONDS,
        "fixture_compact": FIXTURE_COMPACT,
        "fixture_wide": FIXTURE_WIDE,
    }


def _git(*args: str) -> str | None:
    """Output of one git command in the repository, or None if git cannot answer."""
    try:
        proc = subprocess.run(["git", *args], capture_output=True, text=True, cwd=str(REPO_ROOT), check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return proc.stdout.strip()


def _isoster_identity() -> Dict[str, str]:
    """The version and the import path of the isoster this process runs."""
    import isoster

    return {"isoster_version": isoster.__version__, "isoster_file": str(Path(isoster.__file__).resolve())}


def _machine_model() -> str:
    """The hardware model (``hw.model`` on macOS), else the processor type."""
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "hw.model"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.machine()


def _load_snapshot() -> Dict[str, object]:
    """Load average and the busiest processes, for judging whether a run was disturbed.

    Only the command's base name is kept for each process, which names a job
    without recording where it lives.
    """
    snapshot: Dict[str, object] = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "load_average_1_5_15_min": [round(value, 2) for value in os.getloadavg()],
    }
    try:
        listing = subprocess.run(
            ["ps", "-Ao", "pcpu=,etime=,comm=", "-r"], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        busiest = []
        for line in listing[:8]:
            parts = line.split(None, 2)
            if len(parts) == 3:
                busiest.append({"pcpu": float(parts[0]), "elapsed": parts[1], "command": Path(parts[2]).name})
        snapshot["busiest_processes"] = busiest
    except (OSError, subprocess.CalledProcessError, ValueError):
        snapshot["busiest_processes"] = None
    return snapshot


def _provenance() -> Dict[str, object]:
    """What ran, where and when: the version stamp every results file carries.

    ``package_commit`` is the last commit on the first-parent history of HEAD
    that changed ``isoster/``, so on a branch whose package is frozen at a
    merge it names that merge. ``package_dirty`` and ``scripts_dirty`` say
    whether either tree differed from HEAD when the run started.
    """
    identity = _isoster_identity()
    isoster_file = Path(identity["isoster_file"])
    try:
        identity["isoster_file"] = str(isoster_file.relative_to(REPO_ROOT))
    except ValueError:
        pass
    return {
        **identity,
        "git_head": _git("rev-parse", "--short", "HEAD"),
        "package_commit": _git("log", "-1", "--first-parent", "--format=%h", "HEAD", "--", "isoster/"),
        "package_dirty": bool(_git("status", "--porcelain", "--", "isoster/")),
        "scripts_dirty": bool(_git("status", "--porcelain", "--", "benchmarks/draft_timings/")),
        "date": datetime.now().astimezone().date().isoformat(),
        "machine_model": _machine_model(),
        "cpu_count": os.cpu_count(),
        "load_start": _load_snapshot(),
    }


def _collect_ratio(sessions: List[Dict[str, object]], path: Sequence[str]) -> Dict[str, object] | None:
    """Pull one ratio's median out of every session and summarise the spread."""
    values: List[float] = []
    for session in sessions:
        node: object = session
        for key in path:
            if not isinstance(node, dict) or key not in node:
                node = None
                break
            node = node[key]
        if isinstance(node, (int, float)):
            values.append(float(node))
    if len(values) < 2:
        return None
    ordered = sorted(values)
    if len(ordered) >= 4:
        quartiles = statistics.quantiles(ordered, n=4)
        q1, q3 = quartiles[0], quartiles[2]
    else:
        q1, q3 = ordered[0], ordered[-1]
    return {
        "n_sessions": len(ordered),
        "min": round(ordered[0], 4),
        "q1": round(q1, 4),
        "median": round(statistics.median(ordered), 4),
        "q3": round(q3, 4),
        "max": round(ordered[-1], 4),
        "values": [round(v, 4) for v in ordered],
    }


def _run_session_subprocess(seed: int, selected: Sequence[str]) -> Dict[str, object]:
    """Run one session in a fresh interpreter, with its own arm ordering.

    Repeating the blocks inside one process would share the imported modules,
    the module-level state and every warmed-up allocator, which is much of what
    makes two runs agree. This does not buy a cold *page* cache — that is
    machine-wide — nor a reset thermal state, so the isolation is of process
    state only.
    """
    argv = [sys.executable, str(Path(__file__).resolve()), "--json-only", "--seed", str(seed)]
    if len(selected) == 1:
        argv += ["--only", selected[0]]
    proc = subprocess.run(argv, capture_output=True, text=True, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"session (seed={seed}) failed: {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    global ACTIVE_SEED

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=sorted(BLOCKS), help="Run a single block.")
    parser.add_argument(
        "--sessions",
        type=int,
        default=1,
        help=(
            "Run this many sessions, each in its own interpreter and with its "
            "own arm-ordering seed. Ratios that vary between runs can only be "
            "characterised this way: repeating blocks inside one process shares "
            "the Python imports, module state, warmed allocators and arm "
            "ordering that make two measurements agree. Use enough sessions to "
            "report a median and an interquartile range -- three is too few, and "
            "produces an interval that moves between attempts."
        ),
    )
    parser.add_argument("--seed", type=int, default=ORDER_SEED, help="Arm-ordering seed for this session.")
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Emit only the results JSON on stdout (used for child sessions).",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help=(
            "Promote this run to reference_timings.json, the committed archive "
            "the manuscript's numbers are drawn from. Requires all blocks and at "
            "least "
            f"{ARCHIVE_MIN_SESSIONS} sessions, so a partial or single-session run "
            "cannot replace the canonical evidence by accident."
        ),
    )
    parser.add_argument(
        "--reaggregate",
        type=Path,
        help=(
            "Recompute the across-session summaries from an existing archive's "
            "stored per-session results and rewrite it. Adds new aggregates "
            "without re-timing anything."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Folder for timings.json (default: outputs/benchmark_draft_timings).",
    )
    args = parser.parse_args()

    if args.reaggregate is not None:
        payload = json.loads(args.reaggregate.read_text())
        payload["across_sessions"] = _aggregate(payload.get("sessions", []))
        args.reaggregate.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload["across_sessions"], indent=2))
        print(f"\n[draft-timings] reaggregated {args.reaggregate}")
        return

    ACTIVE_SEED = args.seed
    selected = [args.only] if args.only else list(BLOCKS)

    # Child session: its own blocks and the identity of the isoster it imported,
    # which the parent compares across sessions.
    if args.json_only:
        session: Dict[str, object] = {"seed": args.seed, **_isoster_identity()}
        started = time.perf_counter()
        for name in selected:
            session[name] = BLOCKS[name]()
        session["elapsed_s"] = round(time.perf_counter() - started, 1)
        print(json.dumps(session))
        return

    provenance = _provenance()
    identity = _isoster_identity()
    print(f"[draft-timings] isoster {identity['isoster_version']} from {identity['isoster_file']}", flush=True)
    print(
        f"[draft-timings] git HEAD {provenance['git_head']}, package commit {provenance['package_commit']} "
        f"(package dirty: {provenance['package_dirty']}, scripts dirty: {provenance['scripts_dirty']})",
        flush=True,
    )
    print(f"[draft-timings] load average at start {provenance['load_start']['load_average_1_5_15_min']}", flush=True)

    if args.archive:
        problems = []
        if args.only:
            problems.append(f"--only {args.only} runs one block; the archive must contain all of them")
        if args.sessions < ARCHIVE_MIN_SESSIONS:
            problems.append(
                f"--sessions {args.sessions} is below the {ARCHIVE_MIN_SESSIONS} the archive requires; "
                "fewer sessions do not pin the medians and quartiles the draft quotes"
            )
        if provenance["package_dirty"] or provenance["scripts_dirty"]:
            problems.append(
                "isoster/ or benchmarks/draft_timings/ has uncommitted changes; commit them so that the "
                "recorded commits are the code that ran"
            )
        if problems:
            raise SystemExit(
                "refusing to overwrite the committed archive:\n  - "
                + "\n  - ".join(problems)
                + "\n\nRun without --archive to write only the scratch results."
            )

    # Every session runs in its own interpreter, a single one included, so a
    # one-session run measures exactly what one session of an archive run does.
    started = time.perf_counter()
    sessions: List[Dict[str, object]] = []
    for index in range(max(1, args.sessions)):
        seed = args.seed + index
        print(f"[draft-timings] session {index + 1}/{args.sessions} (seed={seed}) ...", flush=True)
        session = _run_session_subprocess(seed, selected)
        if session.get("isoster_file") != identity["isoster_file"] or (
            session.get("isoster_version") != identity["isoster_version"]
        ):
            raise RuntimeError(
                f"session {index + 1} imported isoster {session.get('isoster_version')} from "
                f"{session.get('isoster_file')}, not the parent's {identity['isoster_version']} from "
                f"{identity['isoster_file']}"
            )
        # Checked against the absolute path above; stored as the provenance
        # block stores it (relative to the repository when inside it).
        session["isoster_file"] = provenance["isoster_file"]
        print(f"[draft-timings]   took {session.get('elapsed_s')} s", flush=True)
        sessions.append(session)

    provenance["load_end"] = _load_snapshot()
    provenance["elapsed_s"] = round(time.perf_counter() - started, 1)
    provenance["n_sessions"] = len(sessions)
    print(
        f"[draft-timings] {len(sessions)} session(s) in {provenance['elapsed_s']} s; load average at end "
        f"{provenance['load_end']['load_average_1_5_15_min']}",
        flush=True,
    )

    results: Dict[str, object] = {"provenance": provenance, "environment": _environment(), "sessions": sessions}
    results.update(sessions[0])
    if len(sessions) > 1:
        across = _aggregate(sessions)
        results["across_sessions"] = across
        print(json.dumps(across, indent=2))
    _write(results, archive=args.archive, output_dir=args.output_dir)


def _maxsma_step_ratios(sessions: Sequence[Dict[str, object]], lo: str, hi: str) -> List[float]:
    """Per-session wall-time ratio between two ``maxsma`` settings."""
    out: List[float] = []
    for session in sessions:
        block = session.get("maxsma")
        if not isinstance(block, dict):
            continue
        try:
            out.append(float(block[hi]["median_ms"]) / float(block[lo]["median_ms"]))
        except (KeyError, TypeError, ZeroDivisionError):
            continue
    return out


def _summarize_values(values: Sequence[float], digits: int = 4) -> Dict[str, object] | None:
    """Median and quartiles across sessions.

    ``digits`` exists because the default rounding is chosen for ratios of order
    one; the accuracy sweep reports quantities down to ~1e-4, which four decimal
    places would flatten to one digit or to zero.
    """
    if len(values) < 2:
        return None
    ordered = sorted(values)
    if len(ordered) >= 4:
        quartiles = statistics.quantiles(ordered, n=4)
        q1, q3 = quartiles[0], quartiles[2]
    else:
        q1, q3 = ordered[0], ordered[-1]
    return {
        "n_sessions": len(ordered),
        "min": round(ordered[0], digits),
        "q1": round(q1, digits),
        "median": round(statistics.median(ordered), digits),
        "q3": round(q3, digits),
        "max": round(ordered[-1], digits),
        "values": [round(v, digits) for v in ordered],
    }


def _aggregate(sessions: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Across-session summaries for every ratio the draft quotes."""
    across = {
        "lazy_gradient_runtime_ratio": _collect_ratio(
            sessions, ("lazy_gradient", "runtime_ratio_vs_classical", "median")
        ),
        "ea_isofit_ratio": _collect_ratio(
            sessions, ("ea_isofit", "eccentric_anomaly_plus_isofit", "ratio_to_default", "median")
        ),
        "ea_only_ratio": _collect_ratio(
            sessions, ("ea_isofit", "eccentric_anomaly_only", "ratio_to_default", "median")
        ),
        "isofit_only_ratio": _collect_ratio(
            sessions, ("ea_isofit", "isofit_in_loop_only", "ratio_to_default", "median")
        ),
        # What the default cubic read costs against the bilinear one, and its
        # one-time prefilter.
        "interpolation_cubic_over_bilinear_harmonics": _collect_ratio(
            sessions, ("interpolation", "cubic_over_bilinear_harmonics", "median")
        ),
        "interpolation_cubic_over_bilinear_bare": _collect_ratio(
            sessions, ("interpolation", "cubic_over_bilinear_bare", "median")
        ),
        "prefilter_compact_ms": _collect_ratio(sessions, ("interpolation", "prefilter_compact", "median_ms")),
        "prefilter_wide_ms": _collect_ratio(sessions, ("interpolation", "prefilter_wide", "median_ms")),
        "prefilter_wide_ms_per_megapixel": _collect_ratio(
            sessions, ("interpolation", "prefilter_wide_ms_per_megapixel")
        ),
        # The default multi-band fit against the number of bands: the last
        # doubling, and the cost per band against one single-band fit.
        "multiband_ols_B24_over_B12": _collect_ratio(
            sessions, ("multiband_bands", "ols", "B=24", "ratio_to_previous", "median")
        ),
        "multiband_wls_B24_over_B12": _collect_ratio(
            sessions, ("multiband_bands", "wls", "B=24", "ratio_to_previous", "median")
        ),
        "multiband_ols_per_band_over_single_B3": _collect_ratio(
            sessions, ("multiband_bands", "ols", "B=3", "per_band_over_single_band")
        ),
        "multiband_ols_per_band_over_single_B24": _collect_ratio(
            sessions, ("multiband_bands", "ols", "B=24", "per_band_over_single_band")
        ),
        # Wall-time growth per maxsma doubling. Quoting per-session extremes of
        # these was how a stale three-session range survived into the draft;
        # the median and quartiles are the reproducible summary.
        "maxsma_ratio_100_to_200": _summarize_values(_maxsma_step_ratios(sessions, "maxsma=100", "maxsma=200")),
        "maxsma_ratio_200_to_400": _summarize_values(_maxsma_step_ratios(sessions, "maxsma=200", "maxsma=400")),
        # The two step ratios come from the *same* sessions, so the paired
        # difference -- not the gap between their marginal spreads -- is the
        # quantity with any power. Stored so the draft's paired claim is
        # archive-derived rather than recomputed by hand.
        "maxsma_paired_difference": _paired_difference(sessions),
        # Cold start is measured per session; these pool all of them so the
        # quoted brackets come from an across-session statistic rather than
        # from one session's median plus a guessed margin.
        "cold_start_import_s": _cold_start_across(sessions, "import"),
        "cold_start_compilation_s": _cold_start_across(sessions, "compilation"),
        "cold_start_cache_load_s": _cold_start_across(sessions, "cache_load"),
        # Every cell of the §1.3.2 accuracy table, pooled over the sessions'
        # independent noise realisations.
        "snr_sweep": _snr_sweep_across(sessions),
        # The NumPy fallback's steady-state cost, and the fit count at which
        # paying for compilation starts to win.
        "numba_fallback_slowdown": _collect_ratio(sessions, ("numba_fallback", "fallback_slowdown")),
        "numba_fallback_penalty_s": _collect_ratio(sessions, ("numba_fallback", "fallback_penalty_s")),
        "numba_fallback_break_even_fits": _break_even_fits(sessions),
    }
    return {key: value for key, value in across.items() if value is not None}


SNR_SWEEP_COLUMNS = (
    "median_abs_delta_sigma",
    "max_abs_delta_sigma",
    "max_abs_dx0_px",
    "max_abs_dpa_rad",
)


def _snr_sweep_across(sessions: Sequence[Dict[str, object]]) -> Dict[str, object] | None:
    """Pool each accuracy-table cell across sessions, one summary per cell."""
    out: Dict[str, object] = {}
    for snr in SNR_SWEEP_LEVELS:
        row_key = f"snr={snr:g}"
        row: Dict[str, object] = {}
        for column in SNR_SWEEP_COLUMNS:
            values: List[float] = []
            for session in sessions:
                block = session.get("snr_sweep")
                if isinstance(block, dict) and isinstance(block.get(row_key), dict):
                    values.append(float(block[row_key][column]))  # type: ignore[index]
            summary = _summarize_values(values, digits=8)
            if summary is not None:
                row[column] = summary
        if row:
            out[row_key] = row
    return out or None


def _paired_difference(sessions: Sequence[Dict[str, object]]) -> Dict[str, object] | None:
    """Per-session (200→400 ratio) − (100→200 ratio), with a sign count."""
    first = _maxsma_step_ratios(sessions, "maxsma=100", "maxsma=200")
    second = _maxsma_step_ratios(sessions, "maxsma=200", "maxsma=400")
    if len(first) != len(second) or len(first) < 2:
        return None
    differences = [b - a for a, b in zip(first, second)]
    summary = _summarize_values(differences)
    if summary is None:
        return None
    summary["n_positive"] = sum(1 for value in differences if value > 0)
    return summary


def _break_even_fits(sessions: Sequence[Dict[str, object]]) -> Dict[str, object] | None:
    """How many fits a process must run before compiling beats the fallback.

    Compiling costs a one-off ``C`` and then saves ``P`` on every fit relative
    to the NumPy fallback, so after ``n`` fits it is ahead once ``n > C / P``.
    Both terms are measured in the *same* session --- the start-up cost by
    ``cold_start``, the per-fit penalty by ``numba_fallback`` --- because they
    are the two halves of one comparison and mixing sessions would pair a fast
    machine's compile with a slow machine's fit.

    ``C`` is ``empty_cache_startup``, not the ``compilation`` component. A
    fallback process compiles nothing *and* loads no cached objects, so what it
    avoids is the compiled path's entire excess over steady state. Using the
    compilation component instead nets off a cache load that the empty-cache
    run never performs, and understates the crossing point by about a quarter.
    """
    values: List[float] = []
    for session in sessions:
        cold = session.get("cold_start")
        fallback = session.get("numba_fallback")
        if not isinstance(cold, dict) or not isinstance(fallback, dict):
            continue
        try:
            startup_s = float(cold["empty_cache_startup"]["median_ms"]) / 1000.0
            penalty_s = float(fallback["fallback_penalty_s"])
        except (KeyError, TypeError):
            continue
        # A non-positive penalty means the fallback was not slower in that
        # session, so there is no crossing point to report rather than an
        # infinite or negative one.
        if penalty_s > 0 and startup_s > 0:
            values.append(startup_s / penalty_s)
    return _summarize_values(values, digits=1)


def _cold_start_across(sessions: Sequence[Dict[str, object]], component: str) -> Dict[str, object] | None:
    """Pool one cold-start component's per-session medians, in seconds."""
    values: List[float] = []
    for session in sessions:
        block = session.get("cold_start")
        if isinstance(block, dict) and component in block:
            values.append(float(block[component]["median_ms"]) / 1000.0)
    return _summarize_values(values)


ARCHIVE_PATH = Path(__file__).resolve().parent / "reference_timings.json"


def _write(results: Dict[str, object], archive: bool = False, output_dir: Path | None = None) -> None:
    payload = json.dumps(results, indent=2)
    out_path = Path(resolve_output_directory("benchmark_draft_timings", explicit_output_directory=output_dir))
    out_path = out_path / "timings.json"
    out_path.write_text(payload)
    print(f"\n[draft-timings] wrote {out_path}")
    if archive:
        ARCHIVE_PATH.write_text(payload)
        print(f"[draft-timings] archived {ARCHIVE_PATH}")


if __name__ == "__main__":
    main()
