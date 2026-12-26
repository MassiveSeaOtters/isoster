"""Where the time of a joint multi-band fit goes: wall-clock timers around its steps.

Each named function of the multi-band modules is wrapped by a timer that adds up its
inclusive time (a step that calls another listed step contains it; the indented lines are
parts of the line above). A timer costs about 0.15 us per call. SGA-2020 demo cutouts,
variance maps on, default settings, fastest of three passes over the galaxies.

Run from the sga_isoster root; the isoster under test is chosen with ``--with-editable``::

    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020 PYTHONPATH=scripts
    uv run --with-editable <isoster checkout> --with numba python <this file> 40 g,r [setting=value ...]

Extra ``setting=value`` arguments go to ``IsosterConfigMB`` (``loose_validity=True``);
``per_band_masks=True`` passes one copy of the mask per band instead of one shared array.
"""

import ast
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
from campaign.adapters.sga_dr9 import SGADemoAdapter
from campaign.campaign_loader import load_campaign

import isoster
import isoster.multiband.driver_mb as driver_mb
import isoster.multiband.fitting_mb as fitting_mb
import isoster.multiband.sampling_mb as sampling_mb
from isoster import numba_kernels
from isoster.multiband import IsosterConfigMB, fit_image_multiband

# (module, function, label, indentation in the printout). Functions a version does not have are skipped.
STEPS = [
    (driver_mb, "prepare_sampling_stack", "cubic-spline coefficients, once per galaxy", 0),
    (driver_mb, "fit_isophote_mb", "ring fits", 0),
    (fitting_mb, "joint_ring_loop", "compiled loop: every iteration of a ring, with its gradients", 1),
    (fitting_mb, "joint_ring_iteration", "compiled iteration: read, clip, joint fit, scatter", 1),
    (fitting_mb, "joint_ring_iteration_loose", "compiled iteration, loose validity", 1),
    (fitting_mb, "loose_ring_samples", "compiled read and clipping, loose validity, other solves", 1),
    (fitting_mb, "ring_statistics_loose", "compiled ring means for the gradients, loose validity", 1),
    (sampling_mb, "_sample_along_ellipse", "separate ring reads (all callers)", 1),
    (sampling_mb, "read_ring_stack", "compiled read and bad-sample rule", 2),
    (sampling_mb, "compute_ellipse_coords", "sample coordinates", 2),
    (sampling_mb, "cubic_sample_stack", "cubic read", 2),
    (sampling_mb, "bilinear_sample_stack", "bilinear read", 2),
    (sampling_mb, "map_coordinates", "mask read (SciPy)", 2),
    (fitting_mb, "ring_statistics", "compiled ring means for the gradients", 1),
    (fitting_mb, "_per_band_sigma_clip", "sigma clipping (separate function)", 1),
    (fitting_mb, "_per_band_sigma_clip_loose", "sigma clipping, loose validity", 1),
    (fitting_mb, "fit_first_and_second_harmonics_joint_loose", "joint fit, loose validity", 1),
    (fitting_mb, "fit_first_and_second_harmonics_joint", "joint fit (separate function)", 1),
    (fitting_mb, "evaluate_joint_model", "model of the joint fit", 1),
    (fitting_mb, "compute_joint_gradient", "pooled gradient, with its ring reads", 1),
    (fitting_mb, "_compute_parameter_errors_from_joint", "geometry errors", 1),
    (fitting_mb, "_best_iteration_row", "output row of the reported iteration", 1),
    (fitting_mb, "_joint_coefficient_covariance", "error step: covariance of the solve (1.6.0)", 2),
    (fitting_mb, "_compute_joint_residual_variance", "pooled residual variance (before 1.6.0)", 2),
    (fitting_mb, "compute_harmonic_gradient_mb", "harmonic gradient, with its ring reads and clipping", 1),
    (fitting_mb, "_attach_higher_harmonics_dispatch", "harmonics", 1),
]


def main(n_galaxies, bands, settings):
    per_band_masks = settings.pop("per_band_masks", False)
    warnings.filterwarnings("ignore")
    plan = load_campaign("config/campaign/campaign_demo_pilot.yaml")
    dataset = next(iter(plan.datasets.values()))
    folder = os.path.join(os.environ["SGA_ISOSTER_ROOT"], "data", "demo")
    galaxies = sorted(
        name for name in os.listdir(folder) if os.path.isdir(os.path.join(folder, name)) and not name.startswith("qa_")
    )
    galaxies = galaxies[:: max(1, len(galaxies) // n_galaxies)][:n_galaxies]
    jobs = []
    for galaxy in galaxies:
        bundles = [
            SGADemoAdapter(
                data_dir=dataset.data_dir,
                sample_fits=dataset.sample_fits,
                band=band,
                pixel_scale_arcsec=plan.pixel_scale_arcsec,
                zeropoint=plan.zeropoint,
            ).load_galaxy(galaxy)
            for band in bands
        ]
        start = bundles[-1].initial_geometry
        geometry = dict(
            x0=float(start["x0"]),
            y0=float(start["y0"]),
            eps=float(max(0.0, min(0.9, start.get("eps", 0.2)))),
            pa=float(start.get("pa", 0.0)),
            sma0=float(start.get("sma0", 5.0)),
            maxsma=float(start["maxsma"]),
        )
        images = [np.asarray(bundle.image, dtype=np.float64) for bundle in bundles]
        mask = [bundles[0].mask.copy() for _ in bands] if per_band_masks else bundles[0].mask
        jobs.append((images, mask, [bundle.variance for bundle in bundles], geometry))

    def run():
        return [
            fit_image_multiband(
                images,
                masks=mask,
                variance_maps=variances,
                config=IsosterConfigMB(bands=bands, reference_band=bands[-1], **geometry, **settings),
            )
            for images, mask, variances, geometry in jobs
        ]

    def passes():
        best = None
        for _ in range(3):
            seconds.clear()
            calls.clear()
            started = time.perf_counter()
            results = run()
            elapsed = time.perf_counter() - started
            if best is None or elapsed < best[0]:
                best = (elapsed, dict(seconds), dict(calls), results)
        return best

    seconds, calls = defaultdict(float), defaultdict(int)
    run()  # compile
    untimed = passes()[0]

    def wrap(module, name):
        original = getattr(module, name)

        def timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                seconds[(module.__name__, name)] += time.perf_counter() - started
                calls[(module.__name__, name)] += 1

        setattr(module, name, timed)

    present = [step for step in STEPS if getattr(step[0], step[1], None) is not None]
    for module, name, _, _ in present:
        wrap(module, name)
    total, seconds_best, calls_best, results = passes()
    rings = sum(sum(1 for iso in r["isophotes"] if iso["sma"] > 0) for r in results)
    iterations = sum(sum(int(iso["niter"]) for iso in r["isophotes"] if iso["sma"] > 0) for r in results)
    print(
        f"isoster {isoster.__version__} at {isoster.__file__}; numba available: {numba_kernels.NUMBA_AVAILABLE}; bands {bands}; "
        f"settings {settings or 'default'}{'; one mask copy per band' if per_band_masks else ''}"
    )
    print(
        f"{len(jobs)} galaxies, fastest of 3 passes; joint fits without timers {untimed:.3f} s, with timers {total:.3f} s; "
        f"rings {rings}; iterations {iterations}"
    )
    print(f"  {'step':66s} seconds  share     calls   us per call")
    for module, name, label, indent in present:
        key = (module.__name__, name)
        value, count = seconds_best.get(key, 0.0), calls_best.get(key, 0)
        each = f"{value / count * 1e6:9.1f}" if count else "        -"
        print(f"  {'   ' * indent + label:66s} {value:6.3f}  {value / total * 100:5.1f} %  {count:7d}   {each}")


if __name__ == "__main__":
    main(
        int(sys.argv[1]),
        sys.argv[2].split(",") if len(sys.argv) > 2 else ["g", "r"],
        {key: ast.literal_eval(value) for key, value in (item.split("=", 1) for item in sys.argv[3:])},
    )
