"""Run time of one joint multi-band fit against separate single-band fits of the same bands.

SGA-2020 demo cutouts, variance maps on, default settings, same starting ellipse. Each
fit is run three times and the fastest is kept; the first galaxy is fitted once more
beforehand so that compilation is not timed.

Run from the sga_isoster root; the isoster under test is chosen with ``--with-editable``::

    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020 PYTHONPATH=scripts
    uv run --with-editable <isoster checkout> --with numba python <this file> 40 g,r [setting=value ...]

Extra ``setting=value`` arguments go to the joint fit's ``IsosterConfigMB`` only; the
separate single-band fits keep their defaults. Since 1.7.0 the joint fit divides each
band by its own noise scale by default; ``band_noise_normalization=False`` times the
joint fit in the units of the images, as before 1.7.0.
"""

import ast
import os
import sys
import time
import warnings

import numpy as np
from campaign.adapters.sga_dr9 import SGADemoAdapter
from campaign.campaign_loader import load_campaign

import isoster
from isoster import IsosterConfig, fit_image, numba_kernels
from isoster.multiband import IsosterConfigMB, fit_image_multiband

REPEATS = 3


def best_time(function):
    """Fastest of REPEATS runs, and the last result."""
    times = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - started)
    return min(times), result


def ring_and_iteration_counts(isophotes):
    rings = [iso for iso in isophotes if iso["sma"] > 0]
    return len(rings), sum(int(iso["niter"]) for iso in rings)


def main(n_galaxies, bands, joint_settings):
    warnings.filterwarnings("ignore")
    print(
        f"isoster {isoster.__version__} at {isoster.__file__}; numba available: {numba_kernels.NUMBA_AVAILABLE}; bands {bands}"
    )
    print(f"joint-fit settings other than the defaults: {joint_settings or 'none'}")
    plan = load_campaign("config/campaign/campaign_demo_pilot.yaml")
    dataset = next(iter(plan.datasets.values()))
    folder = os.path.join(os.environ["SGA_ISOSTER_ROOT"], "data", "demo")
    galaxies = sorted(
        name for name in os.listdir(folder) if os.path.isdir(os.path.join(folder, name)) and not name.startswith("qa_")
    )
    galaxies = galaxies[:: max(1, len(galaxies) // n_galaxies)][:n_galaxies]

    rows = []
    for index, galaxy in enumerate(galaxies):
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
        images = [np.asarray(bundle.image, dtype=np.float64) for bundle in bundles]
        variances = [bundle.variance for bundle in bundles]
        mask = bundles[0].mask
        start = bundles[-1].initial_geometry
        geometry = dict(
            x0=float(start["x0"]),
            y0=float(start["y0"]),
            eps=float(max(0.0, min(0.9, start.get("eps", 0.2)))),
            pa=float(start.get("pa", 0.0)),
            sma0=float(start.get("sma0", 5.0)),
            maxsma=float(start["maxsma"]),
        )

        def joint():
            config = IsosterConfigMB(bands=bands, reference_band=bands[-1], **geometry, **joint_settings)
            return fit_image_multiband(images, masks=mask, variance_maps=variances, config=config)

        def separate():
            return [
                fit_image(image, mask=mask, variance_map=variance, config=IsosterConfig(**geometry))
                for image, variance in zip(images, variances)
            ]

        if index == 0:
            joint()
            separate()
        joint_seconds, joint_result = best_time(joint)
        separate_seconds, separate_results = best_time(separate)
        joint_rings, joint_iterations = ring_and_iteration_counts(joint_result["isophotes"])
        separate_counts = [ring_and_iteration_counts(result["isophotes"]) for result in separate_results]
        rows.append(
            (
                joint_seconds,
                separate_seconds,
                joint_rings,
                sum(count[0] for count in separate_counts),
                joint_iterations,
                sum(count[1] for count in separate_counts),
                images[0].shape[0],
            )
        )

    rows = np.array(rows, dtype=float)
    joint_total, separate_total = rows[:, 0].sum(), rows[:, 1].sum()
    ratio = rows[:, 0] / rows[:, 1]
    n_bands = len(bands)
    print(
        f"{len(rows)} galaxies, best of {REPEATS} runs each, variance maps on, default settings; "
        f"image side median {np.median(rows[:, 6]):.0f} px"
    )
    print(
        f"joint {n_bands}-band fit : median {np.median(rows[:, 0]) * 1e3:7.1f} ms   total {joint_total:6.2f} s   "
        f"rings {rows[:, 2].sum():.0f}   iterations {rows[:, 4].sum():.0f}"
    )
    print(
        f"{n_bands} separate fits   : median {np.median(rows[:, 1]) * 1e3:7.1f} ms   total {separate_total:6.2f} s   "
        f"rings {rows[:, 3].sum():.0f} (all bands)   iterations {rows[:, 5].sum():.0f}"
    )
    print(
        f"joint / separate   : median {np.median(ratio):.2f}, 16-84 [{np.percentile(ratio, 16):.2f}, "
        f"{np.percentile(ratio, 84):.2f}], total-time ratio {joint_total / separate_total:.2f}"
    )
    print(
        f"per ring           : joint {joint_total / rows[:, 2].sum() * 1e6:6.0f} us per shared ring; "
        f"separate {separate_total / rows[:, 3].sum() * 1e6:6.0f} us per single-band ring"
    )
    print(
        f"per iteration      : joint {joint_total / rows[:, 4].sum() * 1e6:6.0f} us; "
        f"separate {separate_total / rows[:, 5].sum() * 1e6:6.0f} us per single-band iteration"
    )


if __name__ == "__main__":
    settings = {}
    for argument in sys.argv[3:]:
        key, value = argument.split("=", 1)
        settings[key] = ast.literal_eval(value)
    main(int(sys.argv[1]), sys.argv[2].split(",") if len(sys.argv) > 2 else ["g", "r"], settings)
