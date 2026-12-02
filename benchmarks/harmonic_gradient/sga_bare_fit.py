"""Bare-fit harness on SGA-2020 cutouts: exact comparison of results between code versions, and timing.

    jobs    OUT.pkl             save 40 cutouts (image, mask, variance, start geometry); run from the
                                sga_isoster root with SGA_ISOSTER_ROOT set and PYTHONPATH=scripts
    save    JOBS.pkl REF.pkl    fit 12 configurations and store every value of every ring
    compare JOBS.pkl REF.pkl [KEYS]   refit and list the keys that differ at the bit level
                                (KEYS: comma-separated keys to leave out, e.g. the harmonics)
    time    JOBS.pkl LABEL OUT.npy    wall time per galaxy of the bare default fit (minimum of 7
                                runs), without and with a variance map

The isoster under test is the one the interpreter imports; to test another checkout, put it
first on PYTHONPATH. Used for the 1.4.0 speed-ups (results identical to 1.3.0) and to show
that the harmonic-gradient change moves nothing but the harmonics.
"""

import pickle
import sys
import time
import warnings

import numpy as np

from isoster import fit_image
from isoster.config import IsosterConfig

# name: (config overrides, use the variance map, number of galaxies)
ARMS = {
    "bare": ({}, False, 40),
    "bare_var": ({}, True, 40),
    "debug_full": ({"debug": True, "full_photometry": True, "compute_cog": True}, True, 10),
    "ea": ({"use_eccentric_anomaly": True}, False, 10),
    "isofit_sim": ({"simultaneous_harmonics": True, "harmonic_orders": [3, 4, 5, 6]}, False, 10),
    "isofit_orig": ({"simultaneous_harmonics": True, "isofit_mode": "original"}, True, 10),
    "median": ({"integrator": "median"}, True, 10),
    "noclip_nolazy": ({"nclip": 0, "use_lazy_gradient": False}, False, 10),
    "bilinear": ({"sampling_interpolation": "bilinear"}, False, 10),
    "lock_reg": ({"lsb_auto_lock": True, "outer_reg_strength": 3.0, "sigma_bg": 0.002}, True, 10),
    "nomask": ({"permissive_geometry": True}, False, 10),
    # Tight clipping limit: rings that stop with code 1 after a first good iteration.
    "early_stop": ({"fflag": 0.02, "nclip": 3, "sclip": 2.0, "debug": True}, True, 10),
}


def save_jobs(out_path):
    sys.path.insert(0, "scripts")
    from campaign.adapters.sga_dr9 import SGADemoAdapter
    from campaign.campaign_loader import load_campaign

    plan = load_campaign("config/campaign/campaign_bm1r2_batch01.yaml")
    dataset = next(iter(plan.datasets.values()))
    adapter = SGADemoAdapter(
        data_dir=dataset.data_dir,
        sample_fits=dataset.sample_fits,
        pixel_scale_arcsec=plan.pixel_scale_arcsec,
        zeropoint=plan.zeropoint,
    )
    jobs = []
    for galaxy in list(dataset.galaxy_filter)[::10][:40]:
        bundle = adapter.load_galaxy(galaxy)
        guess = bundle.initial_geometry
        start = dict(
            x0=float(guess["x0"]),
            y0=float(guess["y0"]),
            eps=float(max(0.0, min(0.9, guess.get("eps", 0.2)))),
            pa=float(guess.get("pa", 0.0)),
            sma0=float(guess.get("sma0", 5.0)),
            maxsma=float(guess["maxsma"]),
        )
        jobs.append(
            (
                np.asarray(bundle.image, dtype=np.float64),
                np.asarray(bundle.mask, bool),
                np.asarray(bundle.variance, dtype=np.float64),
                start,
            )
        )
    with open(out_path, "wb") as handle:
        pickle.dump(jobs, handle)
    print(f"saved {len(jobs)} cutouts to {out_path}")


def fit_arm(jobs, name):
    overrides, use_variance, n_galaxies = ARMS[name]
    fits = []
    for image, mask, variance, start in jobs[:n_galaxies]:
        fits.append(
            fit_image(
                image,
                mask=None if name == "nomask" else mask,
                config=IsosterConfig(**start, **overrides),
                variance_map=variance if use_variance else None,
            )["isophotes"]
        )
    return fits


def identical(first, second):
    """Bit-level equality, with NaN equal to NaN."""
    if isinstance(first, (float, np.floating)) and isinstance(second, (float, np.floating)):
        return first == second or (np.isnan(first) and np.isnan(second))
    try:
        return bool(np.array_equal(np.asarray(first), np.asarray(second), equal_nan=True))
    except TypeError:
        return first == second


def compare(jobs, reference, ignored_keys):
    for name in ARMS:
        differing, n_rings, new_keys = {}, 0, set()
        for old_fit, new_fit in zip(reference[name], fit_arm(jobs, name)):
            if len(old_fit) != len(new_fit):
                differing["<ring count>"] = differing.get("<ring count>", 0) + 1
                continue
            for old_ring, new_ring in zip(old_fit, new_fit):
                n_rings += 1
                new_keys |= set(new_ring) - set(old_ring)
                for key in old_ring:
                    if key in ignored_keys:
                        continue
                    if key not in new_ring or not identical(old_ring[key], new_ring[key]):
                        differing[key] = differing.get(key, 0) + 1
        print(
            f"{name:14s} rings {n_rings:5d}  differing keys: {differing if differing else 'none'}"
            + (f"  new keys: {sorted(new_keys)}" if new_keys else "")
        )


def time_bare_fit(jobs, label, out_path):
    per_mode = []
    for use_variance in (False, True):
        per_galaxy = []
        for image, mask, variance, start in jobs:
            config, runs = IsosterConfig(**start), []
            for _ in range(7):
                started = time.perf_counter()
                fit_image(image, mask=mask, config=config, variance_map=variance if use_variance else None)
                runs.append(time.perf_counter() - started)
            per_galaxy.append(min(runs))
        per_galaxy = np.array(per_galaxy)
        per_mode.append(per_galaxy)
        print(
            f"{label:22s} variance map {'on ' if use_variance else 'off'}: "
            f"median {np.median(per_galaxy) * 1e3:6.2f} ms  sum {per_galaxy.sum() * 1e3:7.1f} ms",
            flush=True,
        )
    np.save(out_path, np.array(per_mode))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    mode = sys.argv[1]
    if mode == "jobs":
        save_jobs(sys.argv[2])
        sys.exit(0)
    with open(sys.argv[2], "rb") as handle:
        loaded_jobs = pickle.load(handle)
    if mode == "save":
        with open(sys.argv[3], "wb") as handle:
            pickle.dump({name: fit_arm(loaded_jobs, name) for name in ARMS}, handle)
    elif mode == "compare":
        with open(sys.argv[3], "rb") as handle:
            compare(loaded_jobs, pickle.load(handle), set(sys.argv[4].split(",")) if len(sys.argv) > 4 else set())
    elif mode == "time":
        time_bare_fit(loaded_jobs, sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
