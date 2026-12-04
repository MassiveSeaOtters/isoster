"""Multi-band harmonics on SGA-2020 g, r, z cutouts: one isoster version per run, then a comparison.

``fit`` runs the joint three-band free fit (default settings, variance maps, shared mask)
on the SGA demo galaxies that have all three bands, in memory. It writes every scalar
column of every ring, the residual of each band's 2-D model drawn with harmonics per
radial zone, and a cross-check: single-band forced photometry of each band on the
multi-band ellipses (``fx_*`` columns), which measures the same harmonics with the
single-band code. ``compare`` reads two such runs and prints what changed.

Run from the sga_isoster root; the isoster under test is chosen with ``--with-editable``::

    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020 PYTHONPATH=scripts
    uv run --with-editable <isoster checkout> --with numba python <this file> fit OUT_PREFIX [mode]
    uv run python <this file> compare OLD_PREFIX NEW_PREFIX

Win / loss thresholds of the model residual are the Phase-4 null thresholds of 2026-11-30
(inner 4.3 %, mid 3.2 %, outer 0.8 %), as in the single-band check.
"""

import os
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CAMPAIGN_YAML = "config/campaign/campaign_demo_pilot.yaml"
# The bands of the joint fit; SGA_CHECK_BANDS=g,r selects another set (the second band is the reference).
BANDS = tuple(os.environ.get("SGA_CHECK_BANDS", "g,r,z").split(","))
# SGA_CHECK_LOOSE=1 fits with loose validity; SGA_CHECK_PER_BAND_MASKS=1 passes one copy of the mask per band.
LOOSE_VALIDITY = os.environ.get("SGA_CHECK_LOOSE", "0") == "1"
PER_BAND_MASKS = os.environ.get("SGA_CHECK_PER_BAND_MASKS", "0") == "1"
HARMONIC_KEYS = ("a3", "b3", "a4", "b4")
NULL_THRESHOLDS = dict(inner=0.043, mid=0.032, outer=0.008)
ZONES = [("< 0.1", 0.0, 0.1), ("0.1-0.5", 0.1, 0.5), ("0.5-1", 0.5, 1.0), ("> 1", 1.0, np.inf)]


def fit_one_galaxy(job):
    galaxy, mode = job
    warnings.simplefilter("ignore")
    from astropy.io import fits
    from campaign.adapters.base import resolve_reference_radius_pix
    from campaign.adapters.sga_dr9 import SGADemoAdapter
    from campaign.analysis.per_arm_metrics import metrics_from_residual
    from campaign.campaign_loader import load_campaign

    from isoster import IsosterConfig, build_isoster_model, fit_image
    from isoster.multiband import IsosterConfigMB, fit_image_multiband

    plan = load_campaign(CAMPAIGN_YAML)
    dataset = next(iter(plan.datasets.values()))
    bundles = [
        SGADemoAdapter(
            data_dir=dataset.data_dir,
            sample_fits=dataset.sample_fits,
            band=band,
            pixel_scale_arcsec=plan.pixel_scale_arcsec,
            zeropoint=plan.zeropoint,
        ).load_galaxy(galaxy)
        for band in BANDS
    ]
    images = [np.asarray(bundle.image, dtype=np.float64) for bundle in bundles]
    variances = [bundle.variance for bundle in bundles]
    mask = bundles[1].mask
    start = bundles[1].initial_geometry
    geometry = dict(
        x0=float(start["x0"]),
        y0=float(start["y0"]),
        eps=float(max(0.0, min(0.9, start.get("eps", 0.2)))),
        pa=float(start.get("pa", 0.0)),
        sma0=float(start.get("sma0", 5.0)),
        maxsma=float(start["maxsma"]),
    )
    reference_radius = float(resolve_reference_radius_pix(bundles[1]) or np.nan)
    config = IsosterConfigMB(
        bands=list(BANDS),
        reference_band="r",
        debug=True,
        multiband_higher_harmonics=mode,
        loose_validity=LOOSE_VALIDITY,
        **geometry,
    )
    started = time.perf_counter()
    fit_masks = [mask.copy() for _ in BANDS] if PER_BAND_MASKS else mask
    result = fit_image_multiband(images, masks=fit_masks, variance_maps=variances, config=config)
    fit_seconds = time.perf_counter() - started
    isophotes = result["isophotes"]

    ring_rows = []
    for iso in isophotes:
        row = dict(galaxy=galaxy, r_ref=reference_radius, maxgerr=config.maxgerr)
        row.update({key: value for key, value in iso.items() if np.isscalar(value)})
        ring_rows.append(row)

    galaxy_row = dict(galaxy=galaxy, r_ref=reference_radius, n_rings=len(isophotes), fit_seconds=fit_seconds)
    sma = np.array([iso["sma"] for iso in isophotes])
    for band_index, band in enumerate(BANDS):
        # Single-band forced photometry on the multi-band ellipses: the same harmonics, other code.
        forced = fit_image(
            images[band_index],
            mask=mask,
            variance_map=variances[band_index],
            config=IsosterConfig(debug=True, **geometry),
            template_isophotes=[{key: iso[key] for key in ("sma", "x0", "y0", "eps", "pa")} for iso in isophotes],
        )["isophotes"]
        forced_by_sma = {round(float(iso["sma"]), 6): iso for iso in forced}
        for row in ring_rows:
            match = forced_by_sma.get(round(float(row["sma"]), 6), {})
            for key in HARMONIC_KEYS:
                row[f"fx_{key}_{band}"] = match.get(key, np.nan)
        if result["harmonics_shared"]:
            continue  # raw amplitudes: the renderer cannot draw them
        band_rows = [
            dict(
                {key: iso[key] for key in ("sma", "x0", "y0", "eps", "pa", "stop_code")},
                intens=iso[f"intens_{band}"],
                **{name: iso[f"{name}_{band}"] for key in HARMONIC_KEYS for name in (key, f"{key}_err")},
            )
            for iso in isophotes
        ]
        model = build_isoster_model(
            images[0].shape, band_rows, interp_kind="log_linear", use_eccentric_anomaly=config.use_eccentric_anomaly
        )
        with tempfile.TemporaryDirectory() as folder:
            model_path = Path(folder) / "model.fits"
            fits.PrimaryHDU(model.astype(np.float32)).writeto(model_path)
            metrics = metrics_from_residual(
                images[band_index],
                model_path,
                variance=variances[band_index],
                mask=mask,
                x0=geometry["x0"],
                y0=geometry["y0"],
                eps=geometry["eps"],
                pa_rad=geometry["pa"],
                R_ref_pix=reference_radius,
                maxsma_pix=geometry["maxsma"],
                r_inner_floor_pix=float(sma[sma > 0].min()) if (sma > 0).any() else 0.0,
            )
        for zone in NULL_THRESHOLDS:
            galaxy_row[f"resid_{zone}_{band}"] = float(metrics.get(f"abs_resid_over_observed_sigma_{zone}", np.nan))
    return ring_rows, galaxy_row


def run_fit(prefix, mode):
    import pandas as pd

    import isoster
    from isoster import numba_kernels

    print(
        f"isoster {isoster.__version__} at {isoster.__file__}; numba available: {numba_kernels.NUMBA_AVAILABLE}; mode {mode}; "
        f"bands {BANDS}; loose_validity {LOOSE_VALIDITY}; one mask copy per band {PER_BAND_MASKS}"
    )
    folder = Path(os.environ["SGA_ISOSTER_ROOT"]) / "data" / "demo"
    galaxies = sorted(
        entry.name
        for entry in folder.iterdir()
        if all(
            (entry / f"{entry.name}-largegalaxy-{kind}-{band}.fits.fz").exists()
            for band in BANDS
            for kind in ("image", "invvar")
        )
        and (entry / f"{entry.name}-mask.fits").exists()
    )
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(fit_one_galaxy, [(galaxy, mode) for galaxy in galaxies]))
    rings = pd.DataFrame([row for ring_rows, _ in results for row in ring_rows])
    per_galaxy = pd.DataFrame([galaxy_row for _, galaxy_row in results])
    rings.to_csv(f"{prefix}_rings.csv", index=False)
    per_galaxy.to_csv(f"{prefix}_galaxies.csv", index=False)
    print(f"{len(per_galaxy)} galaxies, {len(rings)} rings -> {prefix}_rings.csv")


def same(a, b):
    """Element-wise equality that treats two NaN as equal."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return (a == b) | (np.isnan(a.astype(float)) & np.isnan(b.astype(float)))
    return a == b


def run_compare(old_prefix, new_prefix):
    import pandas as pd

    old, new = pd.read_csv(f"{old_prefix}_rings.csv"), pd.read_csv(f"{new_prefix}_rings.csv")
    print(f"rings: {len(old)} before, {len(new)} after; galaxies {old.galaxy.nunique()}")
    if len(old) != len(new) or not (old.galaxy.values == new.galaxy.values).all():
        print("ring lists differ; nothing else is compared")
        return
    harmonic_columns = [f"{key}{suffix}_{band}" for key in HARMONIC_KEYS for suffix in ("", "_err") for band in BANDS]
    changed_on_purpose = set(harmonic_columns) | {f"grad_harmonic_{band}" for band in BANDS}
    shared_columns = [
        c for c in old.columns if c in new.columns and c not in changed_on_purpose and not c.startswith("fx_")
    ]
    differing = {c: int((~same(old[c].values, new[c].values)).sum()) for c in shared_columns}
    print(f"\n(1) columns that must not change: {len(shared_columns)} compared exactly")
    print("    columns with any differing ring:", {c: n for c, n in differing.items() if n} or "none")
    for c in ("x0", "eps", "pa", "stop_code", "niter", "grad", "intens_r", "intens_err_r", "eps_err"):
        print(f"      {c}: {differing.get(c, 'absent')} differing")

    ring = new[(new.sma > 0)].index
    x = (new.sma / new.r_ref)[ring]
    print("\n(2) harmonics, per band: rings with a stored value before -> after")
    for band in BANDS:
        had = old.loc[ring, [f"{k}_{band}" for k in HARMONIC_KEYS]].abs().sum(axis=1) > 0
        has = new.loc[ring, [f"{k}_{band}" for k in HARMONIC_KEYS]].abs().sum(axis=1) > 0
        relative = (new.grad_error / new.grad).abs()[ring]
        joint_fails = relative.isna() | (relative > new.maxgerr[ring]) | (new.grad[ring] >= 0)
        relative_band = (new[f"grad_error_{band}"] / new[f"grad_{band}"]).abs()[ring]
        band_fails = relative_band.isna() | (relative_band > new.maxgerr[ring]) | (new[f"grad_{band}"][ring] >= 0)
        centred_missing = new[f"grad_harmonic_{band}"][ring].isna()
        removed = had & ~has
        print(
            f"  band {band}: {int(had.sum())} -> {int(has.sum())}; removed {int(removed.sum())} "
            f"(pooled gradient fails the test: {int((removed & joint_fails).sum())}; "
            f"only this band's gradient fails: {int((removed & ~joint_fails & band_fails).sum())}; "
            f"centred gradient not usable: {int((removed & ~joint_fails & ~band_fails & centred_missing).sum())}; "
            f"other: {int((removed & ~joint_fails & ~band_fails & ~centred_missing).sum())}); gained {int((has & ~had).sum())}"
        )
        kept = had & has
        for label, low, high in ZONES:
            zone = kept & (x >= low) & (x < high)
            amplitude_old = np.hypot(old.loc[ring, f"a4_{band}"], old.loc[ring, f"b4_{band}"])[zone]
            amplitude_new = np.hypot(new.loc[ring, f"a4_{band}"], new.loc[ring, f"b4_{band}"])[zone]
            ratio = (amplitude_new / amplitude_old).replace([np.inf, -np.inf], np.nan).dropna()
            one_sided_over_centred = (new.loc[ring, f"grad_{band}"] / new.loc[ring, f"grad_harmonic_{band}"])[zone]
            print(
                f"    sma/R_ref {label:8s} n={int(zone.sum()):4d}  |(a4, b4)| after / before: median {ratio.median():.3f} "
                f"[{ratio.quantile(0.16):.3f}, {ratio.quantile(0.84):.3f}]   one-sided / centred gradient: median {one_sided_over_centred.median():.3f}"
            )

    print(
        "\n(3) cross-check: multi-band harmonic minus single-band forced photometry on the same ellipse, in units of the error"
    )
    for label, table in (("before", old), ("after", new)):
        parts = []
        for band in BANDS:
            deviations = []
            for key in HARMONIC_KEYS:
                stored, forced, error = table[f"{key}_{band}"], table[f"fx_{key}_{band}"], table[f"{key}_err_{band}"]
                usable = (table.sma > 0) & (stored != 0) & forced.notna() & (forced != 0) & (error > 0)
                deviations.append(((stored - forced) / error)[usable].abs())
            deviations = pd.concat(deviations)
            parts.append(
                f"{band}: median {deviations.median():.3f}, 90th pct {deviations.quantile(0.9):.3f}, "
                f"above 1: {100 * (deviations > 1).mean():.1f} % (n={len(deviations)})"
            )
        print(f"  {label:6s} " + "   ".join(parts))

    old_galaxies, new_galaxies = pd.read_csv(f"{old_prefix}_galaxies.csv"), pd.read_csv(f"{new_prefix}_galaxies.csv")
    print("\n(4) residual of the 2-D model drawn with harmonics, |residual| / observed sigma, per zone and band")
    for band in BANDS:
        for zone, threshold in NULL_THRESHOLDS.items():
            column = f"resid_{zone}_{band}"
            if column not in old_galaxies or column not in new_galaxies:
                continue
            before, after = old_galaxies[column], new_galaxies[column]
            usable = before.notna() & after.notna() & (before > 0)
            change = ((after - before) / before)[usable]
            print(
                f"  band {band} {zone:5s}: n={int(usable.sum()):3d}  median before {before[usable].median():.4f} after {after[usable].median():.4f}  "
                f"better by more than {100 * threshold:.1f} %: {int((change < -threshold).sum()):3d}  worse: {int((change > threshold).sum()):3d}"
            )
    print(
        f"\nfit time, sum over galaxies: before {old_galaxies.fit_seconds.sum():.1f} s, after {new_galaxies.fit_seconds.sum():.1f} s (8 processes in parallel; not a timing)"
    )


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        run_fit(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "independent")
    elif sys.argv[1] == "compare":
        run_compare(sys.argv[2], sys.argv[3])
