"""Harmonic normalization on SGA-2020 cutouts: one isoster version per run, then a comparison.

``fit`` runs the free fit with the campaign settings on every (total // N)-th galaxy of
bm1r2_batch01, in memory (nothing is added to a campaign), and writes one row per ring
plus the residual of the 2-D model drawn with harmonics, per radial zone. ``compare``
reads two such runs and prints what changed.

Run both from the sga_isoster root; the isoster under test is chosen with ``--with-editable``::

    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020 PYTHONPATH=scripts
    uv run --with-editable <isoster checkout> python <this file> fit 200 OUT_PREFIX
    uv run python <this file> compare OLD_PREFIX NEW_PREFIX
    uv run python <this file> factor PREFIX     # |grad_harmonic| / |grad| of one run, per zone

Win / loss thresholds are the Phase-4 null thresholds of 2026-11-30 (inner 4.3 %, mid
3.2 %, outer 0.8 %), as in the 1.3.0 regularization check.
"""

import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CAMPAIGN_YAML = "config/campaign/campaign_bm1r2_batch01.yaml"
HARMONIC_KEYS = ("a3", "b3", "a4", "b4")
UNCHANGED_KEYS = (
    "x0",
    "y0",
    "eps",
    "pa",
    "intens",
    "intens_err",
    "rms",
    "x0_err",
    "y0_err",
    "eps_err",
    "pa_err",
    "stop_code",
    "niter",
    "grad",
    "grad_r_error",
)
NULL_THRESHOLDS = dict(inner=0.043, mid=0.032, outer=0.008)


def fit_one_galaxy(galaxy):
    warnings.simplefilter("ignore")
    from astropy.io import fits
    from campaign.adapters.base import resolve_reference_radius_pix
    from campaign.adapters.sga_dr9 import SGADemoAdapter
    from campaign.analysis.per_arm_metrics import metrics_from_residual
    from campaign.campaign_loader import load_campaign
    from campaign.fitters.isoster_fitter import _build_config

    from isoster import build_isoster_model, fit_image

    plan = load_campaign(CAMPAIGN_YAML)
    dataset = next(iter(plan.datasets.values()))
    adapter = SGADemoAdapter(
        data_dir=dataset.data_dir,
        sample_fits=dataset.sample_fits,
        pixel_scale_arcsec=plan.pixel_scale_arcsec,
        zeropoint=plan.zeropoint,
    )
    bundle = adapter.load_galaxy(galaxy)
    image = np.asarray(bundle.image, dtype=np.float64)
    start = bundle.initial_geometry
    reference_radius = float(resolve_reference_radius_pix(bundle) or np.nan)
    config = _build_config(bundle, {})
    started = time.perf_counter()
    isophotes = fit_image(image, mask=bundle.mask, config=config, variance_map=bundle.variance)["isophotes"]
    fit_seconds = time.perf_counter() - started

    ring_rows = []
    for iso in isophotes:
        row = dict(galaxy=galaxy, sma=iso["sma"], r_ref=reference_radius)
        for key in UNCHANGED_KEYS + HARMONIC_KEYS + tuple(f"{k}_err" for k in HARMONIC_KEYS):
            row[key] = iso.get(key, np.nan)
        row["grad_harmonic"] = iso.get("grad_harmonic", np.nan)
        ring_rows.append(row)

    galaxy_row = dict(galaxy=galaxy, r_ref=reference_radius, n_rings=len(isophotes), fit_seconds=fit_seconds)
    model = build_isoster_model(
        image.shape, isophotes, interp_kind="log_linear", use_eccentric_anomaly=config.use_eccentric_anomaly
    )
    sma = np.array([iso["sma"] for iso in isophotes])
    with tempfile.TemporaryDirectory() as folder:
        model_path = Path(folder) / "model.fits"
        fits.PrimaryHDU(model.astype(np.float32)).writeto(model_path)
        metrics = metrics_from_residual(
            image,
            model_path,
            variance=bundle.variance,
            mask=bundle.mask,
            x0=start["x0"],
            y0=start["y0"],
            eps=start["eps"],
            pa_rad=start["pa"],
            R_ref_pix=reference_radius,
            maxsma_pix=start["maxsma"],
            r_inner_floor_pix=float(sma[sma > 0].min()) if (sma > 0).any() else 0.0,
        )
    for zone in NULL_THRESHOLDS:
        galaxy_row[f"resid_{zone}"] = float(metrics.get(f"abs_resid_over_observed_sigma_{zone}", np.nan))
    return ring_rows, galaxy_row


def run_fit(n_galaxies, prefix):
    import pandas as pd
    from campaign.campaign_loader import load_campaign

    import isoster

    galaxies = list(next(iter(load_campaign(CAMPAIGN_YAML).datasets.values())).galaxy_filter)
    galaxies = galaxies[:: max(1, len(galaxies) // n_galaxies)][:n_galaxies]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(fit_one_galaxy, galaxies, chunksize=2))
    rings = pd.DataFrame([row for ring_rows, _ in results for row in ring_rows])
    per_galaxy = pd.DataFrame([galaxy_row for _, galaxy_row in results])
    rings.to_csv(f"{prefix}_rings.csv", index=False)
    per_galaxy.to_csv(f"{prefix}_galaxies.csv", index=False)
    print(
        f"isoster {isoster.__version__} at {Path(isoster.__file__).parent}: {len(per_galaxy)} galaxies, {len(rings)} rings"
    )


def run_compare(old_prefix, new_prefix):
    import pandas as pd

    old, new = pd.read_csv(f"{old_prefix}_rings.csv"), pd.read_csv(f"{new_prefix}_rings.csv")
    print(f"rings: {len(old)} before, {len(new)} after; galaxies {old.galaxy.nunique()}")
    if len(old) != len(new) or not (old.galaxy.values == new.galaxy.values).all():
        print("ring lists differ; nothing else is compared")
        return
    for key in UNCHANGED_KEYS + ("sma",):
        a, b = old[key].values, new[key].values
        differing = int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
        if differing:
            print(f"  {key}: differs on {differing} rings")
    print(
        f"  compared: {', '.join(UNCHANGED_KEYS)}\n  (no 'differs' line above means all of them are identical on every ring)"
    )

    had = (old.a4 != 0) | (old.b4 != 0)
    has = (new.a4 != 0) | (new.b4 != 0)
    print(
        f"\nrings with stored harmonics: {int(had.sum())} before, {int(has.sum())} after; "
        f"lost {int((had & ~has).sum())}, gained {int((~had & has).sum())}"
    )
    lost = new[had & ~has]
    if len(lost):
        print(
            f"  lost rings: sma / R_ref median {np.median(lost.sma / lost.r_ref):.2f}, "
            f"relative gradient error median {lost.grad_r_error.median():.2f}, in {lost.galaxy.nunique()} galaxies"
        )

    both = had & has
    ratio = (old.b4[both] / new.b4[both]).values  # = |grad_harmonic| / |grad|, the same for every order
    zone_position = (new.sma[both] / new.r_ref[both]).values
    clean = new.grad_r_error[both].values < 0.1
    print(
        "\nstored harmonic before / after (the factor by which 1.3.0 was larger), rings with relative gradient error < 0.1"
    )
    print("zone (sma / R_ref)   rings    p16   median    p84   fraction > 1.10   > 1.20")
    edges = [0, 0.1, 0.25, 0.5, 1.0, 2.0, np.inf]
    for low, high in list(zip(edges[:-1], edges[1:])) + [(0, np.inf)]:
        selected = ratio[clean & (zone_position >= low) & (zone_position < high)]
        if len(selected) == 0:
            continue
        p16, p50, p84 = np.percentile(selected, [16, 50, 84])
        print(
            f"  {low:4.2f} - {high:4.2f}     {len(selected):6d}  {p16:6.3f}  {p50:6.3f}  {p84:6.3f}"
            f"       {np.mean(selected > 1.10):.3f}       {np.mean(selected > 1.20):.3f}"
        )
    noisy = ratio[~clean]
    print(
        f"  rings with relative gradient error >= 0.1: {len(noisy)}; p16 / median / p84 = "
        f"{np.percentile(noisy, 16):.3f} / {np.median(noisy):.3f} / {np.percentile(noisy, 84):.3f}"
    )
    for key in HARMONIC_KEYS:
        shift = (old[key][both] - new[key][both]).abs()
        in_sigma = shift / new[f"{key}_err"][both]
        print(
            f"  {key}: median |after| {new[key][both].abs().median():.4f}; change median {shift.median():.5f}, "
            f"90th percentile {shift.quantile(0.9):.5f}; above 1 sigma on {np.mean(in_sigma > 1):.3f} of rings"
        )

    old_g, new_g = pd.read_csv(f"{old_prefix}_galaxies.csv"), pd.read_csv(f"{new_prefix}_galaxies.csv")
    print("\nresidual of the 2-D model drawn with harmonics, after against before (beyond the null threshold)")
    print("zone     galaxies   better   worse   median relative change")
    for zone, threshold in NULL_THRESHOLDS.items():
        relative = ((new_g[f"resid_{zone}"] - old_g[f"resid_{zone}"]) / old_g[f"resid_{zone}"]).values
        relative = relative[np.isfinite(relative)]
        print(
            f"  {zone:6s} {len(relative):8d}   {100 * np.mean(relative < -threshold):5.1f}%  "
            f"{100 * np.mean(relative > threshold):5.1f}%   {100 * np.median(relative):+.3f}%"
        )
    print(
        f"\nfit time per galaxy inside the 8-process pool (campaign settings; indicative only): "
        f"median {old_g.fit_seconds.median() * 1e3:.0f} ms before, {new_g.fit_seconds.median() * 1e3:.0f} ms after"
    )


def run_factor(prefix):
    """The factor ``|grad_harmonic| / |grad|`` of one run, per zone (1.4.0 and later).

    It is the factor by which a harmonic divided by the fit's one-sided gradient ``grad``
    (isoster up to 1.3.0, photutils' convention) would exceed the stored one, which is
    divided by the centred ``grad_harmonic``. ``compare`` of a 1.3.0 and a 1.4.0 run
    measured it as before / after, possible because ``grad`` was the same in both; this
    reads it from one run, so it applies to the version that made the run. Same ring
    selection and zones as ``compare``: rings that store harmonics, relative gradient
    error below 0.1.
    """
    import pandas as pd

    rings = pd.read_csv(f"{prefix}_rings.csv")
    stored = ((rings.a4 != 0) | (rings.b4 != 0)) & np.isfinite(rings.grad_harmonic) & np.isfinite(rings.grad)
    ratio = (rings.grad_harmonic[stored].abs() / rings.grad[stored].abs()).values
    zone_position = (rings.sma[stored] / rings.r_ref[stored]).values
    clean = rings.grad_r_error[stored].values < 0.1
    print(f"{prefix}: {rings.galaxy.nunique()} galaxies, {len(rings)} rings, {int(stored.sum())} store harmonics")
    print("|grad_harmonic| / |grad| (one-sided over centred), rings with relative gradient error < 0.1")
    print("zone (sma / R_ref)   rings    p16   median    p84   fraction > 1.10   > 1.20")
    edges = [0, 0.1, 0.25, 0.5, 1.0, 2.0, np.inf]
    for low, high in list(zip(edges[:-1], edges[1:])) + [(0, np.inf)]:
        selected = ratio[clean & (zone_position >= low) & (zone_position < high)]
        if len(selected) == 0:
            continue
        p16, p50, p84 = np.percentile(selected, [16, 50, 84])
        print(
            f"  {low:4.2f} - {high:4.2f}     {len(selected):6d}  {p16:6.3f}  {p50:6.3f}  {p84:6.3f}"
            f"       {np.mean(selected > 1.10):.3f}       {np.mean(selected > 1.20):.3f}"
        )


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        sys.path.insert(0, "scripts")
        run_fit(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "compare":
        run_compare(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "factor":
        run_factor(sys.argv[2])
    else:
        sys.exit(__doc__)
