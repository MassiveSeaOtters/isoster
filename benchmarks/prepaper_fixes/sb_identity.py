"""Single-band identity check of the pre-paper fixes: one isoster version per run, then a comparison.

``fit`` fits, with the isoster on the path, two sets of single-band images and writes every
scalar column of every ring to ``OUT_PREFIX_rings.csv``:

- SGA-2020 r band: the first ``SB_IDENTITY_N_SGA`` (default 20) demo galaxies with image,
  inverse variance and mask, at the campaign's starting geometry, with ``full_photometry``
  and ``compute_cog`` on.
- Synthetic Sersic galaxies (three seeds) under settings that touch the changed code: no
  mask, boolean mask with a variance map, bilinear reads, float32 and big-endian images,
  a uint8 mask, simultaneous harmonics in the loop, outer regularization with the LSB
  auto-lock, the adaptive integrator, eccentric-anomaly sampling, and forced photometry on
  the free fit's rings.

``compare`` reads two runs and prints, for every column, how many rows differ (two NaN
count as equal). Run from the ``sga_isoster`` root, choosing the isoster under test::

    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020 PYTHONPATH=scripts
    uv run --with-editable <isoster checkout> --with numba --with pandas python <this file> fit OUT_PREFIX
    uv run --with pandas python <this file> compare OLD_PREFIX NEW_PREFIX
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CAMPAIGN_YAML = "config/campaign/campaign_demo_pilot.yaml"
N_SGA = int(os.environ.get("SB_IDENTITY_N_SGA", "20"))
SIZE = 201


def _rows(case, isophotes):
    return [dict(case=case, **{k: v for k, v in iso.items() if np.isscalar(v)}) for iso in isophotes]


def fit_sga(galaxy):
    """Free fit of one SGA r-band cutout."""
    warnings.simplefilter("ignore")
    from campaign.adapters.sga_dr9 import SGADemoAdapter
    from campaign.campaign_loader import load_campaign

    from isoster import IsosterConfig, fit_image

    plan = load_campaign(CAMPAIGN_YAML)
    dataset = next(iter(plan.datasets.values()))
    bundle = SGADemoAdapter(
        data_dir=dataset.data_dir,
        sample_fits=dataset.sample_fits,
        band="r",
        pixel_scale_arcsec=plan.pixel_scale_arcsec,
        zeropoint=plan.zeropoint,
    ).load_galaxy(galaxy)
    start = bundle.initial_geometry
    config = IsosterConfig(
        x0=float(start["x0"]),
        y0=float(start["y0"]),
        eps=float(max(0.0, min(0.9, start.get("eps", 0.2)))),
        pa=float(start.get("pa", 0.0)),
        sma0=float(start.get("sma0", 5.0)),
        maxsma=float(start["maxsma"]),
        debug=True,
        full_photometry=True,
        compute_cog=True,
    )
    image = np.asarray(bundle.image, dtype=np.float64)
    result = fit_image(image, mask=bundle.mask, variance_map=bundle.variance, config=config)
    return _rows(f"sga_{galaxy}", result["isophotes"])


def _sersic(seed, n=2.0, effective_radius=18.0, eps=0.35, pa=0.6, noise=0.4):
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    dx, dy = x - 100.4, y - 99.7
    major = dx * np.cos(pa) + dy * np.sin(pa)
    minor = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.hypot(major, minor / (1.0 - eps))
    bn = 2.0 * n - 1.0 / 3.0
    angle = np.arctan2(minor, major)
    image = 300.0 * np.exp(-bn * ((radius / effective_radius) ** (1.0 / n) - 1.0)) * (1.0 + 0.04 * np.cos(4 * angle))
    return image + np.random.default_rng(seed).normal(0.0, noise, image.shape)


def fit_synthetic(seed):
    """Every synthetic setting on one seed."""
    warnings.simplefilter("ignore")
    from isoster import IsosterConfig, fit_image

    image = _sersic(seed)
    rng = np.random.default_rng(100 + seed)
    mask = np.zeros(image.shape, dtype=bool)
    mask[60:72, 120:150] = True
    mask[rng.uniform(size=image.shape) > 0.995] = True
    variance = np.full(image.shape, 0.16) * rng.uniform(0.8, 1.2, image.shape)
    geometry = dict(x0=100.0, y0=100.0, eps=0.25, pa=0.5, sma0=10.0, maxsma=90.0, debug=True)
    cases = {
        "plain": dict(),
        "mask_variance": dict(mask=mask, variance_map=variance),
        "bilinear_mask": dict(mask=mask, settings=dict(sampling_interpolation="bilinear", full_photometry=True)),
        "float32": dict(image=image.astype(np.float32), mask=mask),
        "big_endian": dict(image=image.astype(">f8"), mask=mask),
        "mask_uint8": dict(mask=mask.astype(np.uint8)),
        "simultaneous": dict(mask=mask, settings=dict(simultaneous_harmonics=True, harmonic_orders=[3, 4, 5, 6])),
        "outer_reg_lsb_lock": dict(
            mask=mask, settings=dict(use_outer_center_regularization=True, lsb_auto_lock=True, maxsma=99.0)
        ),
        "adaptive": dict(mask=mask, settings=dict(integrator="adaptive", lsb_sma_threshold=40.0)),
        "eccentric_anomaly": dict(mask=mask, settings=dict(use_eccentric_anomaly=True, compute_cog=True)),
    }
    rows = []
    for name, case in cases.items():
        config = IsosterConfig(**{**geometry, **case.get("settings", {})})
        result = fit_image(
            case.get("image", image), mask=case.get("mask"), variance_map=case.get("variance_map"), config=config
        )
        rows += _rows(f"synthetic{seed}_{name}", result["isophotes"])
        if name == "mask_variance":
            forced = fit_image(image, mask=mask, variance_map=variance, config=config, template=result)
            rows += _rows(f"synthetic{seed}_forced", forced["isophotes"])
    return rows


def run_fit(prefix):
    import pandas as pd

    import isoster
    from isoster import numba_kernels

    print(f"isoster {isoster.__version__} at {isoster.__file__}; numba available: {numba_kernels.NUMBA_AVAILABLE}")
    folder = Path(os.environ["SGA_ISOSTER_ROOT"]) / "data" / "demo"
    galaxies = sorted(
        entry.name
        for entry in folder.iterdir()
        if all((entry / f"{entry.name}-largegalaxy-{kind}-r.fits.fz").exists() for kind in ("image", "invvar"))
        and (entry / f"{entry.name}-mask.fits").exists()
    )[:N_SGA]
    with ProcessPoolExecutor(max_workers=8) as pool:
        sga = list(pool.map(fit_sga, galaxies))
        synthetic = list(pool.map(fit_synthetic, range(3)))
    rings = pd.DataFrame([row for rows in sga + synthetic for row in rows])
    rings.to_csv(f"{prefix}_rings.csv", index=False)
    print(
        f"{len(galaxies)} SGA galaxies and 3 synthetic seeds, {rings.case.nunique()} cases, {len(rings)} rings -> {prefix}_rings.csv"
    )


def run_compare(old_prefix, new_prefix):
    import pandas as pd

    old, new = pd.read_csv(f"{old_prefix}_rings.csv"), pd.read_csv(f"{new_prefix}_rings.csv")
    print(f"rings: {len(old)} before, {len(new)} after; cases {old.case.nunique()} before, {new.case.nunique()} after")
    only_old = sorted(set(old.columns) - set(new.columns))
    only_new = sorted(set(new.columns) - set(old.columns))
    print(f"columns only before: {only_old}\ncolumns only after: {only_new}")
    if len(old) != len(new) or not (old.case.values == new.case.values).all():
        changed = sorted(c for c in old.case.unique() if (old.case == c).sum() != (new.case == c).sum())
        print(f"ring lists differ in {len(changed)} cases: {changed}; the rest is compared case by case")
        keep = ~old.case.isin(changed)
        old, new = old[keep].reset_index(drop=True), new[~new.case.isin(changed)].reset_index(drop=True)
    shared = [c for c in old.columns if c in new.columns]
    total = 0
    for column in shared:
        a, b = old[column].values, new[column].values
        # Columns absent from some cases are NaN there, which makes a boolean column an
        # object column; pd.isna counts two missing values as equal in either kind.
        differs = ~((a == b) | (pd.isna(a) & pd.isna(b)))
        if differs.any():
            total += 1
            cases = sorted(old.case[differs].unique())
            print(f"{column}: {int(differs.sum())} rows differ, in {len(cases)} cases: {cases[:6]}")
    print(f"{len(shared)} shared columns compared over {len(old)} rings; {total} differ")


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        run_fit(sys.argv[2])
    elif sys.argv[1] == "compare":
        run_compare(sys.argv[2], sys.argv[3])
