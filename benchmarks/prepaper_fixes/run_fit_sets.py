"""Fit sets for the pre-paper fixes (unit H): run one isoster checkout, write rings and 2-D model scores.

Run from the root of the isoster checkout under test; the fit uses whatever ``isoster``
that checkout's environment imports, while the mock generators come from this harness
folder, so two checkouts see the same inputs::

    cd <isoster checkout>
    export SGA_ISOSTER_ROOT=/Volumes/galaxy/isophote/sga2020
    uv run --extra dev python <harness>/benchmarks/prepaper_fixes/run_fit_sets.py --out DIR [--sets ...]

Fit sets (``--sets``, default all):

- ``sb_mock``: single-band Sersic mocks with known truth (3 galaxies x 9 cases: clean, star
  masks, a quarter and a half of the image masked, centre near the image edge, variance map,
  integer image, default centre, starting centre a few pixels off).
- ``sb_sga``: 40 SGA-2020 galaxies, r band, mask and variance map (the 40 of the
  ``sga_bare_fit.py`` bit-level checks: every 10th of the bm1 round-2 batch 1).
- ``mb_sga_default``, ``mb_sga_loose``, ``mb_sga_perband``: the 96 SGA-2020 demo galaxies
  in g, r, z, jointly; default, ``loose_validity=True``, and one copy of the mask per band.
- ``mb_mock``, ``mb_mock_loose``: the noisy two-band mocks of
  ``benchmarks/multiband_speed/mock_rings.py`` (``MOCK_LOOSE=0`` and ``1``): Sersic n = 1, 2, 4,
  ellipticity 0.3 and 0.6, noise seeds 0-19 (``--mb-mock-seeds N`` keeps the first N), each
  mock bit-identical to the one ``mock_rings.py`` fits.
- ``mb_mock_fixed``: centre, ellipticity and PA all fixed at the truth, three bands whose
  fluxes differ by a factor 10^4, with ``geometry_parameterized_solve`` True and False.

Output, per set ``DIR/<set>/``: ``rings.csv`` (every scalar column of every ring),
``cases.csv`` (one row per galaxy or mock: ring count, fit time, input checksums, error
message if the fit raised), ``scores.csv`` (2-D model residual statistics per galaxy,
band and pixel region), ``meta.json``; mocks also ``truth/`` (the noise-free images, float32 .npz;
multi-band: one base image per galaxy, band b = ``scale_b`` x base).
Every table carries ``isoster_version`` and ``isoster_file``. ``DIR/meta.json`` holds the
run-level record and the wall time of each set. ``compare.py OLD_DIR NEW_DIR`` compares two runs.

Scoring of the 2-D model (``build_isoster_model``, log-linear radial interpolation,
harmonics drawn with the renderer's default signal-to-noise cut; multi-band through the
per-band row lists of ``isoster.multiband.plotting_mb``):

- residual = model - truth on mocks (truth = the noise-free image), model - image on real
  galaxies;
- zones are those of the round-2 residual contract (``sga_isoster``
  ``campaign/analysis/per_arm_metrics.py``): elliptical radius r about the reference geometry
  (truth on mocks, SGA catalogue start on real galaxies), inner r < 0.5 R_ref, mid
  0.5-1.5 R_ref, outer 1.5 R_ref to min(maxsma, 3 R_ref); R_ref = SGA MAJORAXIS (D25
  semi-major radius) on real galaxies, 2 R_e on mocks. The zones do not depend on the fit,
  so two versions are scored on the same pixels;
- pixel subsets inside r < min(maxsma, 3 R_ref): ``near_mask`` (unmasked, within 4 px of a
  masked pixel), ``near_edge`` (within 4 px of the image border), ``centre`` (within 3 px
  of the reference centre); on mocks also ``under_mask`` (the masked pixels themselves,
  where the truth is still known);
- statistics: ``n`` pixels; ``med_abs_frac`` = median of |residual| / reference over the
  ``n_frac`` pixels where that ratio means something (all pixels of a mock, whose truth is
  positive; real pixels brighter than 3 sigma); ``med_abs_sig`` = median |residual| / sigma
  and ``med_sig`` = median residual / sigma (sigma = injected noise on mocks, the inverse
  variance map on real galaxies).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HARNESS_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = HARNESS_DIR.parent

# --- scoring ------------------------------------------------------------------------------------
NEAR_PIXELS = 4.0  # "near a mask / the image edge": within this many pixels
CENTRE_RADIUS = 3.0  # "central pixels": within this many pixels of the reference centre
REAL_FRAC_MIN_SNR = 3.0  # fractional residual on real galaxies: only pixels brighter than this many sigma
MODEL_INTERPOLATION = "log_linear"

# --- single-band mocks --------------------------------------------------------------------------
SB_SHAPE = (255, 255)  # odd, so that ((w - 1) / 2, (h - 1) / 2) = (127, 127) is a pixel centre
SB_CENTRE = (127.0, 127.0)
SB_EDGE_CENTRE = (30.0, 127.0)  # 30 px from the left edge: rings beyond that are partial
SB_INTENSITY_AT_RE = 50.0
SB_NOISE_SIGMA = 1.0
SB_GAIN = 5.0  # variance case: variance = sigma_sky^2 + truth / gain
SB_MAXSMA = 120.0
SB_GALAXIES = {
    "n1_eps0.3": dict(n=1.0, r_e=20.0, eps=0.3, pa=0.5, harmonics={}),
    "n4_eps0.5": dict(n=4.0, r_e=15.0, eps=0.5, pa=1.2, harmonics={}),
    "n1.5_eps0.4_b4": dict(n=1.5, r_e=25.0, eps=0.4, pa=2.3, harmonics={(4, "cos"): 0.03}),
}
SB_CASES = (
    "clean",
    "stars",
    "mask_quarter",
    "mask_half",
    "edge",
    "variance",
    "integer",
    "default_centre",
    "offset_centre",
)

# --- SGA-2020 -----------------------------------------------------------------------------------
# Every 10th galaxy of the bm1 round-2 batch 1 (config/campaign/campaign_bm1r2_batch01.yaml of
# sga_isoster), the 40 cutouts of benchmarks/harmonic_gradient/sga_bare_fit.py.
SB_SGA_GALAXIES = (
    "2MASXJ09030776+1341496", "2MASXJ15130901+0357380", "ESO199-015", "ESO475-002", "IC4229", "NGC3536",
    "NGC7425", "PGC005695", "PGC010356", "PGC022473", "PGC027359", "PGC033332", "PGC035632", "PGC039847",
    "PGC045801", "PGC050263", "PGC052898", "PGC056302", "PGC068045", "PGC072651", "PGC089128", "PGC1097795",
    "PGC1192730", "PGC129736", "PGC131605", "PGC135154", "PGC1393994", "PGC1451764", "PGC1535509",
    "PGC1605671", "PGC1710488", "PGC1871550", "PGC2032433", "PGC213829", "PGC2222714", "PGC3087137",
    "PGC3092152", "PGC967808", "UGC00706", "UGC08343",
)  # fmt: skip
SB_SGA_SUBDIR = "data/benchmark_sample1"
MB_SGA_SUBDIR = "data/demo"
MB_BANDS = ("g", "r", "z")

# --- multi-band mocks ---------------------------------------------------------------------------
MB_FIXED_SCALES = {"g": 1.0, "r": 0.01, "z": 100.0}  # very different flux, same S/N per band
MB_FIXED_GALAXIES = ((1, 0.3), (4, 0.6))

SETS = (
    "sb_mock",
    "sb_sga",
    "mb_sga_default",
    "mb_sga_loose",
    "mb_sga_perband",
    "mb_mock",
    "mb_mock_loose",
    "mb_mock_fixed",
)


# ================================================================================================
# helpers
# ================================================================================================


def load_module(path: Path, name: str):
    """Import a benchmark helper by file path, so the repository is not put on ``sys.path``."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sersic_module():
    return load_module(BENCHMARKS_DIR / "utils" / "sersic_model.py", "prepaper_sersic_model")


def mock_rings_module():
    return load_module(BENCHMARKS_DIR / "multiband_speed" / "mock_rings.py", "prepaper_mock_rings")


def checksum(array) -> str:
    """Short SHA-1 of an array's bytes and dtype (None -> ''), to prove two runs saw the same input."""
    if array is None:
        return ""
    array = np.ascontiguousarray(array)
    return hashlib.sha1(str(array.dtype).encode() + str(array.shape).encode() + array.tobytes()).hexdigest()[:16]


def isoster_identity() -> dict:
    import isoster

    try:
        from isoster import numba_kernels

        numba_available = bool(numba_kernels.NUMBA_AVAILABLE)
    except Exception:  # noqa: BLE001
        numba_available = None
    return dict(
        isoster_version=isoster.__version__, isoster_file=str(Path(isoster.__file__).resolve()), numba=numba_available
    )


def scalar_columns(row: dict) -> dict:
    """The scalar entries of a ring dict (arrays of the debug output are left out)."""
    out = {}
    for key, value in row.items():
        if isinstance(value, (bool, int, float, str, np.bool_, np.integer, np.floating)) or value is None:
            out[key] = value.item() if isinstance(value, np.generic) else value
    return out


def elliptical_radius(shape, x0, y0, eps, pa):
    """Elliptical radius map about (x0, y0), math PA (counter-clockwise from +x), eps = 1 - b/a."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    dx, dy = x - x0, y - y0
    x_rot = dx * np.cos(pa) + dy * np.sin(pa)
    y_rot = -dx * np.sin(pa) + dy * np.cos(pa)
    return np.sqrt(x_rot**2 + (y_rot / max(1e-3, 1.0 - eps)) ** 2)


def region_statistics(residual, reference, sigma, select, frac_select):
    """Residual statistics on the pixels ``select``; the fractional one on ``select & frac_select``."""
    n_pixels = int(select.sum())
    out = dict(n=n_pixels, n_frac=0, med_abs_frac=np.nan, med_abs_sig=np.nan, med_sig=np.nan)
    if n_pixels == 0:
        return out
    frac_pixels = select & frac_select
    out["n_frac"] = int(frac_pixels.sum())
    if out["n_frac"]:
        out["med_abs_frac"] = float(np.median(np.abs(residual[frac_pixels]) / np.abs(reference[frac_pixels])))
    sigma_pixels = select & np.isfinite(sigma) & (sigma > 0)
    if sigma_pixels.any():
        normalized = residual[sigma_pixels] / sigma[sigma_pixels]
        out["med_abs_sig"] = float(np.median(np.abs(normalized)))
        out["med_sig"] = float(np.median(normalized))
    return out


def score_model(model, reference, sigma, mask, geometry, r_ref, maxsma, truth_known):
    """Residual statistics of one band's 2-D model per radial zone and pixel subset.

    ``reference`` is the noise-free truth (``truth_known``) or the image; ``mask`` is True on
    the pixels the fit did not use; ``geometry`` = (x0, y0, eps, pa) anchors the zones.
    """
    from scipy.ndimage import distance_transform_edt

    shape = reference.shape
    x0, y0, eps, pa = geometry
    mask = np.zeros(shape, bool) if mask is None else np.asarray(mask, bool)
    residual = np.asarray(model, np.float64) - np.asarray(reference, np.float64)
    radius = elliptical_radius(shape, x0, y0, eps, pa)
    outer_limit = min(float(maxsma), 3.0 * r_ref)
    aperture = radius < outer_limit
    finite = np.isfinite(residual)
    usable = finite & ~mask
    if truth_known:
        frac_select = reference > 0
    else:
        with np.errstate(invalid="ignore"):
            frac_select = reference > REAL_FRAC_MIN_SNR * sigma
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    edge_distance = np.minimum.reduce([x, y, shape[1] - 1 - x, shape[0] - 1 - y])
    mask_distance = distance_transform_edt(~mask) if mask.any() else np.full(shape, np.inf)
    regions = {
        "inner": usable & (radius < 0.5 * r_ref),
        "mid": usable & (radius >= 0.5 * r_ref) & (radius < 1.5 * r_ref),
        "outer": usable & (radius >= 1.5 * r_ref) & aperture,
        "all": usable & aperture,
        "near_mask": usable & aperture & (mask_distance <= NEAR_PIXELS),
        "near_edge": usable & aperture & (edge_distance < NEAR_PIXELS),
        "centre": usable & (np.hypot(x - x0, y - y0) < CENTRE_RADIUS),
    }
    if truth_known:
        regions["under_mask"] = finite & mask & aperture
    return {
        name: region_statistics(residual, reference, sigma, select, frac_select) for name, select in regions.items()
    }


def render_single_band(shape, isophotes):
    import isoster

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return isoster.build_isoster_model(shape, isophotes, interp_kind=MODEL_INTERPOLATION)


def render_multiband(shape, result, bands):
    """One 2-D model per band: the per-band row lists the multi-band QA figure renders."""
    import isoster
    from isoster.multiband import plotting_mb

    per_band = plotting_mb._isophotes_to_per_band_singleband_lists(
        result["isophotes"], list(bands), result.get("harmonic_orders")
    )
    use_harmonics = not bool(result.get("harmonics_shared", False))
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for band in bands:
            models[band] = isoster.build_isoster_model(
                shape, per_band[band], interp_kind=MODEL_INTERPOLATION, use_harmonics=use_harmonics
            )
    return models


def case_outcome(set_name, case, isophotes, fit_seconds, inputs, extra):
    """The rows a job returns: rings, one case row, the score rows."""
    rings = [
        dict(set=set_name, case=case, ring_index=index, **scalar_columns(iso)) for index, iso in enumerate(isophotes)
    ]
    stop_codes = [int(iso.get("stop_code", -99)) for iso in isophotes]
    case_row = dict(
        set=set_name,
        case=case,
        n_rings=len(isophotes),
        n_rings_stop0=sum(code == 0 for code in stop_codes),
        max_sma=float(max((iso["sma"] for iso in isophotes), default=np.nan)),
        fit_seconds=fit_seconds,
        error="",
        **{f"input_{name}": checksum(array) for name, array in inputs.items()},
        **extra,
    )
    return rings, case_row


def score_rows(set_name, case, band, scores):
    return [dict(set=set_name, case=case, band=band, region=region, **stats) for region, stats in scores.items()]


def failed_outcome(set_name, case):
    return dict(rings=[], case=dict(set=set_name, case=case, error=traceback.format_exc(limit=3)[-600:]), scores=[])


# ================================================================================================
# single-band mocks
# ================================================================================================


def make_sb_mock(galaxy_name, case):
    """Image, truth, mask, variance (or None), per-pixel sigma, fit start, reference geometry, R_ref."""
    sersic = sersic_module()
    galaxy = SB_GALAXIES[galaxy_name]
    centre = SB_EDGE_CENTRE if case == "edge" else SB_CENTRE
    if galaxy["harmonics"]:
        truth, _ = sersic.create_sersic_image_with_harmonics(
            galaxy["n"],
            galaxy["r_e"],
            SB_INTENSITY_AT_RE,
            galaxy["eps"],
            galaxy["pa"],
            SB_SHAPE,
            galaxy["harmonics"],
            center=centre,
        )
    else:
        truth, _ = sersic.create_sersic_image_vectorized(
            galaxy["n"], galaxy["r_e"], SB_INTENSITY_AT_RE, galaxy["eps"], galaxy["pa"], SB_SHAPE, center=centre
        )
    rng = np.random.default_rng([list(SB_GALAXIES).index(galaxy_name), SB_CASES.index(case), 2026])
    variance_map = None
    sigma = np.full(SB_SHAPE, SB_NOISE_SIGMA)
    if case == "variance":
        variance_map = SB_NOISE_SIGMA**2 + truth / SB_GAIN
        sigma = np.sqrt(variance_map)
    image = truth + rng.normal(0.0, 1.0, SB_SHAPE) * sigma
    mask = None
    y, x = np.mgrid[0 : SB_SHAPE[0], 0 : SB_SHAPE[1]]
    if case == "stars":
        # Bright stars, masked: the fit must not see them.
        mask = np.zeros(SB_SHAPE, bool)
        for star_x, star_y, radius in zip(
            *rng.uniform([10, 10, 3], [SB_SHAPE[1] - 10, SB_SHAPE[0] - 10, 8], (12, 3)).T
        ):
            distance2 = (x - star_x) ** 2 + (y - star_y) ** 2
            image = image + 20.0 * SB_INTENSITY_AT_RE * np.exp(-0.5 * distance2 / (radius / 3.0) ** 2)
            mask |= distance2 < radius**2
    elif case == "mask_quarter":
        mask = (x > centre[0]) & (y > centre[1])
    elif case == "mask_half":
        mask = x > centre[0]
    if case == "integer":
        image = np.rint(image).astype(np.int32)
        sigma = np.sqrt(sigma**2 + 1.0 / 12.0)  # rounding adds a uniform error of one count
    start = dict(eps=0.2, pa=0.0, sma0=10.0, maxsma=SB_MAXSMA)
    if case == "offset_centre":
        start.update(x0=centre[0] + 3.0, y0=centre[1] - 2.0)
    elif case != "default_centre":
        start.update(x0=centre[0], y0=centre[1])
    geometry = (centre[0], centre[1], galaxy["eps"], galaxy["pa"])
    return image, truth, mask, variance_map, sigma, start, geometry, 2.0 * galaxy["r_e"]


def run_sb_mock(job):
    set_name, galaxy_name, case, out_dir = job["set"], job["galaxy"], job["case"], Path(job["out_dir"])
    name = f"{galaxy_name}__{case}"
    try:
        warnings.simplefilter("ignore")
        from isoster import IsosterConfig, fit_image

        image, truth, mask, variance_map, sigma, start, geometry, r_ref = make_sb_mock(galaxy_name, case)
        np.savez_compressed(out_dir / "truth" / f"{name}.npz", truth=truth.astype(np.float32))
        config = IsosterConfig(debug=True, full_photometry=True, compute_cog=True, **start)
        started = time.perf_counter()
        result = fit_image(image, mask=mask, config=config, variance_map=variance_map)
        fit_seconds = time.perf_counter() - started
        isophotes = result["isophotes"]
        rings, case_row = case_outcome(
            set_name, name, isophotes, fit_seconds,
            dict(image=image, mask=mask, variance=variance_map, truth=truth),
            dict(galaxy=galaxy_name, mock_case=case, r_ref=r_ref),
        )  # fmt: skip
        model = render_single_band(image.shape, isophotes)
        scores = score_model(model, truth, sigma, mask, geometry, r_ref, SB_MAXSMA, truth_known=True)
        if job["save_models"]:
            np.savez_compressed(out_dir / "models" / f"{name}.npz", x=model.astype(np.float32))
        return dict(rings=rings, case=case_row, scores=score_rows(set_name, name, "x", scores))
    except Exception:  # noqa: BLE001
        return failed_outcome(set_name, name)


def jobs_sb_mock(out_dir, options):
    return [
        dict(set="sb_mock", galaxy=galaxy, case=case, out_dir=str(out_dir), save_models=options.save_models)
        for galaxy in SB_GALAXIES
        for case in SB_CASES
    ]


# ================================================================================================
# SGA-2020
# ================================================================================================


def sga_root() -> Path:
    if "SGA_ISOSTER_ROOT" not in os.environ:
        raise SystemExit("SGA_ISOSTER_ROOT is not set (for example /Volumes/galaxy/isophote/sga2020)")
    return Path(os.environ["SGA_ISOSTER_ROOT"])


def load_sga_band(galaxy_dir: Path, galaxy: str, band: str):
    """Image and variance (1 / invvar, +inf where invvar <= 0) of one band, as the sga_dr9 adapter reads them."""
    from astropy.io import fits

    with fits.open(galaxy_dir / f"{galaxy}-largegalaxy-image-{band}.fits.fz") as hdul:
        image = np.asarray(hdul[1].data, dtype=np.float64)
    with fits.open(galaxy_dir / f"{galaxy}-largegalaxy-invvar-{band}.fits.fz") as hdul:
        invvar = np.asarray(hdul[1].data, dtype=np.float64)
    variance = np.full_like(invvar, np.inf)
    variance[invvar > 0] = 1.0 / invvar[invvar > 0]
    return image, variance


def load_sga_geometry(galaxy_dir: Path, galaxy: str, shape):
    """Mask (> 0 = bad) and start geometry, exactly as the sga_dr9 adapter and sga_check_mb.py build them.

    Start: SGA ellipse X0, Y0, EPS (clipped to [0, 0.9]), PA (astronomical degrees -> math
    radians), sma0 = max(8, 0.05 MAJORAXIS), maxsma = min(height, width) // 2. R_ref = MAJORAXIS.
    """
    from astropy.io import fits
    from astropy.table import Table

    with fits.open(galaxy_dir / f"{galaxy}-mask.fits") as hdul:
        mask = np.asarray(hdul[0].data) > 0
    (ellipse_path,) = sorted(galaxy_dir.glob(f"{galaxy}-largegalaxy-*-ellipse.fits"))
    with fits.open(ellipse_path) as hdul:
        row = Table(hdul[1].data)[0]
    major_axis = float(row["MAJORAXIS"])
    start = dict(
        x0=float(row["X0"]),
        y0=float(row["Y0"]),
        eps=float(max(0.0, min(0.9, float(row["EPS"])))),
        pa=float(np.deg2rad(float(row["PA"]) - 90.0) % np.pi),
        sma0=float(max(8.0, major_axis * 0.05)),
        maxsma=float(min(shape) // 2),
    )
    return mask, start, major_axis


def run_sb_sga(job):
    set_name, galaxy = job["set"], job["galaxy"]
    try:
        warnings.simplefilter("ignore")
        from isoster import IsosterConfig, fit_image

        galaxy_dir = Path(job["root"]) / SB_SGA_SUBDIR / galaxy
        image, variance = load_sga_band(galaxy_dir, galaxy, "r")
        mask, start, r_ref = load_sga_geometry(galaxy_dir, galaxy, image.shape)
        config = IsosterConfig(debug=True, full_photometry=True, compute_cog=True, **start)
        started = time.perf_counter()
        result = fit_image(image, mask=mask, config=config, variance_map=variance)
        fit_seconds = time.perf_counter() - started
        isophotes = result["isophotes"]
        rings, case_row = case_outcome(
            set_name, galaxy, isophotes, fit_seconds, dict(image=image, mask=mask, variance=variance),
            dict(galaxy=galaxy, r_ref=r_ref, height=image.shape[0], width=image.shape[1]),
        )  # fmt: skip
        model = render_single_band(image.shape, isophotes)
        geometry = (start["x0"], start["y0"], start["eps"], start["pa"])
        scores = score_model(model, image, np.sqrt(variance), mask, geometry, r_ref, start["maxsma"], truth_known=False)
        if job["save_models"]:
            np.savez_compressed(Path(job["out_dir"]) / "models" / f"{galaxy}.npz", r=model.astype(np.float32))
        return dict(rings=rings, case=case_row, scores=score_rows(set_name, galaxy, "r", scores))
    except Exception:  # noqa: BLE001
        return failed_outcome(set_name, galaxy)


def jobs_sb_sga(out_dir, options):
    root = str(sga_root())
    return [
        dict(set="sb_sga", galaxy=g, root=root, out_dir=str(out_dir), save_models=options.save_models)
        for g in SB_SGA_GALAXIES
    ]


def run_mb_sga(job):
    set_name, galaxy = job["set"], job["galaxy"]
    try:
        warnings.simplefilter("ignore")
        from isoster.multiband import IsosterConfigMB, fit_image_multiband

        galaxy_dir = Path(job["root"]) / MB_SGA_SUBDIR / galaxy
        bands = {band: load_sga_band(galaxy_dir, galaxy, band) for band in MB_BANDS}
        shape = bands["r"][0].shape
        mask, start, r_ref = load_sga_geometry(galaxy_dir, galaxy, shape)
        settings = dict(bands=list(MB_BANDS), reference_band="r", debug=True, loose_validity=set_name == "mb_sga_loose")
        config = IsosterConfigMB(**{**settings, **start, **job.get("mb_config", {})})
        fit_masks = [mask.copy() for _ in MB_BANDS] if set_name == "mb_sga_perband" else mask
        images = [bands[band][0] for band in MB_BANDS]
        variances = [bands[band][1] for band in MB_BANDS]
        started = time.perf_counter()
        result = fit_image_multiband(images, masks=fit_masks, variance_maps=variances, config=config)
        fit_seconds = time.perf_counter() - started
        isophotes = result["isophotes"]
        inputs = {f"image_{b}": bands[b][0] for b in MB_BANDS} | {f"variance_{b}": bands[b][1] for b in MB_BANDS}
        rings, case_row = case_outcome(
            set_name, galaxy, isophotes, fit_seconds, inputs | dict(mask=mask),
            dict(galaxy=galaxy, r_ref=r_ref, harmonics_shared=bool(result.get("harmonics_shared", False))),
        )  # fmt: skip
        models = render_multiband(shape, result, MB_BANDS)
        geometry = (start["x0"], start["y0"], start["eps"], start["pa"])
        scores = []
        for band in MB_BANDS:
            band_scores = score_model(
                models[band],
                bands[band][0],
                np.sqrt(bands[band][1]),
                mask,
                geometry,
                r_ref,
                start["maxsma"],
                truth_known=False,
            )
            scores += score_rows(set_name, galaxy, band, band_scores)
        if job["save_models"]:
            np.savez_compressed(
                Path(job["out_dir"]) / "models" / f"{galaxy}.npz",
                **{b: m.astype(np.float32) for b, m in models.items()},
            )
        return dict(rings=rings, case=case_row, scores=scores)
    except Exception:  # noqa: BLE001
        return failed_outcome(set_name, galaxy)


def mb_sga_galaxies(root: Path):
    """The demo galaxies with an image and invvar in every band and a mask (96 of them)."""
    folder = root / MB_SGA_SUBDIR
    return sorted(
        entry.name
        for entry in folder.iterdir()
        if entry.is_dir()
        and all(
            (entry / f"{entry.name}-largegalaxy-{kind}-{band}.fits.fz").exists()
            for band in MB_BANDS
            for kind in ("image", "invvar")
        )
        and (entry / f"{entry.name}-mask.fits").exists()
    )


def jobs_mb_sga(set_name):
    def build(out_dir, options):
        root = sga_root()
        return [
            dict(set=set_name, galaxy=g, root=str(root), out_dir=str(out_dir), save_models=options.save_models)
            for g in mb_sga_galaxies(root)
        ]

    return build


# ================================================================================================
# multi-band mocks
# ================================================================================================


def mb_mock_truth(mock_rings, sersic_index, ellipticity):
    """The noise-free base image of mock_rings.py (band b's truth is FLUX_SCALES[b] times it)."""
    image, _ = mock_rings.sersic_module().create_sersic_image_with_harmonics(
        sersic_index, 40.0, 1000.0, ellipticity, mock_rings.POSITION_ANGLE, mock_rings.SHAPE, {(4, "cos"): 0.02}
    )
    return image


def run_mb_mock(job):
    """One mock of mock_rings.py, built exactly as its ``fit_one`` builds it (no perturbation)."""
    set_name, sersic_index, ellipticity, seed = job["set"], job["sersic_index"], job["eps"], job["seed"]
    name = f"n{sersic_index}_eps{ellipticity}_seed{seed:02d}"
    try:
        warnings.simplefilter("ignore")
        from isoster.multiband import IsosterConfigMB, fit_image_multiband

        mock_rings = mock_rings_module()
        loose = set_name == "mb_mock_loose"
        bands = (*mock_rings.BANDS, "i") if loose else mock_rings.BANDS
        shape = mock_rings.SHAPE
        base = mb_mock_truth(mock_rings, sersic_index, ellipticity)
        images, truths, sigmas = [], {}, {}
        for band_index, band in enumerate(bands):
            scale = mock_rings.FLUX_SCALES[band]
            truths[band] = scale * base
            sigmas[band] = np.full(shape, mock_rings.NOISE_SIGMA * scale)
            images.append(
                scale * base
                + np.random.default_rng([seed, band_index]).normal(0.0, mock_rings.NOISE_SIGMA * scale, shape)
            )
        loose_settings = {}
        masks = variances = None
        if loose:
            loose_settings = dict(loose_validity=True)
            if seed % 4 == 1:
                loose_settings["loose_validity_band_normalization"] = "per_band_count"
            masks = mock_rings.loose_masks(seed)
            if seed % 2 == 0:
                variances = [np.full(shape, (mock_rings.NOISE_SIGMA * mock_rings.FLUX_SCALES[b]) ** 2) for b in bands]
        settings = dict(
            **loose_settings,
            bands=list(bands),
            reference_band="g",
            x0=shape[1] / 2.0,
            y0=shape[0] / 2.0,
            eps=ellipticity,
            pa=mock_rings.POSITION_ANGLE,
            sma0=20.0,
            minsma=3.0,
            maxsma=300.0,
            use_eccentric_anomaly=False,
            debug=True,
        )
        config = IsosterConfigMB(**{**settings, **job.get("mb_config", {})})
        started = time.perf_counter()
        result = fit_image_multiband(images, masks=masks, variance_maps=variances, config=config)
        fit_seconds = time.perf_counter() - started
        truth_path = Path(job["out_dir"]) / "truth" / f"n{sersic_index}_eps{ellipticity}.npz"
        if seed == job["first_seed"]:
            np.savez_compressed(
                truth_path, base=base.astype(np.float32), **{f"scale_{b}": mock_rings.FLUX_SCALES[b] for b in bands}
            )
        inputs = {f"image_{b}": image for b, image in zip(bands, images)}
        inputs |= {f"mask_{b}": m for b, m in zip(bands, masks)} if masks is not None else {}
        rings, case_row = case_outcome(
            set_name, name, result["isophotes"], fit_seconds, inputs | dict(truth=base),
            dict(galaxy=f"n{sersic_index}_eps{ellipticity}", seed=seed, r_ref=80.0, variance_maps=variances is not None),
        )  # fmt: skip
        models = render_multiband(shape, result, bands)
        geometry = (shape[1] / 2.0, shape[0] / 2.0, ellipticity, mock_rings.POSITION_ANGLE)
        scores = []
        for band_index, band in enumerate(bands):
            band_mask = masks[band_index] if masks is not None else None
            band_scores = score_model(
                models[band], truths[band], sigmas[band], band_mask, geometry, 80.0, 300.0, truth_known=True
            )
            scores += score_rows(set_name, name, band, band_scores)
        if job["save_models"]:
            np.savez_compressed(
                Path(job["out_dir"]) / "models" / f"{name}.npz", **{b: m.astype(np.float32) for b, m in models.items()}
            )
        return dict(rings=rings, case=case_row, scores=scores)
    except Exception:  # noqa: BLE001
        return failed_outcome(set_name, name)


def jobs_mb_mock(set_name):
    def build(out_dir, options):
        seeds = range(options.mb_mock_seeds or mock_rings_module().N_SEEDS)
        return [
            dict(
                set=set_name,
                sersic_index=n,
                eps=e,
                seed=s,
                first_seed=0,
                out_dir=str(out_dir),
                save_models=options.save_models,
            )
            for n in (1, 2, 4)
            for e in (0.3, 0.6)
            for s in seeds
        ]

    return build


def run_mb_mock_fixed(job):
    """Centre, ellipticity and PA fixed at the truth; g, r, z fluxes in the ratio 1 : 0.01 : 100."""
    set_name, sersic_index, ellipticity, parameterized = (
        job["set"],
        job["sersic_index"],
        job["eps"],
        job["parameterized"],
    )
    name = f"n{sersic_index}_eps{ellipticity}_param{int(parameterized)}"
    try:
        warnings.simplefilter("ignore")
        from isoster.multiband import IsosterConfigMB, fit_image_multiband

        mock_rings = mock_rings_module()
        shape = mock_rings.SHAPE
        bands = tuple(MB_FIXED_SCALES)
        base = mb_mock_truth(mock_rings, sersic_index, ellipticity)
        images, truths, sigmas = [], {}, {}
        for band_index, band in enumerate(bands):
            scale = MB_FIXED_SCALES[band]
            truths[band] = scale * base
            sigmas[band] = np.full(shape, mock_rings.NOISE_SIGMA * scale)
            images.append(
                scale * base + np.random.default_rng([7, band_index]).normal(0.0, mock_rings.NOISE_SIGMA * scale, shape)
            )
        centre = (shape[1] / 2.0, shape[0] / 2.0)
        settings = dict(
            bands=list(bands),
            reference_band="g",
            x0=centre[0],
            y0=centre[1],
            eps=ellipticity,
            pa=mock_rings.POSITION_ANGLE,
            sma0=20.0,
            minsma=3.0,
            maxsma=300.0,
            fix_center=True,
            fix_eps=True,
            fix_pa=True,
            geometry_parameterized_solve=parameterized,
            use_eccentric_anomaly=False,
            debug=True,
        )
        config = IsosterConfigMB(**{**settings, **job.get("mb_config", {})})
        started = time.perf_counter()
        result = fit_image_multiband(images, config=config)
        fit_seconds = time.perf_counter() - started
        if parameterized:
            np.savez_compressed(
                Path(job["out_dir"]) / "truth" / f"n{sersic_index}_eps{ellipticity}.npz",
                base=base.astype(np.float32),
                **{f"scale_{b}": s for b, s in MB_FIXED_SCALES.items()},
            )
        rings, case_row = case_outcome(
            set_name, name, result["isophotes"], fit_seconds,
            {f"image_{b}": image for b, image in zip(bands, images)} | dict(truth=base),
            dict(galaxy=f"n{sersic_index}_eps{ellipticity}", geometry_parameterized_solve=parameterized, r_ref=80.0),
        )  # fmt: skip
        models = render_multiband(shape, result, bands)
        geometry = (centre[0], centre[1], ellipticity, mock_rings.POSITION_ANGLE)
        scores = []
        for band in bands:
            band_scores = score_model(
                models[band], truths[band], sigmas[band], None, geometry, 80.0, 300.0, truth_known=True
            )
            scores += score_rows(set_name, name, band, band_scores)
        return dict(rings=rings, case=case_row, scores=scores)
    except Exception:  # noqa: BLE001
        return failed_outcome(set_name, name)


def jobs_mb_mock_fixed(out_dir, options):
    return [
        dict(
            set="mb_mock_fixed",
            sersic_index=n,
            eps=e,
            parameterized=p,
            out_dir=str(out_dir),
            save_models=options.save_models,
        )
        for n, e in MB_FIXED_GALAXIES
        for p in (True, False)
    ]


# ================================================================================================
# driver
# ================================================================================================

SET_DEFINITIONS = {
    "sb_mock": (jobs_sb_mock, run_sb_mock),
    "sb_sga": (jobs_sb_sga, run_sb_sga),
    "mb_sga_default": (jobs_mb_sga("mb_sga_default"), run_mb_sga),
    "mb_sga_loose": (jobs_mb_sga("mb_sga_loose"), run_mb_sga),
    "mb_sga_perband": (jobs_mb_sga("mb_sga_perband"), run_mb_sga),
    "mb_mock": (jobs_mb_mock("mb_mock"), run_mb_mock),
    "mb_mock_loose": (jobs_mb_mock("mb_mock_loose"), run_mb_mock),
    "mb_mock_fixed": (jobs_mb_mock_fixed, run_mb_mock_fixed),
}


def worker_setup():
    """One thread per worker process, warnings off: the pool supplies the parallelism."""
    warnings.simplefilter("ignore")


def write_set(set_dir: Path, outcomes, identity, wall_seconds, n_workers):
    import pandas as pd

    def table(rows):
        frame = pd.DataFrame(rows)
        for key, value in identity.items():
            frame[key] = value
        return frame

    rings = table([row for outcome in outcomes for row in outcome["rings"]])
    cases = table([outcome["case"] for outcome in outcomes])
    scores = table([row for outcome in outcomes for row in outcome["scores"]])
    rings.to_csv(set_dir / "rings.csv", index=False)
    cases.to_csv(set_dir / "cases.csv", index=False)
    scores.to_csv(set_dir / "scores.csv", index=False)
    failed = cases[cases["error"].fillna("") != ""] if "error" in cases else cases.iloc[:0]
    meta = dict(
        identity,
        set=set_dir.name,
        n_cases=len(cases),
        n_failed=len(failed),
        n_rings=len(rings),
        wall_seconds=round(wall_seconds, 2),
        workers=n_workers,
        model_interpolation=MODEL_INTERPOLATION,
    )
    (set_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path, help="output folder (created; a set's files are replaced)")
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS, help="fit sets to run (default: all)")
    parser.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--limit", type=int, default=None, help="only the first N cases of each set (quick checks)")
    parser.add_argument("--save-models", action="store_true", help="also save every 2-D model (float32 .npz)")
    parser.add_argument(
        "--mb-mock-seeds", type=int, default=None, help="noise seeds per multi-band mock (default: all 20)"
    )
    parser.add_argument(
        "--mb-config",
        type=json.loads,
        default={},
        help="extra IsosterConfigMB settings (JSON) for every multi-band fit, for example "
        "'{\"band_noise_normalization\": false}'; they override the set's own",
    )
    args = parser.parse_args(argv)

    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(variable, "1")  # inherited by the worker processes

    identity = isoster_identity()
    checkout = Path.cwd().resolve()
    inside = Path(identity["isoster_file"]).is_relative_to(checkout)
    print(f"isoster {identity['isoster_version']} at {identity['isoster_file']}; numba available: {identity['numba']}")
    if not inside:
        print(f"WARNING: that isoster is not inside the current folder {checkout}; is this the checkout you meant?")

    args.out.mkdir(parents=True, exist_ok=True)
    run_meta_path = args.out / "meta.json"
    run_meta = json.loads(run_meta_path.read_text()) if run_meta_path.exists() else {}
    if run_meta.get("isoster_file") not in (None, identity["isoster_file"]):
        raise SystemExit(f"{args.out} holds sets of another isoster ({run_meta['isoster_file']}); use another --out")
    if run_meta.get("mb_config", {}) != args.mb_config and run_meta.get("sets"):
        raise SystemExit(
            f"{args.out} holds sets run with --mb-config {run_meta.get('mb_config', {})}; use another --out"
        )
    if args.mb_config:
        print(f"multi-band settings added to every multi-band fit: {args.mb_config}")
    run_meta.update(
        identity,
        checkout=str(checkout),
        isoster_inside_checkout=inside,
        python=platform.python_version(),
        platform=platform.platform(),
        harness=str(Path(__file__).resolve()),
        sga_isoster_root=os.environ.get("SGA_ISOSTER_ROOT", ""),
        mb_config=args.mb_config,
    )
    run_meta.setdefault("sets", {})

    total_started = time.perf_counter()
    for set_name in args.sets:
        build_jobs, run_job = SET_DEFINITIONS[set_name]
        set_dir = args.out / set_name
        (set_dir / "truth").mkdir(parents=True, exist_ok=True)
        if args.save_models:
            (set_dir / "models").mkdir(exist_ok=True)
        jobs = build_jobs(set_dir, args)[: args.limit]
        for job in jobs:
            job["mb_config"] = args.mb_config
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_setup) as pool:
            outcomes = list(pool.map(run_job, jobs))
        outcomes.sort(key=lambda outcome: outcome["case"]["case"])
        wall_seconds = time.perf_counter() - started
        meta, failed = write_set(set_dir, outcomes, identity, wall_seconds, args.workers)
        if not any((set_dir / "truth").iterdir()):
            (set_dir / "truth").rmdir()
        run_meta["sets"][set_name] = dict(
            wall_seconds=meta["wall_seconds"], n_cases=meta["n_cases"], n_failed=meta["n_failed"], n_rings=meta["n_rings"],
            limit=args.limit, mb_mock_seeds=args.mb_mock_seeds, finished=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )  # fmt: skip
        print(f"{set_name:15s} {meta['n_cases']:4d} cases, {meta['n_rings']:6d} rings, {meta['wall_seconds']:7.1f} s"
              + (f"   FAILED: {len(failed)} ({', '.join(failed['case'].astype(str)[:5])})" if len(failed) else ""))  # fmt: skip
        for _, row in failed.head(3).iterrows():
            print("   ", row["case"], "->", str(row["error"]).strip().splitlines()[-1])
        run_meta_path.write_text(json.dumps(run_meta, indent=2) + "\n")
    print(f"total {time.perf_counter() - total_started:.1f} s -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
