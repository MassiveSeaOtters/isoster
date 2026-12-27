"""
Multi-band isoster driver (``fit_image_multiband``).

Single public entry point for joint multi-band free fitting. Mirrors the
single-band :func:`isoster.driver.fit_image` orchestration:

- Central pixel record at SMA = 0 (when ``minsma <= 0``).
- First-isophote retry schedule.
- Inward growth from the anchor down to ``minsma``.
- Outward growth from the anchor out to ``maxsma``.
- Final result list assembled in ascending-SMA order.

LSB auto-lock and the outer regularization are ported from the
single-band driver with multi-band semantics: the lock trigger surface
is the joint combined gradient and the lock anchor is the converged
shared geometry. The outer regularization needs no driver state: it
damps each outward geometry step against the ring's own noise inside
the per-isophote fitter (see ``docs/10-multiband.md``).
B=1 input delegates to the existing :func:`isoster.driver.fit_image`
and returns the legacy single-band schema unmodified (decision D14).

Since 1.7.0 the joint fit runs on each band's image in units of its own
noise (``band_noise_normalization``, :mod:`isoster.multiband.band_noise_mb`):
the driver measures every band's noise scale, divides the prepared stacks by
it before any ring is read, and multiplies the flux-unit columns back at the
end, in free and forced mode alike.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray

from .._shared import (
    _first_isophote_moment_rescue,
    _flag_minor_axis_below_one_pixel,
    _prepare_input_image,
    _prepare_input_mask,
)
from ..config import IsosterConfig, revalidate_config
from ..driver import fit_image
from .band_noise_mb import (
    BandNoise,
    estimate_band_noise,
    noise_unit_sigma_bg,
    normalize_band_stacks,
    restore_flux_units,
)
from .config_mb import IsosterConfigMB
from .fitting_mb import (
    _PER_BAND_DEBUG_KEYS,
    _attach_per_band_harmonics,
    compute_harmonic_gradient_mb,
    extract_forced_photometry_mb,
    fit_isophote_mb,
    forced_short_band_indices,
)
from .sampling_mb import prepare_inputs, prepare_sampling_stack, ring_sampling_stack

ACCEPTABLE_STOP_CODES = {0, 1, 2}

# Stage-3 Stage-H: forced-photometry workflow. Mirrors single-band's
# _TEMPLATE_REQUIRED_KEYS — geometry is what we copy from the template,
# everything else (per-band intensities, harmonics) gets re-extracted
# from the multi-band image stack. Per-band ``intens_<b>`` columns may
# be present in the template (e.g. when the template is a multi-band
# result dict) but they are not required — Stage H accepts single-band
# templates too.
_TEMPLATE_REQUIRED_KEYS_MB = {"sma", "x0", "y0", "eps", "pa"}


# ---------------------------------------------------------------------------
# Lightweight helpers
# ---------------------------------------------------------------------------


def _is_acceptable(iso: Dict[str, object]) -> bool:
    return int(iso.get("stop_code", -1)) in ACCEPTABLE_STOP_CODES  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Stage-3 Stage-C: LSB auto-lock helpers (port of isoster.driver._is_lsb_isophote
# / _mark_lsb_lock_state / _build_locked_cfg, adapted to multi-band)
# ---------------------------------------------------------------------------


def _is_lsb_isophote_mb(iso: Dict[str, object], maxgerr_thresh: float) -> bool:
    """Lock-trigger predicate for the multi-band outward sweep.

    Plan section 7 S3: the trigger surface is the **joint combined
    gradient** (``grad_joint`` / ``grad_err_joint``), exposed by the
    fitter as top-level ``grad`` / ``grad_error`` row keys when
    ``debug=True``. A relative joint gradient error above
    ``maxgerr_thresh``, OR a stop_code=-1 (gradient-error stop), OR a
    non-negative joint gradient (galaxies have negative dI/da; positive
    values mean the fit has lost the profile) all count as triggering.

    None / non-finite values mean "cannot assess" and return False —
    the next isophote will get another chance to trigger.
    """
    if iso.get("stop_code") == -1:
        return True
    grad = iso.get("grad")
    grad_err = iso.get("grad_error")
    if grad is None or grad_err is None:
        return False
    try:
        grad_f = float(grad)
        grad_err_f = float(grad_err)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(grad_f) or not np.isfinite(grad_err_f) or grad_err_f == 0.0:
        return False
    if grad_f >= 0.0:
        return True
    return abs(grad_err_f / grad_f) > maxgerr_thresh


def _mark_lsb_lock_state_mb(
    iso: Dict[str, object],
    locked: bool,
    is_anchor: bool = False,
) -> None:
    """Stamp ``lsb_locked`` and ``lsb_auto_lock_anchor`` onto a multi-band
    result row. Always writes both keys so the per-isophote schema stays
    uniform and FITS round-trips cannot corrupt the flags (review B3).
    Centralized so future loop reorders cannot accidentally write the
    wrong flag."""
    iso["lsb_locked"] = bool(locked)
    iso["lsb_auto_lock_anchor"] = bool(is_anchor)


def _build_locked_cfg_mb(
    cfg: IsosterConfigMB,
    anchor_iso: Dict[str, object],
    locked_integrator: str,
) -> IsosterConfigMB:
    """Clone the multi-band config and freeze geometry to a clean anchor.

    Mirrors :func:`isoster.driver._build_locked_cfg` with two multi-
    band-specific tweaks:

    1. When ``locked_integrator='median'``, also flip
       ``fit_per_band_intens_jointly=False`` on the clone so Stage A's
       S1 validator accepts the result. The config-time validator
       already rejects ``lsb_auto_lock_integrator='median'`` ∧
       ``fit_per_band_intens_jointly=True`` (S1 × S3 composition);
       this branch makes the lock-fire path consistent regardless of
       what the user originally set.
    2. Disable the outer regularization on the clone — there is no
       geometry step left to damp once geometry is hard-locked.

    Built with ``model_copy(update=...)`` rather than one assignment per
    field: the config validates each assignment, and the intermediate states
    (fix_center=True while lsb_auto_lock is still True) are invalid on their own.
    """
    update: Dict[str, object] = {
        "x0": float(anchor_iso["x0"]),  # type: ignore[arg-type]
        "y0": float(anchor_iso["y0"]),  # type: ignore[arg-type]
        "eps": float(anchor_iso["eps"]),  # type: ignore[arg-type]
        "pa": float(anchor_iso["pa"]),  # type: ignore[arg-type]
        "fix_center": True,
        "fix_pa": True,
        "fix_eps": True,
        "integrator": locked_integrator,
        # The auto-lock has already committed; the clone should not try to
        # re-detect on its own isophotes.
        "lsb_auto_lock": False,
        # The outer regularization is meaningless once geometry is frozen.
        "use_outer_center_regularization": False,
    }
    if locked_integrator == "median":
        # Median requires the decoupled intercept mode (Stage A S1).
        update["fit_per_band_intens_jointly"] = False
    return cfg.model_copy(deep=True, update=update)


def _resolve_template_mb(template: object) -> List[Dict[str, object]]:
    """Normalize a template input into a validated, SMA-sorted list.

    Stage-3 Stage-H. Accepted input forms:

    - ``str`` or ``Path``: path to a Schema-1 multi-band FITS file
      OR a single-band FITS file. Single-band templates work because
      we only need ``sma`` / ``x0`` / ``y0`` / ``eps`` / ``pa`` —
      per-band ``intens_<b>`` columns get re-extracted from the
      multi-band image stack regardless.
    - ``dict`` with an ``'isophotes'`` key: a results dict (multi-band
      or single-band).
    - ``list`` of dicts: isophote dicts directly.

    Raises:
        TypeError: input not a recognized type.
        ValueError: template empty or any dict is missing required keys.
    """
    from pathlib import Path as _Path

    if isinstance(template, (str, _Path)):
        path_str = str(template)
        # Try multi-band first (most common Stage-H workflow); fall
        # back to single-band on the typical "MULTIBND" header miss.
        try:
            from .utils_mb import isophote_results_mb_from_fits

            loaded = isophote_results_mb_from_fits(path_str)
        except Exception:
            from ..utils import isophote_results_from_fits

            loaded = isophote_results_from_fits(path_str)
        iso_list = loaded["isophotes"]
    elif isinstance(template, dict):
        if "isophotes" not in template:
            raise ValueError(f"template dict must contain an 'isophotes' key; got keys: {sorted(template.keys())}")
        iso_list = template["isophotes"]
    elif isinstance(template, list):
        iso_list = template
    else:
        raise TypeError(
            f"template_isophotes must be a file path (str / Path), "
            f"results dict, or list of isophote dicts; got "
            f"{type(template).__name__}"
        )

    if not iso_list:
        raise ValueError("template_isophotes cannot be empty")

    for i, iso in enumerate(iso_list):
        missing = _TEMPLATE_REQUIRED_KEYS_MB - set(iso.keys())
        if missing:
            raise ValueError(
                f"template isophote at index {i} missing required keys: "
                f"{sorted(missing)}. Required: "
                f"{sorted(_TEMPLATE_REQUIRED_KEYS_MB)}."
            )

    return sorted(iso_list, key=lambda x: float(x["sma"]))


def _prepare_band_images(images: Sequence[object]) -> tuple:
    """Normalize every band image once at entry; return ``(images, masked_pixels)``.

    Each image goes through :func:`isoster._shared._prepare_input_image`: a list
    becomes an array, a non-2-D image is an error, integer pixels become float64,
    infinite pixels NaN, and a masked array hands over its mask. ``masked_pixels``
    is a per-band list of those masks (``None`` where the image was not a masked
    array). Images that need no conversion are passed on as the same objects, so
    the fit of an ordinary float image does not change.
    """
    try:
        band_images = list(images)
    except TypeError as exc:
        raise TypeError(f"images must be a sequence of 2-D arrays; got {type(images).__name__}") from exc
    prepared = [_prepare_input_image(image, label=f"images[{index}]") for index, image in enumerate(band_images)]
    return [image for image, _ in prepared], [masked for _, masked in prepared]


def _prepare_band_masks(
    masks: object,
    n_bands: int,
    image_shape: tuple,
    masked_pixels: Sequence[Optional[NDArray[np.bool_]]],
) -> object:
    """Normalize the masks of a multi-band fit once at entry, keeping their layout.

    ``None``, one array for every band, or one entry per band stay what they
    were; each array becomes boolean with every non-zero value bad
    (:func:`isoster._shared._prepare_input_mask`) and must match the image
    shape. A boolean array passes through as the same object, and an array given
    for several bands is converted once, so the compiled reads still see it as
    one mask. The mask of a masked-array image is merged into that band's mask,
    which turns a single shared mask into a per-band list only when needed.
    """
    converted: Dict[int, NDArray[np.bool_]] = {}

    def convert(mask: object, label: str) -> Optional[NDArray[np.bool_]]:
        if mask is None:
            return None
        key = id(mask)
        if key not in converted:
            converted[key] = _prepare_input_mask(mask, image_shape, label=label)
        return converted[key]

    if masks is None or isinstance(masks, np.ndarray):
        shared = convert(masks, "masks")
        if not any(extra is not None and extra.any() for extra in masked_pixels):
            return shared
        per_band: List[Optional[NDArray[np.bool_]]] = [shared] * n_bands
    else:
        per_band = [convert(mask, f"masks[{index}]") for index, mask in enumerate(masks)]
    return [
        _prepare_input_mask(mask, image_shape, extra) if extra is not None else mask
        for mask, extra in zip(per_band, masked_pixels)
    ]


def _validate_inputs(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]],
    config: IsosterConfigMB,
) -> None:
    """Cross-check shapes and band counts before any sampling happens."""
    if len(images) != len(config.bands):
        raise ValueError(
            f"len(images) ({len(images)}) does not match len(config.bands) "
            f"({len(config.bands)}). Each image must correspond to a band name."
        )
    h, w = images[0].shape
    for i, im in enumerate(images):
        if im.shape != (h, w):
            raise ValueError(f"images[{i}] shape {im.shape} does not match images[0] shape {(h, w)}.")
    # Mask shape consistency is delegated to the sampler. Variance map
    # all-or-nothing semantics likewise. We validate band counts here so
    # the user gets a clear error before any expensive call.
    n_bands = len(config.bands)
    if variance_maps is not None and not isinstance(variance_maps, np.ndarray):
        try:
            n_var = len(variance_maps)
        except TypeError as exc:
            raise TypeError(
                "variance_maps must be None, a single ndarray, or a sequence "
                f"of length {n_bands}; got non-sequence {type(variance_maps).__name__}."
            ) from exc
        if n_var != n_bands:
            raise ValueError(f"len(variance_maps) ({n_var}) does not match len(config.bands) ({n_bands}).")
    if masks is not None and not isinstance(masks, np.ndarray):
        try:
            n_masks = len(masks)
        except TypeError as exc:
            raise TypeError(
                "masks must be None, a single boolean ndarray, or a sequence "
                f"of length {n_bands}; got non-sequence {type(masks).__name__}."
            ) from exc
        if n_masks != n_bands:
            raise ValueError(f"len(masks) ({n_masks}) does not match len(config.bands) ({n_bands}).")


def _delegate_single_band(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]],
    config_mb: IsosterConfigMB,
    template_isophotes: object = None,
) -> Dict[str, object]:
    """Decision D14: B=1 input delegates to single-band fit_image."""
    warnings.warn(
        "Single-band input (len(bands)==1): delegating to "
        "isoster.fit_image. The legacy single-band schema is produced "
        "(no _<band> column suffixes, no multi-band top-level keys).",
        UserWarning,
        stacklevel=3,
    )
    image = np.asarray(images[0])
    if isinstance(masks, np.ndarray):
        mask = masks
    elif masks is None:
        mask = None
    else:
        mask = masks[0]
    if isinstance(variance_maps, np.ndarray):
        var = variance_maps
    elif variance_maps is None:
        var = None
    else:
        var = variance_maps[0]

    # Build a single-band IsosterConfig that mirrors the multi-band knobs
    # we share. Multi-band-only fields are dropped; ISOFIT/LSB-lock
    # defaults stay off.
    sb_kwargs = dict(
        x0=config_mb.x0,
        y0=config_mb.y0,
        eps=config_mb.eps,
        pa=config_mb.pa,
        sma0=config_mb.sma0,
        minsma=config_mb.minsma,
        maxsma=config_mb.maxsma,
        astep=config_mb.astep,
        linear_growth=config_mb.linear_growth,
        maxit=config_mb.maxit,
        minit=config_mb.minit,
        conver=config_mb.conver,
        convergence_scaling=config_mb.convergence_scaling,
        # A per-band sigma_bg (1.7.0) has this band's value; band_noise_normalization has
        # nothing to do with one band, whose fit does not depend on its flux units.
        sigma_bg=None if config_mb.sigma_bg is None else config_mb.resolved_sigma_bg()[config_mb.bands[0]],
        use_corrected_errors=config_mb.use_corrected_errors,
        use_lazy_gradient=config_mb.use_lazy_gradient,
        geometry_damping=config_mb.geometry_damping,
        clip_max_shift=config_mb.clip_max_shift,
        clip_max_pa=config_mb.clip_max_pa,
        clip_max_eps=config_mb.clip_max_eps,
        geometry_convergence=config_mb.geometry_convergence,
        geometry_tolerance=config_mb.geometry_tolerance,
        geometry_stable_iters=config_mb.geometry_stable_iters,
        geometry_update_mode=config_mb.geometry_update_mode,
        sclip=config_mb.sclip,
        nclip=config_mb.nclip,
        sclip_low=config_mb.sclip_low,
        sclip_high=config_mb.sclip_high,
        fflag=config_mb.fflag,
        maxgerr=config_mb.maxgerr,
        fix_center=config_mb.fix_center,
        fix_pa=config_mb.fix_pa,
        fix_eps=config_mb.fix_eps,
        compute_errors=config_mb.compute_errors,
        compute_deviations=config_mb.compute_deviations,
        full_photometry=config_mb.full_photometry,
        debug=config_mb.debug,
        integrator=config_mb.integrator,
        use_eccentric_anomaly=config_mb.use_eccentric_anomaly,
        sampling_interpolation=config_mb.sampling_interpolation,
        sampling_cubic_min_sma=config_mb.sampling_cubic_min_sma,
        sampling_cubic_max_sma=config_mb.sampling_cubic_max_sma,
        permissive_geometry=config_mb.permissive_geometry,
        max_retry_first_isophote=config_mb.max_retry_first_isophote,
        first_isophote_fail_count=config_mb.first_isophote_fail_count,
        # Feature families shared by both configs (M6: these were silently
        # dropped on delegation, e.g. a B=1 run with compute_cog=True or
        # lsb_auto_lock=True produced a fit without those features).
        compute_cog=config_mb.compute_cog,
        harmonic_orders=config_mb.harmonic_orders,
        lsb_auto_lock=config_mb.lsb_auto_lock,
        lsb_auto_lock_maxgerr=config_mb.lsb_auto_lock_maxgerr,
        lsb_auto_lock_debounce=config_mb.lsb_auto_lock_debounce,
        lsb_auto_lock_integrator=config_mb.lsb_auto_lock_integrator,
        use_outer_center_regularization=config_mb.use_outer_center_regularization,
        outer_reg_strength=config_mb.outer_reg_strength,
        outer_reg_tolerance=config_mb.outer_reg_tolerance,
        outer_reg_sma_onset=config_mb.outer_reg_sma_onset,
        outer_reg_sma_width=config_mb.outer_reg_sma_width,
        use_central_regularization=config_mb.use_central_regularization,
        central_reg_strength=config_mb.central_reg_strength,
        central_reg_weights=config_mb.central_reg_weights,
        central_reg_sma_threshold=config_mb.central_reg_sma_threshold,
    )
    cfg_sb = IsosterConfig(**sb_kwargs)
    return fit_image(image, mask=mask, config=cfg_sb, variance_map=var, template_isophotes=template_isophotes)


def _first_isophote_perturbations(
    sma0: float,
    eps: float,
    pa: float,
    max_retries: int,
    fix_eps: bool = False,
    fix_pa: bool = False,
) -> List[tuple]:
    """Mirror :func:`isoster.driver._first_isophote_perturbations` (fixed eps / pa held)."""
    schedule = [
        (0.8, eps, pa),
        (1.3, eps, pa),
        (0.6, 0.05, pa),
        (1.5, eps, pa + np.pi / 4),
        (0.5, 0.05, pa + np.pi / 2),
    ]
    extended_factors = [0.4, 0.7, 1.1, 1.6, 2.0]
    for i, factor in enumerate(extended_factors):
        ext_eps = 0.05 if i % 2 == 0 else eps
        ext_pa = pa + (i + 1) * np.pi / 6
        schedule.append((factor, ext_eps, ext_pa))
    out: List[tuple] = []
    for i in range(min(max_retries, len(schedule))):
        sma_factor, eps_new, pa_new = schedule[i]
        sma_new = max(1.0, sma0 * sma_factor)
        eps_new = eps if fix_eps else min(max(0.0, eps_new), 0.99)
        pa_new = pa if fix_pa else pa_new
        out.append((sma_new, eps_new, pa_new))
    return out


def _validate_non_negative_error_fields(isophotes: Sequence[Dict[str, object]]) -> None:
    """Mirror the single-band validator: any negative error => hard error."""
    for idx, iso in enumerate(isophotes):
        for field, value in iso.items():
            if not field.endswith(("_err", "_error")):
                continue
            try:
                v = float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if np.isfinite(v) and v < 0.0:
                raise ValueError(
                    f"multiband isoster produced negative error value (field={field}, index={idx}, value={v})"
                )


# ---------------------------------------------------------------------------
# Central pixel (multi-band)
# ---------------------------------------------------------------------------


# Flux ratio between bands above which the opt-in amplitude solve
# (geometry_parameterized_solve=False) is warned about. Measured on a two-band Sersic mock
# with a quarter masked (outputs/benchmark_prepaper_fixes/u3/d_flux_ratio.log): the faint
# band's median intensity error over the default solve's is +7 % at a ratio of 30, +21 %
# at 100, x2.3 at 1e3 and x19 at 1e4.
AMPLITUDE_SOLVE_FLUX_RATIO_WARNING = 30.0


def _warn_amplitude_solve_flux_ratio(anchor_iso: Dict[str, object], config: IsosterConfigMB) -> None:
    """Warn when the amplitude solve meets bands whose intensities differ by more than the threshold.

    The shared harmonic amplitude of ``geometry_parameterized_solve=False`` is in the
    units the solve reads, set by the band with the largest numbers; on a partial ring
    the sin/cos columns are no longer orthogonal to the intercepts and a faint band's
    intercept absorbs the bright band's harmonics. The bands' scales are their
    intensities at the first accepted ring. With ``band_noise_normalization`` (1.7.0)
    those are in each band's noise units, so the ratio compares signal-to-noise: bands
    that differ only in flux units no longer warn, and no longer leak.
    """
    levels = [abs(float(anchor_iso[f"intens_{b}"])) for b in config.bands]  # type: ignore[arg-type]
    levels = [level for level in levels if np.isfinite(level) and level > 0.0]
    if len(levels) >= 2 and max(levels) > AMPLITUDE_SOLVE_FLUX_RATIO_WARNING * min(levels):
        warnings.warn(
            f"geometry_parameterized_solve=False with band intensities differing by a factor of "
            f"{max(levels) / min(levels):.3g} at sma={float(anchor_iso['sma']):.2f} "  # type: ignore[arg-type]
            f"(more than {AMPLITUDE_SOLVE_FLUX_RATIO_WARNING:g}; in each band's noise units when "
            f"band_noise_normalization is on): the shared amplitude is set by the band with the "
            f"largest numbers, so its harmonics leak into the faint band's intensity on partial "
            f"rings. Use the default geometry_parameterized_solve=True.",
            UserWarning,
            stacklevel=4,
        )


def _fit_central_pixel_mb(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    x0: float,
    y0: float,
    config: IsosterConfigMB,
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]] = None,
) -> Dict[str, object]:
    """Per-band central-pixel record at SMA=0.

    When ``variance_maps`` is provided (WLS mode), ``intens_err_<b>`` is
    set to ``sqrt(variance_maps_b[iy, ix])`` (review fix H3). In OLS
    mode the central pixel still reports ``intens_err_<b>=0.0`` because
    a single sample admits no internal error estimate. ``rms_<b>``
    remains ``0.0`` in both modes — RMS is the ring-residual scatter
    around the harmonic model and is undefined for a single pixel.
    """
    bands = list(config.bands)
    debug = bool(config.debug)
    h, w = np.asarray(images[0]).shape
    iy = int(np.round(y0))
    ix = int(np.round(x0))
    in_bounds = 0 <= iy < h and 0 <= ix < w

    row: Dict[str, object] = {
        "sma": 0.0,
        "x0": x0,
        "y0": y0,
        "eps": 0.0,
        "pa": 0.0,
        "x0_err": 0.0,
        "y0_err": 0.0,
        "eps_err": 0.0,
        "pa_err": 0.0,
        "rms": 0.0,
        "stop_code": 0 if in_bounds else -1,
        "niter": 0,
        "valid": in_bounds,
        "use_eccentric_anomaly": config.use_eccentric_anomaly,
        "tflux_e": float("nan"),
        "tflux_c": float("nan"),
        "npix_e": 0,
        "npix_c": 0,
        # Unconditional like every other row (M13: mixed presence produced
        # masked FITS cells); the central pixel is one sample, not a ring.
        "ndata": 1 if in_bounds else 0,
        "nflag": 0,
    }
    for b_idx, b in enumerate(bands):
        if in_bounds:
            mask_b = None
            if isinstance(masks, np.ndarray):
                mask_b = masks
            elif masks is not None:
                mask_b = masks[b_idx]
            val = float(np.asarray(images[b_idx])[iy, ix])
            valid_b = True
            if mask_b is not None and bool(mask_b[iy, ix]):
                valid_b = False
                val = float("nan")
        else:
            val = float("nan")
            valid_b = False
        row[f"intens_{b}"] = val if valid_b else float("nan")

        # Review fix H3: under WLS, the per-pixel variance map gives an
        # honest standard error at the central pixel. Under OLS (no
        # variance map) keep the legacy 0.0 — a single sample admits no
        # internal error estimate.
        intens_err_b = 0.0
        if valid_b and variance_maps is not None:
            if isinstance(variance_maps, np.ndarray):
                # Single (H, W) ndarray broadcast to all bands.
                var_b = variance_maps
            else:
                var_b = variance_maps[b_idx]
            try:
                v = float(np.asarray(var_b)[iy, ix])
                if np.isfinite(v) and v > 0.0:
                    intens_err_b = float(np.sqrt(v))
            except (IndexError, TypeError):
                intens_err_b = 0.0
        row[f"intens_err_{b}"] = intens_err_b
        row[f"rms_{b}"] = 0.0
        for n_order in config.harmonic_orders:
            for prefix in ("a", "b"):
                row[f"{prefix}{int(n_order)}_{b}"] = 0.0
                row[f"{prefix}{int(n_order)}_err_{b}"] = 0.0
        if debug:
            for key in _PER_BAND_DEBUG_KEYS:
                row[f"{key}_{b}"] = float("nan")
        # D9 backport: per-band surviving-sample count. The central pixel
        # is a single point, not a ring, so a value of 1 (or 0 if masked)
        # is the most honest report.
        row[f"n_valid_{b}"] = 1 if valid_b else 0
        row[f"usable_fraction_{b}"] = 1.0 if valid_b else 0.0  # one pixel, not a ring
        if config.full_photometry:
            # The ring rows carry per-band aperture totals; an aperture of sma 0 has
            # none, as the shared tflux_e / npix_e above (a column missing on one row is
            # masked in FITS).
            row[f"tflux_e_{b}"] = float("nan")
            row[f"tflux_c_{b}"] = float("nan")
            row[f"npix_e_{b}"] = 0
            row[f"npix_c_{b}"] = 0
    return row


def _fit_image_template_forced_mb(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    config: IsosterConfigMB,
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]],
    template: object,
    prepared: Dict[str, object],
) -> Dict[str, object]:
    """Stage-3 Stage-H: walk a template isophote list and run forced
    multi-band extraction at each row's geometry.

    Mirrors single-band ``isoster.driver._fit_image_template_forced``.
    Per-row dispatch:

    - ``sma == 0`` → :func:`_fit_central_pixel_mb` (per-band central
      record).
    - otherwise → :func:`isoster.multiband.fitting_mb.extract_forced_photometry_mb`
      (per-band ring extraction at the template's exact geometry).

    Validators (warn-and-ignore):

    - ``lsb_auto_lock=True`` — meaningless under forced extraction
      (no outward sweep that could trigger the lock).
    - ``use_outer_center_regularization=True`` — meaningless (no
      iteration loop that consumes the damping term).
    - ``use_central_regularization=True`` — meaningless (no
      iteration loop that consumes the selector penalty).
    - ``harmonic_combination='ref'`` — meaningless (no joint solve
      to bypass; geometry is fixed).
    - ``loose_validity=True`` — meaningless: forced extraction
      always uses shared-validity sampling (review fix B2).
    - ``multiband_higher_harmonics ∈ {shared, simultaneous_in_loop,
      simultaneous_original}`` — meaningless (review fix B2): the
      forced post-hoc harmonic step runs only the per-band
      independent path; non-independent modes need the iteration-
      loop joint solve that the forced workflow bypasses.

    The forced path otherwise composes cleanly with all other
    Stage-3 features. ``compute_cog=True`` is the primary use case
    on top of forced extraction (per-band CoG against a fixed
    geometry).
    """
    template_list = _resolve_template_mb(template)
    # Same stacks and ring-read kernel as a free fit, prepared once for the whole
    # template by fit_image_multiband (in noise units when band_noise_normalization is
    # on: forced photometry is normalized like a free fit, so its columns have the
    # same units and the result records the same noise scales).
    image_stack = prepared["image_stack"]
    masks_resolved = prepared["masks_resolved"]
    var_stack = prepared["var_stack"]
    sampling_stack = prepared["sampling_stack"]
    interpolation_order = prepared["interpolation_order"]

    # Warn-and-ignore validators. The features are no-ops in forced
    # mode but their being on indicates the user may have a config
    # mistake; surface it via a clear UserWarning.
    forced_noop_features = []
    if config.lsb_auto_lock:
        forced_noop_features.append("lsb_auto_lock")
    if config.use_outer_center_regularization:
        forced_noop_features.append("use_outer_center_regularization")
    if config.use_central_regularization:
        forced_noop_features.append("use_central_regularization")
    if config.harmonic_combination == "ref":
        forced_noop_features.append("harmonic_combination='ref'")
    # ``loose_validity`` used to belong here: forced extraction always ran
    # shared-validity sampling and silently ignored the flag. It is now honoured
    # end to end — per-band sampling, per-band clipping, per-band statistics and
    # jagged harmonics — so the warning would be false.
    if config.multiband_higher_harmonics != "independent":
        forced_noop_features.append(f"multiband_higher_harmonics='{config.multiband_higher_harmonics}'")
    if forced_noop_features:
        warnings.warn(
            "template_isophotes=<provided> bypasses the iteration loop, "
            "so the following config features have no effect in forced "
            f"mode and are silently ignored: {', '.join(forced_noop_features)}.",
            UserWarning,
            stacklevel=3,
        )

    bands = list(config.bands)

    # Stage-H.1: capture per-row raw ring data so we can compute per-
    # band gradients post-hoc (via np.gradient on each band's intens
    # column) and fill harmonic deviations using
    # _attach_per_band_harmonics. Mirrors the iteration loop's per-band
    # harmonic path.
    do_harmonics = bool(config.compute_deviations and len(config.harmonic_orders) > 0)

    isophotes: List[Dict[str, object]] = []
    ring_data_per_row: List[object] = []  # MultiIsophoteData | None per row
    for template_iso in template_list:
        sma = float(template_iso["sma"])  # type: ignore[arg-type]
        if sma == 0.0:
            iso = _fit_central_pixel_mb(
                images,
                masks,
                float(template_iso["x0"]),
                float(template_iso["y0"]),  # type: ignore[arg-type]
                config,
                variance_maps=variance_maps,
            )
            ring_data_per_row.append(None)  # central pixel: no ring
        else:
            if do_harmonics:
                iso, ring = extract_forced_photometry_mb(
                    images=images,
                    masks=masks,
                    x0=float(template_iso["x0"]),  # type: ignore[arg-type]
                    y0=float(template_iso["y0"]),  # type: ignore[arg-type]
                    sma=sma,
                    eps=float(template_iso["eps"]),  # type: ignore[arg-type]
                    pa=float(template_iso["pa"]),  # type: ignore[arg-type]
                    bands=bands,
                    config=config,
                    variance_maps=variance_maps,
                    return_ring_data=True,
                    **prepared,
                )
                ring_data_per_row.append(ring)
            else:
                iso = extract_forced_photometry_mb(
                    images=images,
                    masks=masks,
                    x0=float(template_iso["x0"]),  # type: ignore[arg-type]
                    y0=float(template_iso["y0"]),  # type: ignore[arg-type]
                    sma=sma,
                    eps=float(template_iso["eps"]),  # type: ignore[arg-type]
                    pa=float(template_iso["pa"]),  # type: ignore[arg-type]
                    bands=bands,
                    config=config,
                    variance_maps=variance_maps,
                    **prepared,
                )
                ring_data_per_row.append(None)
        isophotes.append(iso)

    # Stage-H.1 second pass: fill the zero-initialized harmonic columns.
    # Each band is normalized by the centred gradient measured on the row's
    # own ellipse (compute_harmonic_gradient_mb), the same one a free fit
    # uses. A band without a usable gradient keeps zero harmonics. Rows whose
    # ring_data is None (central pixel or empty extraction) are skipped.
    if do_harmonics:
        for iso, ring in zip(isophotes, ring_data_per_row):
            if ring is None:
                continue
            row_sma = float(iso["sma"])  # type: ignore[arg-type]
            row_stack, row_order = ring_sampling_stack(
                config, row_sma, image_stack, sampling_stack, interpolation_order
            )
            harmonic_gradients = compute_harmonic_gradient_mb(
                image_stack,
                masks_resolved,
                var_stack,
                {key: float(iso[key]) for key in ("x0", "y0", "sma", "eps", "pa")},  # type: ignore[arg-type]
                config,
                sampling_stack=row_stack,
                interpolation_order=row_order,
            )
            per_band_grad = [gradient if gradient is not None else 0.0 for gradient in harmonic_gradients]
            # ``grad_<b>`` is what the plot-time normalization reads on forced
            # rows (review fix B3); NaN where the gradient could not be measured.
            for b, gradient in zip(bands, harmonic_gradients):
                iso[f"grad_{b}"] = gradient if gradient is not None else float("nan")
                if config.debug:
                    iso[f"grad_harmonic_{b}"] = iso[f"grad_{b}"]
            # Under loose validity each band kept its own samples, so hand the
            # attacher the jagged lists; it accepts either layout. Passing the
            # rectangular intersection view instead would compute each band's
            # harmonics on samples other bands happened to share.
            if ring.intens_per_band is not None:
                harmonic_angles = ring.phi_per_band
                harmonic_intens = ring.intens_per_band
                harmonic_variances = ring.variances_per_band
            else:
                harmonic_angles = ring.angles
                harmonic_intens = ring.intens
                harmonic_variances = ring.variances
            _attach_per_band_harmonics(
                iso,
                bands,
                harmonic_angles,
                harmonic_intens,
                harmonic_variances,
                float(iso["sma"]),  # type: ignore[arg-type]
                per_band_grad,
                harmonic_orders=config.harmonic_orders,
                # A band with fewer than MIN_RING_SAMPLES samples keeps its NaN marker.
                dropped_band_indices=forced_short_band_indices(harmonic_intens),
            )

    _validate_non_negative_error_fields(isophotes)
    _flag_minor_axis_below_one_pixel(isophotes)

    # Stage-3 Stage-D: per-band CoG composes with forced extraction.
    if config.compute_cog and isophotes:
        from .cog_mb import add_cog_mb_to_isophotes, compute_cog_mb

        cog_results = compute_cog_mb(
            isophotes,
            bands=list(config.bands),
            fix_center=True,  # geometry is pinned by template — no fits
            fix_geometry=True,
        )
        add_cog_mb_to_isophotes(isophotes, list(config.bands), cog_results)

    result: Dict[str, object] = {
        "isophotes": isophotes,
        "config": config,
        "bands": list(config.bands),
        "multiband": True,
        "harmonic_combination": config.harmonic_combination,
        "reference_band": config.reference_band,
        "band_weights": config.resolved_band_weights(),
        "variance_mode": config.variance_mode or ("wls" if variance_maps is not None else "ols"),
        "fit_per_band_intens_jointly": config.fit_per_band_intens_jointly,
        "loose_validity": config.loose_validity,
        "multiband_higher_harmonics": config.multiband_higher_harmonics,
        "harmonic_orders": list(config.harmonic_orders),
        # Forced mode always measures per-band, already-normalized harmonics
        # (_attach_per_band_harmonics), so nothing may normalize them again at plot time.
        "harmonics_shared": False,
        # Stage-H: surface forced-mode metadata so downstream tooling
        # can detect the workflow and show appropriate banners.
        "forced_photometry_mode": True,
        "template_n_isophotes": len(template_list),
    }
    return result


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def fit_image_multiband(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]] = None,
    config: Optional[IsosterConfigMB] = None,
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]] = None,
    *,
    template_isophotes: object = None,
) -> Dict[str, object]:
    """
    Fit isophotes jointly across multiple aligned same-pixel-grid images.

    The default configuration is supported as of 2026-08-15. The
    ``simultaneous_*`` higher-harmonic modes are experimental and emit a
    ``UserWarning`` when selected; ``loose_validity=True`` is supported but
    non-default and does **not** warn (see
    :class:`~isoster.multiband.config_mb.IsosterConfigMB`). The public
    API and the Schema-1 output layout may still change between
    releases. See ``docs/10-multiband.md`` for the user-facing
    reference.

    Single shared geometry per SMA, per-band intensities and per-band
    harmonic deviations. Replaces the traditional forced-photometry
    workflow (decision D1).

    Parameters
    ----------
    images : sequence of ndarray
        ``B`` aligned images of shape ``(H, W)``. The order must match
        ``config.bands``.
    masks : None | ndarray | sequence of (ndarray|None), optional
        Bad-pixel masks. See :func:`isoster.multiband.sampling_mb.extract_isophote_data_multi`.
    config : IsosterConfigMB
        Multi-band configuration. ``bands`` and ``reference_band`` are
        required; everything else has sensible defaults.
    variance_maps : None | ndarray | sequence of ndarray, optional
        Per-pixel variance for WLS. All-or-nothing.
    template_isophotes : path / dict / list, optional
        **Stage-3 Stage-H forced-photometry mode.** When provided,
        bypass the iteration loop entirely and run forced extraction
        at the template's exact ``(sma, x0, y0, eps, pa)`` geometry on
        every band simultaneously. Accepts a Schema-1 multi-band FITS
        path, a single-band FITS path, a result dict (multi- or
        single-band), or a list of isophote dicts. Common workflow:
        run single-band ``isoster.fit_image`` on a deep band first,
        then pass the result here to extract per-band profiles at
        bit-identical geometry in one call (more efficient than
        running single-band ``B`` times). Validators warn-and-ignore
        ``lsb_auto_lock`` / ``use_outer_center_regularization`` /
        ``use_central_regularization`` / ``harmonic_combination='ref'``
        in this mode (the iteration loop, the inward / outward
        sweeps, the reference-geom build, and the lock state machine
        all become no-ops).

    Returns
    -------
    result : dict
        ``result['isophotes']`` is a list of per-isophote dicts in
        ascending SMA order. ``result['config']`` is the resolved
        :class:`IsosterConfigMB`. Multi-band top-level keys (decision D14):
        ``'bands'``, ``'multiband'``, ``'harmonic_combination'``,
        ``'reference_band'``, ``'band_weights'``, ``'variance_mode'``,
        ``'fit_per_band_intens_jointly'``, ``'loose_validity'``,
        ``'multiband_higher_harmonics'``, ``'harmonic_orders'``, and
        ``'harmonics_shared'`` (False when
        ``multiband_higher_harmonics='independent'``, and always in forced mode).
        Conditional keys: ``'first_isophote_failure'`` when the anchor
        and all retry/probe/rescue attempts fail,
        ``'first_isophote_moment_rescue'`` when the second-moment rescue
        (moments of the reference band) supplied the first ring,
        ``'first_isophote_retry_log'`` when first-isophote retries were
        attempted, and
        ``'lsb_auto_lock'`` / ``'lsb_auto_lock_sma'`` /
        ``'lsb_auto_lock_anchor_sma'`` / ``'lsb_auto_lock_count'`` when
        ``config.lsb_auto_lock`` is enabled.
        In forced-photometry mode the result also carries
        ``'forced_photometry_mode': True`` and
        ``'template_n_isophotes': len(template)``.
        With ``config.band_noise_normalization`` (default, 1.7.0), free and
        forced alike: ``'band_noise_scales'`` (``{band: s_b}``, each band's
        noise scale in its flux units) and ``'band_noise_sources'``
        (``{band: 'given' | 'variance_map' | 'image' | 'fallback'}``).

    Notes
    -----
    When ``len(config.bands) == 1`` this delegates to
    :func:`isoster.fit_image` and returns the legacy single-band schema
    unmodified (with an informational warning).

    With ``config.band_noise_normalization=True`` (default since 1.7.0) every
    band is divided by its own noise scale before the fit and every column in
    a band's flux units is multiplied back afterwards
    (:mod:`isoster.multiband.band_noise_mb`), so the fit does not depend on
    any band's flux units. The pooled ``grad``, ``grad_error`` and ``rms``
    columns are then in units of each band's noise (dimensionless). ``False``
    gives the 1.6.0 fit (to rounding since 1.8.0, apart from its ``fix_pa`` and
    central-regularization corrections). The per-ring function
    :func:`~isoster.multiband.fitting_mb.fit_isophote_mb` is not normalized:
    it fits the arrays it is given.
    """
    if config is None:
        raise ValueError("config is required (IsosterConfigMB with bands and reference_band)")
    # A config changed through model_copy(update=...) has skipped validation.
    config = revalidate_config(config)
    # One float image and one boolean mask per band for every read path, in free and
    # forced mode alike (see _prepare_band_images / _prepare_band_masks).
    images, masked_pixels = _prepare_band_images(images)
    _validate_inputs(images, masks, variance_maps, config)
    masks = _prepare_band_masks(masks, len(config.bands), images[0].shape, masked_pixels)

    # B=1 fallback (decision D14).
    if len(config.bands) == 1:
        return _delegate_single_band(images, masks, variance_maps, config, template_isophotes=template_isophotes)

    # Surface the variance mode on the resolved config so it lands in
    # the FITS CONFIG HDU later. Review fix H1: build a model_copy with
    # the override rather than mutating the user's instance — reusing
    # the same config across an OLS run followed by a WLS run (or vice
    # versa) previously leaked the prior run's variance_mode into the
    # user's instance. ``config.model_copy(update={...})`` returns a
    # fresh, internally-resolved config that the driver threads through
    # the rest of the fit; the caller's original instance is untouched.
    variance_mode = "wls" if variance_maps is not None else "ols"
    config = config.model_copy(update={"variance_mode": variance_mode})

    # Pre-resolve image / mask / variance arrays exactly once and reuse
    # across every per-isophote call. This is the dominant performance
    # win identified in Stage-1 benchmarking (decision D19).
    image_stack, masks_resolved, var_stack = prepare_inputs(
        images,
        masks,
        variance_maps,
    )

    # 1.7.0: bring every band to its own noise units, so nothing the fitter compares
    # across bands depends on a band's flux units (band_noise_mb). The stacks are the
    # driver's copies; the per-band views replace the caller's images and maps for
    # every read path (central pixel, aperture photometry), and sigma_bg follows.
    fit_config = config
    band_noise: Optional[BandNoise] = None
    if config.band_noise_normalization:
        band_noise = estimate_band_noise(image_stack, var_stack, config)
        normalize_band_stacks(image_stack, var_stack, band_noise)
        images = list(image_stack)
        variance_maps = None if var_stack is None else list(var_stack)
        if config.sigma_bg is not None:
            fit_config = config.model_copy(update={"sigma_bg": noise_unit_sigma_bg(config, band_noise)})

    # Ring-read kernel, prepared once per fit (spline coefficients per band for
    # cubic) and threaded through every per-isophote call like the stacks above.
    sampling_stack, interpolation_order = prepare_sampling_stack(image_stack, config.sampling_interpolation)
    prepared = dict(
        image_stack=image_stack,
        masks_resolved=masks_resolved,
        var_stack=var_stack,
        sampling_stack=sampling_stack,
        interpolation_order=interpolation_order,
    )

    # Stage-3 Stage-H: forced-photometry mode bypasses everything else.
    # Validators warn-and-ignore the iteration-only features that are
    # meaningless under forced extraction (lsb_auto_lock, outer-reg,
    # central-reg, harmonic_combination='ref'); the dispatcher returns
    # the standard multi-band result-dict shape.
    if template_isophotes is not None:
        result = _fit_image_template_forced_mb(images, masks, fit_config, variance_maps, template_isophotes, prepared)
    else:
        result = _fit_image_free_mb(images, masks, fit_config, variance_maps, prepared)

    if band_noise is not None:
        # Back to each band's flux units; the pooled grad, grad_error and rms stay in
        # noise units. The result records the user's config and the scales used.
        restore_flux_units(
            result["isophotes"],  # type: ignore[arg-type]
            config.bands,
            band_noise,
            config.harmonic_orders,
            bool(result["harmonics_shared"]),
        )
        result["config"] = config
        result.update(band_noise.result_keys(config.bands))
    return result


def _fit_image_free_mb(
    images: Sequence[NDArray[np.floating]],
    masks: Union[None, NDArray[np.bool_], Sequence[Optional[NDArray[np.bool_]]]],
    config: IsosterConfigMB,
    variance_maps: Union[None, NDArray[np.floating], Sequence[NDArray[np.floating]]],
    prepared: Dict[str, object],
) -> Dict[str, object]:
    """The free joint fit: first isophote (with retries and the moment rescue), inward and
    outward growth, the central pixel, the LSB lock and the curve of growth.

    ``prepared`` holds the stacks and the ring-read kernel :func:`fit_image_multiband`
    built once (``image_stack``, ``masks_resolved``, ``var_stack``, ``sampling_stack``,
    ``interpolation_order``); ``images`` and ``variance_maps`` are the matching per-band
    arrays, in noise units when ``band_noise_normalization`` is on.
    """
    image_stack = prepared["image_stack"]
    masks_resolved = prepared["masks_resolved"]
    var_stack = prepared["var_stack"]
    sampling_stack = prepared["sampling_stack"]
    interpolation_order = prepared["interpolation_order"]

    h, w = np.asarray(images[0]).shape
    # Default centre: the middle of the pixel grid, (w - 1) / 2 (w / 2 until 1.6.0).
    x0 = config.x0 if config.x0 is not None else (w - 1) / 2.0
    y0 = config.y0 if config.y0 is not None else (h - 1) / 2.0
    sma0 = config.sma0
    minsma = config.minsma
    maxsma = config.maxsma if config.maxsma is not None else float(np.hypot(h, w) / 2.0)
    astep = config.astep
    linear_growth = config.linear_growth

    # First isophote at sma0.
    start_geometry = {"x0": x0, "y0": y0, "eps": config.eps, "pa": config.pa}
    first_iso = fit_isophote_mb(
        images,
        masks,
        sma0,
        start_geometry,
        config,
        variance_maps=variance_maps,
        image_stack=image_stack,
        masks_resolved=masks_resolved,
        var_stack=var_stack,
        sampling_stack=sampling_stack,
        interpolation_order=interpolation_order,
    )

    retry_log: List[Dict[str, object]] = []
    if not _is_acceptable(first_iso) and config.max_retry_first_isophote > 0:
        perturbations = _first_isophote_perturbations(
            sma0,
            config.eps,
            config.pa,
            config.max_retry_first_isophote,
            fix_eps=config.fix_eps,
            fix_pa=config.fix_pa,
        )
        for attempt_idx, (sma0_try, eps_try, pa_try) in enumerate(perturbations, start=1):
            retry_geom = {"x0": x0, "y0": y0, "eps": eps_try, "pa": pa_try}
            cand = fit_isophote_mb(
                images,
                masks,
                sma0_try,
                retry_geom,
                config,
                variance_maps=variance_maps,
                image_stack=image_stack,
                masks_resolved=masks_resolved,
                var_stack=var_stack,
                sampling_stack=sampling_stack,
                interpolation_order=interpolation_order,
            )
            retry_log.append(
                {
                    "attempt": attempt_idx,
                    "sma0": sma0_try,
                    "eps": eps_try,
                    "pa": pa_try,
                    "stop_code": cand["stop_code"],
                }
            )
            if _is_acceptable(cand):
                first_iso = cand
                sma0 = sma0_try
                break

    anchor_iso: Optional[Dict[str, object]] = None
    first_isophote_failure = False
    moment_rescue = False
    if _is_acceptable(first_iso):
        anchor_iso = first_iso
    else:
        failed_initial = [first_iso]
        probe_sma = sma0
        n_extra_probes = config.first_isophote_fail_count - 1
        for _ in range(n_extra_probes):
            probe_sma = probe_sma + astep if linear_growth else probe_sma * (1.0 + astep)
            if probe_sma > maxsma:
                break
            probe_iso = fit_isophote_mb(
                images,
                masks,
                probe_sma,
                start_geometry,
                config,
                variance_maps=variance_maps,
                image_stack=image_stack,
                masks_resolved=masks_resolved,
                var_stack=var_stack,
                sampling_stack=sampling_stack,
                interpolation_order=interpolation_order,
            )
            failed_initial.append(probe_iso)
            if _is_acceptable(probe_iso):
                anchor_iso = probe_iso
                sma0 = probe_sma
                break
        # Last resort for very flat galaxies (1.6.0), as in single-band: a first ring
        # started from the second moments of the reference band, at sma0 and 2 * sma0.
        if anchor_iso is None and config.max_retry_first_isophote > 0:
            reference_index = list(config.bands).index(config.reference_band)

            def fit_rescue_ring(sma_try: float, geometry: Dict[str, float]) -> Dict[str, object]:
                return fit_isophote_mb(
                    images,
                    masks,
                    sma_try,
                    geometry,
                    config,
                    variance_maps=variance_maps,
                    image_stack=image_stack,
                    masks_resolved=masks_resolved,
                    var_stack=var_stack,
                    sampling_stack=sampling_stack,
                    interpolation_order=interpolation_order,
                )

            rescue = _first_isophote_moment_rescue(
                image_stack[reference_index],
                masks_resolved[reference_index],
                x0,
                y0,
                config.sma0,
                maxsma,
                fit_rescue_ring,
                _is_acceptable,
                retry_log,
                fixed_eps=config.eps if config.fix_eps else None,
                fixed_pa=config.pa if config.fix_pa else None,
            )
            if rescue is not None:
                anchor_iso, sma0, rescue_eps, rescue_pa = rescue
                moment_rescue = True
                warnings.warn(
                    f"FIRST_ISOPHOTE_MOMENT_RESCUE (multiband): the first isophote failed "
                    f"from the configured start (eps={config.eps:.3f}, pa={config.pa:.3f}) and "
                    f"from every retry; it was fitted at sma={sma0:.2f} from the second "
                    f"moments of the reference band {config.reference_band!r} "
                    f"(eps={rescue_eps:.3f}, pa={rescue_pa:.3f}). Variance maps or a starting "
                    f"geometry closer to the galaxy's usually avoid the rescue.",
                    RuntimeWarning,
                    stacklevel=3,
                )

        if anchor_iso is None:
            first_isophote_failure = True
            stop_codes = [iso["stop_code"] for iso in failed_initial]
            if config.max_retry_first_isophote > 0:
                advice = (
                    f"The {len(retry_log)} retries in result['first_isophote_retry_log'] "
                    f"failed too. Consider variance maps or a starting sma0, eps and pa "
                    f"closer to the galaxy's."
                )
            else:
                advice = (
                    "Consider adjusting sma0 or the initial geometry, or setting "
                    "max_retry_first_isophote > 0 (retries and the moment rescue)."
                )
            warnings.warn(
                f"FIRST_FEW_ISOPHOTE_FAILURE (multiband): the first {len(failed_initial)} "
                f"isophotes (starting sma0={config.sma0:.2f}) all failed with stop "
                f"codes {stop_codes}. {advice}",
                RuntimeWarning,
                stacklevel=3,
            )

    if anchor_iso is not None and not config.geometry_parameterized_solve:
        _warn_amplitude_solve_flux_ratio(anchor_iso, config)

    # Inward growth.
    inwards_results: List[Dict[str, object]] = []
    if minsma < sma0 and anchor_iso is not None:
        current_iso: Dict[str, object] = anchor_iso
        current_sma = float(anchor_iso["sma"])  # type: ignore[arg-type]
        while True:
            next_sma = current_sma - astep if linear_growth else current_sma / (1.0 + astep)
            limit_sma = max(minsma, 0.5)
            if next_sma < limit_sma:
                break
            current_sma = next_sma
            current_geom = {
                "x0": float(current_iso["x0"]),  # type: ignore[arg-type]
                "y0": float(current_iso["y0"]),  # type: ignore[arg-type]
                "eps": float(current_iso["eps"]),  # type: ignore[arg-type]
                "pa": float(current_iso["pa"]),  # type: ignore[arg-type]
            }
            next_iso = fit_isophote_mb(
                images,
                masks,
                current_sma,
                current_geom,
                config,
                going_inwards=True,
                previous_geometry=current_geom,
                variance_maps=variance_maps,
                image_stack=image_stack,
                masks_resolved=masks_resolved,
                var_stack=var_stack,
                sampling_stack=sampling_stack,
                interpolation_order=interpolation_order,
            )
            inwards_results.append(next_iso)
            if _is_acceptable(next_iso) or config.permissive_geometry:
                current_iso = next_iso

    # Central-pixel record (when minsma <= 0), read at the centre of the innermost
    # fitted ring, as single-band does (1.6.0; the starting centre before). With
    # fix_center, or without a usable ring, the starting centre.
    central_x0, central_y0 = x0, y0
    if not config.fix_center and anchor_iso is not None:
        innermost = current_iso if inwards_results else anchor_iso
        central_x0, central_y0 = float(innermost["x0"]), float(innermost["y0"])  # type: ignore[arg-type]
    central_result = _fit_central_pixel_mb(
        images,
        masks,
        central_x0,
        central_y0,
        config,
        variance_maps=variance_maps,
    )

    # Outward growth.
    outwards_results: List[Dict[str, object]] = []
    # Stage-3 Stage-C: LSB auto-lock state. Only mutated when
    # config.lsb_auto_lock=True; the dict is always initialized so
    # the post-loop metadata block stays uniform. Mirrors single-band.
    lsb_state: Dict[str, object] = {
        "locked": False,
        "consec": 0,
        "transition_sma": None,
        "anchor_index": None,
        "anchor_sma": None,
    }
    active_cfg: IsosterConfigMB = config
    if anchor_iso is not None:
        if config.lsb_auto_lock:
            _mark_lsb_lock_state_mb(anchor_iso, locked=False)
        outwards_results.append(anchor_iso)
        current_iso = anchor_iso
        current_sma = float(anchor_iso["sma"])  # type: ignore[arg-type]
        while True:
            next_sma = current_sma + astep if linear_growth else current_sma * (1.0 + astep)
            if next_sma > maxsma:
                break
            current_sma = next_sma
            current_geom = {
                "x0": float(current_iso["x0"]),  # type: ignore[arg-type]
                "y0": float(current_iso["y0"]),  # type: ignore[arg-type]
                "eps": float(current_iso["eps"]),  # type: ignore[arg-type]
                "pa": float(current_iso["pa"]),  # type: ignore[arg-type]
            }
            next_iso = fit_isophote_mb(
                images,
                masks,
                current_sma,
                current_geom,
                active_cfg,
                previous_geometry=current_geom,
                variance_maps=variance_maps,
                image_stack=image_stack,
                masks_resolved=masks_resolved,
                var_stack=var_stack,
                sampling_stack=sampling_stack,
                interpolation_order=interpolation_order,
            )
            if config.lsb_auto_lock:
                _mark_lsb_lock_state_mb(next_iso, locked=bool(lsb_state["locked"]))
            outwards_results.append(next_iso)
            if _is_acceptable(next_iso) or active_cfg.permissive_geometry:
                current_iso = next_iso

            # LSB auto-lock detector: free-mode only. Once locked, stays
            # locked for the rest of outward growth (one-way state
            # machine). Trigger surface is the joint combined gradient
            # (plan section 7 S3) via _is_lsb_isophote_mb.
            if config.lsb_auto_lock and not lsb_state["locked"]:
                triggered = _is_lsb_isophote_mb(
                    next_iso,
                    config.lsb_auto_lock_maxgerr,
                )
                if triggered:
                    lsb_state["consec"] = int(lsb_state["consec"]) + 1
                    if int(lsb_state["consec"]) >= config.lsb_auto_lock_debounce:
                        # Anchor = isophote immediately BEFORE the streak,
                        # NOT the trigger isophote itself. The trigger
                        # isophotes are already partially in LSB and their
                        # geometries may have begun drifting.
                        anchor_local_idx = len(outwards_results) - 1 - config.lsb_auto_lock_debounce
                        anchor_local_idx = max(0, anchor_local_idx)
                        lock_anchor = outwards_results[anchor_local_idx]
                        active_cfg = _build_locked_cfg_mb(
                            config,
                            lock_anchor,
                            config.lsb_auto_lock_integrator,
                        )
                        lsb_state["locked"] = True
                        lsb_state["transition_sma"] = float(next_iso["sma"])  # type: ignore[arg-type]
                        lsb_state["anchor_index"] = anchor_local_idx
                        # Record the true geometry anchor's identity (U1/Q2),
                        # mirroring single-band; the marker below goes on the
                        # committing trigger.
                        lsb_state["anchor_sma"] = float(lock_anchor["sma"])  # type: ignore[arg-type]
                        _mark_lsb_lock_state_mb(next_iso, locked=True, is_anchor=True)
                        # Restart the geometry carry-forward from the
                        # clean anchor so the next isophote is seeded by
                        # it, not by the (degraded) trigger isophote.
                        current_iso = lock_anchor
                else:
                    lsb_state["consec"] = 0

    # Assemble final list (ascending SMA).
    if minsma <= 0.0:
        final_list: List[Dict[str, object]] = [central_result] + inwards_results[::-1] + outwards_results
    else:
        final_list = inwards_results[::-1] + outwards_results

    if config.lsb_auto_lock:
        # Inward isophotes and the central pixel never pass through the
        # outward lock machinery; stamp them explicitly so every row carries
        # the same lock keys. A heterogeneous schema makes Table(rows=...)
        # mask the missing cells, and FITS fills masked bools with True,
        # destroying the flags on save/load (review B3).
        for iso in final_list:
            iso.setdefault("lsb_locked", False)
            iso.setdefault("lsb_auto_lock_anchor", False)

    _validate_non_negative_error_fields(final_list)
    # One shared column: the geometry, and so the minor axis, is common to every band.
    _flag_minor_axis_below_one_pixel(final_list)

    # Stage-3 Stage-D: per-band curve-of-growth photometry. Runs once
    # over the assembled isophote list (ascending sma) and stamps
    # per-band ``cog_<b>`` / ``cog_annulus_<b>`` plus shared
    # ``area_annulus`` / ``flag_cross`` / ``flag_negative_area`` onto
    # each row dict. Schema 1 round-trip handles the new columns
    # automatically via ``Table(rows=isophotes)`` auto-inference. See
    # plan section 7 S7.
    if config.compute_cog and final_list:
        from .cog_mb import add_cog_mb_to_isophotes, compute_cog_mb

        cog_results = compute_cog_mb(
            final_list,
            bands=list(config.bands),
            fix_center=config.fix_center,
            fix_geometry=config.fix_center and config.fix_pa and config.fix_eps,
        )
        add_cog_mb_to_isophotes(final_list, list(config.bands), cog_results)

    result: Dict[str, object] = {
        "isophotes": final_list,
        "config": config,
        "bands": list(config.bands),
        "multiband": True,
        "harmonic_combination": config.harmonic_combination,
        "reference_band": config.reference_band,
        "band_weights": config.resolved_band_weights(),
        "variance_mode": config.variance_mode,
        "fit_per_band_intens_jointly": config.fit_per_band_intens_jointly,
        "loose_validity": config.loose_validity,
        # Section 6: higher-order harmonics mode + orders. ``harmonics_shared``
        # is a derived convenience flag (True iff a non-``independent`` mode
        # is active) so downstream readers can short-circuit without parsing
        # the enum.
        "multiband_higher_harmonics": config.multiband_higher_harmonics,
        "harmonic_orders": list(config.harmonic_orders),
        "harmonics_shared": config.multiband_higher_harmonics != "independent",
    }
    if first_isophote_failure:
        result["first_isophote_failure"] = True
    if moment_rescue:
        result["first_isophote_moment_rescue"] = True
    if retry_log:
        result["first_isophote_retry_log"] = retry_log
    # Stage-3 Stage-C: surface lsb_auto_lock metadata when enabled.
    if config.lsb_auto_lock:
        result["lsb_auto_lock"] = True
        result["lsb_auto_lock_sma"] = lsb_state["transition_sma"]
        result["lsb_auto_lock_anchor_sma"] = lsb_state["anchor_sma"]
        result["lsb_auto_lock_count"] = sum(1 for iso in final_list if bool(iso.get("lsb_locked", False)))
    return result
