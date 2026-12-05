"""Apply one deliberate one-line breakage at a time and report whether the multi-band tests notice.

Each entry replaces one piece of the multi-band speed code (1.5.1 to 1.5.3), or of the
1.7.0 noise normalization, by a wrong one, runs ``tests/multiband`` until the first
failure, and restores the file. An entry whose text is no longer in the source prints
NOT APPLIED and must be updated. Run from the repository root, on a clean working tree::

    uv run --with pandas==2.3.3 --with tabulate python benchmarks/multiband_speed/break_tests.py
"""

import subprocess
import sys
from pathlib import Path

K, F, SM, N, D, U = (
    "isoster/multiband/numba_kernels_mb.py",
    "isoster/multiband/fitting_mb.py",
    "isoster/multiband/sampling_mb.py",
    "isoster/multiband/band_noise_mb.py",
    "isoster/multiband/driver_mb.py",
    "isoster/multiband/utils_mb.py",
)
BREAKS = [
    (
        "ring read: mask looked up at the truncated pixel, not the nearest",
        K,
        "masks[m][int(y + 0.5), int(x + 0.5)]",
        "masks[m][int(y), int(x)]",
    ),
    (
        "ring read: a NaN sample is kept",
        K,
        "            if np.isnan(value):\n                usable = False",
        "            if False:\n                usable = False",
    ),
    (
        "ring read: a non-positive variance is accepted",
        K,
        "                if not (np.isfinite(variance) and variance > 0.0):\n                    usable = False",
        "                if not np.isfinite(variance):\n                    usable = False",
    ),
    (
        "ring read: cubic read ignores NaN pixels under its footprint",
        K,
        "                    np.isnan(raw_stack[b, y0, x0])\n                    or np.isnan(raw_stack[b, y0, x1])\n                    or np.isnan(raw_stack[b, y1, x0])\n                    or np.isnan(raw_stack[b, y1, x1])\n                ):\n                    usable = False",
        "                    False\n                ):\n                    usable = False",
    ),
    (
        "ring read: the second angle array is not filtered alongside",
        K,
        "        phi[count] = phi_full[n]",
        "        phi[count] = phi_full[count]",
    ),
    (
        "sampler: compiled read used under loose validity",
        SM,
        "        None\n        if loose_validity\n        else compiled_read_arguments",
        "        None\n        if False\n        else compiled_read_arguments",
    ),
    (
        "compiled paths: always a bilinear read",
        SM,
        "        3 if cubic else 1,\n        tuple(distinct)",
        "        1,\n        tuple(distinct)",
    ),
    (
        "output row: built at every improvement again",
        F,
        "            best_row_inputs = dict(",
        "            best_geometry = _best_iteration_row(**(best_row_inputs or {})) if best_row_inputs else None\n            best_row_inputs = dict(",
    ),
    (
        "output row: the model is evaluated without the per-band factors",
        F,
        "                angles, coeffs, n_bands, harmonic_orders=eval_orders_in_loop, band_scale=band_geometry_scale\n            )\n    if config.compute_errors:",
        "                angles, coeffs, n_bands, harmonic_orders=eval_orders_in_loop, band_scale=None\n            )\n    if config.compute_errors:",
    ),
    (
        "ring read: an infinite variance is accepted",
        K,
        "                if not (np.isfinite(variance) and variance > 0.0):\n                    usable = False",
        "                if not (variance > 0.0):\n                    usable = False",
    ),
    (
        "output row: inputs recorded at every iteration, not at each improvement",
        F,
        "        if effective_amp < min_amplitude:\n            min_amplitude = effective_amp",
        "        if True:\n            min_amplitude = min(min_amplitude, effective_amp)",
    ),
    (
        "iteration: band weights ignored in the fit",
        K,
        "                weight = band_weights[b] / variances[b, i] if use_variance else band_weights[b]\n                value = intens[b, i]",
        "                weight = 1.0 / variances[b, i] if use_variance else 1.0\n                value = intens[b, i]",
    ),
    (
        "iteration: variances ignored in the fit",
        K,
        "                weight = band_weights[b] / variances[b, i] if use_variance else band_weights[b]\n                value = intens[b, i]",
        "                weight = band_weights[b]\n                value = intens[b, i]",
    ),
    (
        "iteration: per-band factor of the shared terms ignored in the fit",
        K,
        "right_side[b] += weight * value\n                for k in range(4):\n                    scaled = basis[k] * shared_scale[b]",
        "right_side[b] += weight * value\n                for k in range(4):\n                    scaled = basis[k]",
    ),
    (
        "iteration: per-band factor ignored in the residuals",
        K,
        "residual = intens[b, i] - (coeffs[b] + shared_scale[b] * shared)\n                residuals[b, i] = residual",
        "residual = intens[b, i] - (coeffs[b] + shared)\n                residuals[b, i] = residual",
    ),
    (
        "iteration: weighted scatter not weighted",
        K,
        "\n                    weighted_squares += weight * residual * residual",
        "\n                    weighted_squares += residual * residual",
    ),
    ("iteration: a ring with 6 or 7 samples is fitted", K, "    if count >= 6 + n_bands:", "    if count >= 6:"),
    (
        "iteration: sample count before clipping reported after clipping",
        K,
        "    count = angles.shape[0]\n    n_valid = count\n",
        "    count = angles.shape[0]\n    n_valid = 0\n",
    ),
    (
        "fit: compiled iteration used in reference mode",
        F,
        "        and not loose_validity\n        and not use_ref_only\n        and not simul_in_loop",
        "        and not loose_validity\n        and not simul_in_loop",
    ),
    (
        "fit: compiled iteration used with harmonics fitted in the loop",
        F,
        "        and not loose_validity\n        and not use_ref_only\n        and not simul_in_loop",
        "        and not loose_validity\n        and not use_ref_only",
    ),
    (
        "fit: compiled iteration used with decoupled intercepts",
        F,
        "        and not simul_in_loop\n        and config.fit_per_band_intens_jointly\n    ):",
        "        and not simul_in_loop\n    ):",
    ),
    (
        "fit: compiled iteration used under loose validity",
        F,
        "        joint_ring_iteration is not None\n        and not loose_validity",
        "        joint_ring_iteration is not None",
    ),
    (
        "fit: compiled iteration ignores eccentric anomaly",
        F,
        "                    bool(config.use_eccentric_anomaly),\n                    kernel_clip_low",
        "                    False,\n                    kernel_clip_low",
    ),
    (
        "fit: compiled iteration ignores the asymmetric clipping limits",
        F,
        "kernel_clip_low = float(config.sclip_low if config.sclip_low is not None else config.sclip)",
        "kernel_clip_low = float(config.sclip)",
    ),
    ("fit: compiled iteration ignores nclip", F, "                    int(config.nclip),", "                    1,"),
    (
        "fit: compiled iterations never solve in geometry steps",
        F,
        "            kernel_unit_scale\n            if geometry_gradients is None",
        "            kernel_unit_scale\n            if True",
    ),
    (
        "fit: convergence uses the plain scatter, not the weighted one",
        F,
        "                convergence_rms = float(kernel_weighted_rms)",
        "                pass",
    ),
    # Dropped in 1.6.0: "variance-map fit treated as unweighted" and its reverse, which
    # flipped the wls_mode the compiled call reports. Since the 1.6.0 error model every
    # joint mode takes its errors from each band's own noise; wls_mode is read only in
    # reference mode, which never runs the compiled call, so no test can see the flip.
    (
        "fit: a singular compiled fit is not handed to the separate functions",
        F,
        "            except np.linalg.LinAlgError:\n                kernel_fit = None  # singular",
        "            except ZeroDivisionError:\n                kernel_fit = None  # singular",
    ),
    (
        "fit: a band without a finite gradient is not given zero weight in the shared terms",
        F,
        "            else np.where(np.isfinite(geometry_gradients), geometry_gradients, 0.0)\n        )",
        "            else geometry_gradients\n        )",
    ),
    (
        "fit: compiled scatter used even when the geometry-step solution was not converted back",
        F,
        "        elif kernel_fit is not None and (geometry_rescaled or not solved_in_geometry_units):",
        "        elif kernel_fit is not None:",
    ),
    # ---- 1.5.2
    (
        "sums: halves of a long run not rounded down to a multiple of 8",
        K,
        "            half -= half % 8\n",
        "            half -= 0\n",
    ),
    (
        "sums: the eight running sums added in turn, not in pairs",
        K,
        "total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))",
        "total = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7",
    ),
    (
        "clipping: lower limit taken from the upper one",
        K,
        "lower = mean - clip_low * scatter",
        "lower = mean - clip_high * scatter",
    ),
    (
        "clipping: lower limit doubled",
        K,
        "lower = mean - clip_low * scatter",
        "lower = mean - 2.0 * clip_low * scatter",
    ),
    (
        "clipping: only the last band's clipping is applied",
        K,
        "keep[i] = keep[i] and survives[i]",
        "keep[i] = survives[i]",
    ),
    (
        "clipping: a single pass whatever nclip",
        K,
        "        for _ in range(nclip):\n            if n < 3:",
        "        for _ in range(1):\n            if n < 3:",
    ),
    (
        "clipping: mean summed in turn, not in NumPy's order",
        K,
        "    mean = _pairwise_sum(values, 0, n) / n\n",
        "    mean = 0.0\n    for i in range(n):\n        mean += values[i]\n    mean /= n\n",
    ),
    (
        "ring means: variance of the mean divided by n, not n squared",
        K,
        "_pairwise_sum(values, 0, count) / (count * count)\n    return count, means",
        "_pairwise_sum(values, 0, count) / count\n    return count, means",
    ),
    (
        "ring means: scatter not squared without a variance map",
        F,
        "float(scatters[b] ** 2 / n)",
        "float(scatters[b] / n)",
    ),
    # 1.6.0 clips the pooled gradient's rings as the fitted ring is clipped, so the
    # 1.5.2 entry "its rings are clipped" became its reverse.
    (
        "pooled gradient: its rings are not clipped",
        F,
        "                clip=clip_compiled,",
        "                clip=(0.0, 0.0, 0),",
    ),
    (
        "harmonic gradient: its rings are not clipped",
        F,
        "                int(config.nclip),\n            )\n            ring_values.append",
        "                0,\n            )\n            ring_values.append",
    ),
    (
        "pooled gradient: compiled means used with the median",
        F,
        'if config.integrator != "median" and 0.0 <= eps < 1.0:\n        if loose_validity and ring_statistics_loose',
        "if 0.0 <= eps < 1.0:\n        if loose_validity and ring_statistics_loose",
    ),
    (
        "masks: only the first of several per-band masks is applied",
        SM,
        "        len(distinct),\n",
        "        min(len(distinct), 1),\n",
    ),
    (
        "masks: a mask that is not float64 is handed to the compiled read",
        SM,
        "mask.dtype == np.float64 and mask.flags.c_contiguous and mask.flags.writeable",
        "mask.flags.c_contiguous and mask.flags.writeable",
    ),
    (
        "harmonics: variances ignored",
        K,
        "                weight = 1.0 / variances[b, i] if use_variance else 1.0\n                for a in range(3):",
        "                weight = 1.0\n                for a in range(3):",
    ),
    (
        "harmonics: a nearly degenerate fit is not handed back",
        K,
        "                if flagged:\n                    usable[b, order_index] = False\n                    continue",
        "                if False:\n                    usable[b, order_index] = False\n                    continue",
    ),
    (
        "harmonics: residual variance without the three degrees of freedom",
        K,
        "scale = variance * n / (n - 3)",
        "scale = variance",
    ),
    ("harmonics: divided by the signed gradient", K, "factor = sma * abs(gradients[b])", "factor = sma * gradients[b]"),
    (
        "harmonics: every order fitted as order 1",
        K,
        "sines[i] = np.sin(order * angles[i])",
        "sines[i] = np.sin(angles[i])",
    ),
    (
        "harmonics: errors of a and b interchanged",
        K,
        "values[b, order_index, 2] = np.sqrt(covariance[1, 1] * scale) / factor",
        "values[b, order_index, 2] = np.sqrt(covariance[2, 2] * scale) / factor",
    ),
    (
        "loose read: the band's mask is ignored",
        K,
        "if band_has_mask[b] and not (band_masks[b][nearest_y, nearest_x] < 0.5):",
        "if False and not (band_masks[b][nearest_y, nearest_x] < 0.5):",
    ),
    (
        "loose read: every band uses the first band's mask",
        K,
        "band_masks[b][nearest_y, nearest_x]",
        "band_masks[0][nearest_y, nearest_x]",
    ),
    (
        "loose read: a NaN sample is kept",
        K,
        "            if np.isnan(value):\n                continue\n            if use_variance:",
        "            if False:\n                continue\n            if use_variance:",
    ),
    (
        "loose read: always bilinear",
        SM,
        "        3 if cubic else 1,\n        tuple(m if m is not None",
        "        1,\n        tuple(m if m is not None",
    ),
    # ---- from the review of 1.5.2
    (
        "ring means: scatter squared as a product, not as NumPy squares a scalar",
        F,
        "float(scatters[b] ** 2 / n)",
        "float(scatters[b] * scatters[b] / n)",
    ),
    (
        "harmonics: a fit flagged by the compiled call is stored anyway",
        F,
        "if compiled[b_idx] is not None and compiled[b_idx][1][order_index]:",
        "if compiled[b_idx] is not None:",
    ),
    (
        "harmonic gradient: lower clipping limit taken from the upper one",
        F,
        "                float(config.sclip_low if config.sclip_low is not None else config.sclip),\n                float(config.sclip_high if config.sclip_high is not None else config.sclip),\n                int(config.nclip),",
        "                float(config.sclip_high if config.sclip_high is not None else config.sclip),\n                float(config.sclip_high if config.sclip_high is not None else config.sclip),\n                int(config.nclip),",
    ),
    (
        "clipping: a pass runs on two samples",
        K,
        "            if n < 3:\n                break\n            mean, variance = _mean_and_variance(values, n, scratch)",
        "            if n < 2:\n                break\n            mean, variance = _mean_and_variance(values, n, scratch)",
    ),
    (
        "loose read: a variance of zero is accepted",
        K,
        "                if not (np.isfinite(variance) and variance > 0.0):\n                    continue",
        "                if not (np.isfinite(variance) and variance >= 0.0):\n                    continue",
    ),
    (
        "loose read: one corner of the NaN footprint is not checked",
        K,
        "                    or np.isnan(raw_stack[b, y1, x1])\n                ):\n                    continue",
        "                ):\n                    continue",
    ),
    (
        "masks: a read-only mask is handed to the compiled routines",
        SM,
        "mask.dtype == np.float64 and mask.flags.c_contiguous and mask.flags.writeable",
        "mask.dtype == np.float64 and mask.flags.c_contiguous",
    ),
    # ---- 1.5.3: loose validity
    (
        "loose samples: lower and upper clipping limits swapped",
        K,
        "variances[b : b + 1], use_variance, count, clip_low, clip_high, nclip",
        "variances[b : b + 1], use_variance, count, clip_high, clip_low, nclip",
    ),
    (
        "loose samples: no clipping",
        K,
        "variances[b : b + 1], use_variance, count, clip_low, clip_high, nclip",
        "variances[b : b + 1], use_variance, count, clip_low, clip_high, 0",
    ),
    (
        "loose samples: a variance gathered from another sample",
        K,
        "variances[b, count] = variances_full[b, i]",
        "variances[b, count] = variances_full[b, count]",
    ),
    (
        "loose samples: an angle gathered from another sample",
        K,
        "angles[b, count] = angle_full[i]",
        "angles[b, count] = angle_full[count]",
    ),
    (
        "loose samples: usable count before clipping set to the samples tried",
        K,
        "        n_valid[b] = count\n",
        "        n_valid[b] = n_samples\n",
    ),
    (
        "loose samples: position angle instead of eccentric anomaly",
        K,
        "    x_coords, y_coords, angle_full, _ = _compute_ellipse_coords_numba(",
        "    x_coords, y_coords, _, angle_full = _compute_ellipse_coords_numba(",
    ),
    (
        "loose ring means: variance of the mean divided by n, not n squared",
        K,
        "_pairwise_sum(values, 0, count) / (count * count)\n    return n_kept, means",
        "_pairwise_sum(values, 0, count) / count\n    return n_kept, means",
    ),
    (
        "loose ring means: every band given the first band's count",
        F,
        "counts = [int(n) for n in count] if loose else [count] * len(means)",
        "counts = [int(count[0])] * len(means) if loose else [count] * len(means)",
    ),
    (
        "fit (loose): samples counted after clipping for the flagged fraction",
        F,
        "total_points = int(np.sum(n_valid_before_clip))",
        "total_points = int(np.sum(n_kept))",
    ),
    (
        "iteration (loose): band-drop test ignores the fraction",
        K,
        "if n_kept[b] >= min_count and n_kept[b] / n_attempted >= min_fraction:",
        "if n_kept[b] >= min_count:",
    ),
    (
        "iteration (loose): count normalization not applied in the solve",
        K,
        "                if normalize:\n                    weight = weight * count_factor",
        "                if False:\n                    weight = weight * count_factor",
    ),
    (
        "iteration (loose): weighted scatter ignores the count normalization",
        K,
        "band_weight = band_weights[b] / n_kept[b] if normalize else band_weights[b]",
        "band_weight = band_weights[b]",
    ),
    (
        "iteration (loose): weighted scatter without the variances",
        K,
        "weight = band_weight / variances[b, i] if use_variance else band_weight",
        "weight = band_weight",
    ),
    (
        "iteration (loose): weighted scatter not weighted",
        K,
        "\n                weighted_squares += weight * residual * residual",
        "\n                weighted_squares += residual * residual",
    ),
    (
        "iteration (loose): per-band factor ignored in the residuals",
        K,
        "residual = intens[b, i] - (coeffs[b] + shared_scale[b] * shared)\n                residuals[t] = residual",
        "residual = intens[b, i] - (coeffs[b] + shared)\n                residuals[t] = residual",
    ),
    (
        "iteration (loose): per-band factor of the shared terms ignored in the fit",
        K,
        "right_side[p] += weight * value\n                for k in range(4):\n                    scaled = basis[k] * shared_scale[b]",
        "right_side[p] += weight * value\n                for k in range(4):\n                    scaled = basis[k]",
    ),
    (
        "iteration (loose): intercept-geometry covariance not written back",
        K,
        "covariance[places[p], n_bands + k] = inverse[p, n_kept_bands + k]",
        "covariance[places[p], n_bands + k] = 0.0",
    ),
    (
        "iteration (loose): a dropped band's intercept is zero, not NaN",
        K,
        "    coeffs = np.full(n_full, np.nan)",
        "    coeffs = np.zeros(n_full)",
    ),
    (
        "fit (loose): compiled scatters used when the solve was not converted back",
        F,
        "if loose_fit is not None and (geometry_rescaled or not solved_in_geometry_units):",
        "if loose_fit is not None:",
    ),
    (
        "fit (loose): compiled iteration used in reference mode",
        F,
        "        and joint_ring_iteration_loose is not None\n        and not use_ref_only",
        "        and joint_ring_iteration_loose is not None",
    ),
    (
        "output row (loose): model evaluated without the per-band factors",
        F,
        "            model_per_band = _loose_model_per_band(\n                coeffs, last_phi_per_band_loose, n_bands, band_geometry_scale, eval_orders_in_loop",
        "            model_per_band = _loose_model_per_band(\n                coeffs, last_phi_per_band_loose, n_bands, np.ones(n_bands), eval_orders_in_loop",
    ),
    (
        "output row (loose): the bands' angles are not handed over",
        F,
        "                last_phi_per_band_loose=last_phi_per_band_loose,\n",
        "",
    ),
    (
        "harmonics (loose): every band normalized by the first band's gradient",
        F,
        "                    gradients[first:last],",
        "                    gradients[: last - first],",
    ),
    (
        "harmonics (loose): variances not passed",
        F,
        "variances_per_band[b_idx].reshape(1, -1) if variances_per_band is not None else None,",
        "None,",
    ),
    # 1.7.0: each band in its own noise units, and one sigma_bg per band.
    (
        "band noise: second differences scaled as first differences",
        N,
        "SECOND_DIFFERENCE_SCALE = math.sqrt(6.0)",
        "SECOND_DIFFERENCE_SCALE = math.sqrt(2.0)",
    ),
    (
        "band noise: second differences of neighbouring pixels (spacing 1)",
        N,
        "SECOND_DIFFERENCE_SPACING = 2",
        "SECOND_DIFFERENCE_SPACING = 1",
    ),
    (
        "band noise: blank runs kept in the image estimate",
        N,
        "    blank = differences == 0.0\n",
        "    blank = np.zeros(differences.shape, dtype=bool)\n",
    ),
    (
        "band noise: identical triplets dropped as blank runs, not runs of five",
        N,
        "        for pixel in pixels:\n",
        "        for pixel in pixels[::SECOND_DIFFERENCE_SPACING]:\n",
    ),
    (
        "band noise: the fallback warning names the pixel spread when it used the second differences",
        N,
        '"the second differences of its image"\n',
        '"the spread of its pixel values"\n',
    ),
    (
        "band noise: a result saved before 1.7.0 loads with the new default",
        U,
        '    fields.setdefault("band_noise_normalization", False)\n',
        "",
    ),
    (
        "band noise: intens_err_<b> left in noise units",
        N,
        '    "intens_err_{b}",\n',
        "",
    ),
    (
        "band noise: sigma_bg not brought to noise units",
        D,
        'fit_config = config.model_copy(update={"sigma_bg": noise_unit_sigma_bg(config, band_noise)})',
        "fit_config = config",
    ),
    (
        "per-band sigma_bg: the compiled error step floors every band at the first band's value",
        K,
        "            floor = floors[b]",
        "            floor = floors[0]",
    ),
    (
        "per-band sigma_bg: the NumPy error step floors every band at the first band's value",
        F,
        "    return float(floors[band_index])",
        "    return float(floors[0])",
    ),
]
caught = 0
if len(sys.argv) > 1:  # only the breakages whose description contains this text
    BREAKS = [entry for entry in BREAKS if sys.argv[1] in entry[0]]
for label, path, old, new in BREAKS:
    original = Path(path).read_text()
    if original.count(old) != 1:
        print(f"  NOT APPLIED ({original.count(old)} matches)   {label}")
        continue
    Path(path).write_text(original.replace(old, new))
    try:
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/multiband", "-q", "-x", "-p", "no:cacheprovider"],
            capture_output=True,
            text=True,
        )
    finally:
        Path(path).write_text(original)
    tail = [line for line in run.stdout.splitlines() if line.startswith("FAILED") or line.startswith("ERROR")]
    noticed = run.returncode != 0
    caught += noticed
    print(
        f"  {'caught' if noticed else 'NOT CAUGHT':10s}  {label}"
        + (f"   [{tail[0].split('::')[-1][:70]}]" if tail else "")
    )
print(f"{caught} of {len(BREAKS)} deliberate breakages make a test fail")
