"""The iteration loop of one multi-band ring, in one compiled call.

:func:`isoster.multiband.fitting_mb.fit_isophote_mb` iterates in Python: read the ring in
every band, solve for the shared harmonics, pool the bands' gradients, test for
convergence, move the ellipse. ``joint_ring_loop`` runs that loop compiled for the default
kind of fit (shared validity, intercepts fitted jointly, mean integrator, no
regularization). The Python loop serves every other fit and is the reference: both use the
same compiled ring iteration and give the same numbers.

The rules for the harmonic that drives the step and for the step itself are those of
:mod:`isoster.ring_loop`, shared with single-band. What is written twice, here and in
``fitting_mb.py``, is the pooled gradient (:func:`_joint_gradient` against
``compute_joint_gradient``) and the bookkeeping of the loop; ``tests/multiband/
test_ring_loop_mb.py`` compares the two fits ring by ring.

As in ``numba_kernels_mb``, nothing here is compiled with leave to reorder sums: NaN stands
for "not measured" and must survive every test, and a routine gives the same digits
wherever it is called from.
"""

from collections import namedtuple

import numpy as np

from .._numba_cache import stamp_all_sources
from ..ring_loop import largest_free_harmonic, limit_or_infinity, step_geometry
from .numba_kernels_mb import (
    NUMBA_AVAILABLE,
    _clipped_ring_samples,
    _joint_ring_iteration_numba,
    _pairwise_sum,
    _sample_statistics,
    harmonic_table,
    njit,
)


@njit(cache=True)
def _mean_variances(statistics, count, use_variance):
    """The variance of each band's ring mean, from :func:`_sample_statistics`."""
    _, mean_variances, scatters = statistics
    if use_variance:
        return mean_variances
    return scatters**2 / count


@njit(cache=True)
def _band_gradients(inner, inner_count, outer, outer_count, distance, use_variance):
    """``(gradients, errors)`` of every band between two rings; an error is NaN when not measured."""
    gradients = (outer[0] - inner[0]) / distance
    variance = _mean_variances(inner, inner_count, use_variance) + _mean_variances(outer, outer_count, use_variance)
    errors = np.sqrt(variance) / distance
    for b in range(errors.shape[0]):
        if not np.isfinite(variance[b]):
            errors[b] = np.nan
    return gradients, errors


@njit(cache=True)
def _pool_gradients(gradients, errors, weights):
    """The bands' gradients and errors combined with the weights of the harmonic solve."""
    n_bands = gradients.shape[0]
    kept_weights = np.empty(n_bands)
    terms = np.empty(n_bands)
    error_terms = np.empty(n_bands)
    n = 0
    for b in range(n_bands):
        if np.isfinite(gradients[b]) and weights[b] > 0.0:
            kept_weights[n] = weights[b]
            terms[n] = weights[b] * gradients[b]
            error_terms[n] = weights[b] ** 2 * errors[b] ** 2
            n += 1
    total = _pairwise_sum(kept_weights, 0, n) if n else 0.0
    if not total > 0.0:
        return np.nan, np.nan
    variance = _pairwise_sum(error_terms, 0, n) / total**2
    return _pairwise_sum(terms, 0, n) / total, np.sqrt(variance)


@njit(cache=True)
def _pooling_weights(band_weights, variances, use_variance):
    """``fitting_mb.joint_gradient_pooling_weights`` when every band is in the solve."""
    weights = band_weights.copy()
    if use_variance:
        count = variances.shape[1]
        inverse = np.empty(count)
        for b in range(weights.shape[0]):
            for i in range(count):
                inverse[i] = 1.0 / variances[b, i]
            total = _pairwise_sum(inverse, 0, count)
            if np.isfinite(total) and total > 0.0:
                weights[b] = band_weights[b] * total
    return weights


@njit(cache=True)
def _ring_means(arrays, x0, y0, sma, eps, pa, use_eccentric_anomaly, clip, table):
    """``(statistics, count)`` of a ring that is read and clipped like the fitted one."""
    sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance = arrays
    index, intens, variances, _ = _clipped_ring_samples(
        sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance, x0, y0, sma, eps, pa,
        use_eccentric_anomaly, clip[0], clip[1], clip[2], table[1],
    )  # fmt: skip
    return _sample_statistics(intens, variances, use_variance), index.shape[0]


@njit(cache=True)
def _joint_gradient(
    arrays, x0, y0, sma, eps, pa, use_eccentric_anomaly, clip, inner, inner_count, near, near_count,
    weights, previous, step, linear_growth, far_table,
):  # fmt: skip
    """``fitting_mb.compute_joint_gradient`` for the mean: ``(gradient, error, band gradients, band errors)``.

    ``inner`` and ``near`` are the :func:`_sample_statistics` of the fitted ring and of the
    ring one step out. ``previous`` and the errors are NaN where the Python function has
    None; the gradient is NaN when no band could be measured.
    """
    use_variance = arrays[6]
    distance = step if linear_growth else sma * step
    gradients, errors = _band_gradients(inner, inner_count, near, near_count, distance, use_variance)
    gradient, error = _pool_gradients(gradients, errors, weights)
    if not np.isfinite(gradient):
        return np.nan, np.nan, gradients, errors
    if np.isnan(previous):
        previous = gradient if np.isnan(error) else gradient + error
    relative_error = np.inf if (np.isnan(error) or gradient == 0.0) else abs(error / gradient)

    # A gradient that is neither steep enough nor reliable is measured over twice the step.
    if gradient >= previous / 3.0 and relative_error >= 0.3:
        far_sma = sma + 2 * step if linear_growth else sma * (1.0 + 2 * step)
        far, far_count = _ring_means(arrays, x0, y0, far_sma, eps, pa, use_eccentric_anomaly, clip, far_table)
        if far_count > 0:
            distance = 2 * step if linear_growth else sma * 2 * step
            far_gradients, far_errors = _band_gradients(inner, inner_count, far, far_count, distance, use_variance)
            far_gradient, far_error = _pool_gradients(far_gradients, far_errors, weights)
            if np.isfinite(far_gradient):
                gradients, errors, gradient, error = far_gradients, far_errors, far_gradient, far_error
    if gradient >= previous / 3.0:
        gradient, error = previous * 0.8, np.nan
    return gradient, error, gradients, errors


#: What the compiled loop hands back. ``finished`` False: the ring met a case the compiled
#: loop leaves to the Python loop, and nothing else in the tuple may be used. The fields
#: from ``x0`` on describe the best iteration, the one the ring reports. ``coeffs`` and
#: ``covariance`` are in amplitudes of the pooled gradient, and ``band_scale`` turns the
#: shared amplitudes into each band's. ``gradient_error``, ``relative_error`` and
#: ``band_gradient_errors`` are NaN where the Python loop has None.
JointRingLoopResult = namedtuple(
    "JointRingLoopResult",
    "finished stop_code niter converged x0 y0 eps pa rms gradient gradient_error relative_error "
    "band_gradients band_gradient_errors band_scale band_rms total_points angles intens variances coeffs covariance",
)


@njit(cache=True)
def _joint_ring_loop_numba(
    arrays,
    x0,
    y0,
    sma,
    eps,
    pa,
    use_eccentric_anomaly,
    clip,
    band_weights,
    ring_table,
    near_table,
    far_table,
    maxit,
    minit,
    convergence_limit,
    step,
    linear_growth,
    fix_center,
    fix_pa,
    fix_eps,
    max_flagged_fraction,
    max_gradient_error,
    going_inwards,
    permissive_geometry,
    lazy_gradient,
    geometry_steps,
    noise_floor,
    geometry_damping,
    clip_shift,
    clip_pa,
    clip_eps,
    update_all,
    geometry_convergence,
    geometry_tolerance,
    geometry_stable_iters,
):
    """The compiled part of :func:`joint_ring_loop`: the loop of ``fitting_mb.fit_isophote_mb``."""
    sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance = arrays
    n_bands = raw_stack.shape[0]
    near_sma = sma + step if linear_growth else sma * (1.0 + step)
    unit_scale = np.ones(n_bands)

    finished, converged, lexceed, has_best = True, False, False, False
    stop_code = 0
    niter = 0
    min_amplitude = np.inf
    previous_gradient = np.nan
    gradient = gradient_error = np.nan
    band_gradients = band_gradient_errors = np.empty(0)
    no_improvement_count = 0
    stable_count = 0

    best_x0, best_y0, best_eps, best_pa = x0, y0, eps, pa
    best_rms = best_gradient = best_gradient_error = best_relative_error = np.nan
    best_band_gradients = best_band_errors = best_scale = best_band_rms = np.empty(0)
    best_total_points = 0
    best_angles = np.empty(0)
    best_intens = best_variances = best_covariance = np.empty((0, 0))
    best_coeffs = np.empty(0)

    for i in range(maxit):
        niter = i + 1
        first_near = None
        if i == 0 and geometry_steps:
            # The solve for geometry steps needs each band's gradient beforehand. The first
            # one is measured on the starting ellipse, pooled with the bare band weights.
            first_ring, first_count = _ring_means(arrays, x0, y0, sma, eps, pa, use_eccentric_anomaly, clip, ring_table)
            near, near_count = _ring_means(arrays, x0, y0, near_sma, eps, pa, use_eccentric_anomaly, clip, near_table)
            if first_count == 0 or near_count == 0:
                finished = False
                break
            gradient, gradient_error, band_gradients, band_gradient_errors = _joint_gradient(
                arrays, x0, y0, sma, eps, pa, use_eccentric_anomaly, clip, first_ring, first_count, near, near_count,
                band_weights, np.nan, step, linear_growth, far_table,
            )  # fmt: skip
            if not np.isfinite(gradient):
                finished = False
                break
            first_near = (near, near_count)

        shared_scale = unit_scale
        if geometry_steps:
            shared_scale = np.where(np.isfinite(band_gradients), band_gradients, 0.0)
        angles, intens, variances, total_points, coeffs, covariance, rms, weighted_rms, band_rms = (
            _joint_ring_iteration_numba(
                sampling_stack, raw_stack, order, masks, n_masks, var_stack, use_variance, x0, y0, sma, eps, pa,
                use_eccentric_anomaly, clip[0], clip[1], clip[2], band_weights, shared_scale, ring_table,
            )
        )  # fmt: skip
        count = angles.shape[0]
        # Stop codes 1 and 3 belong to the Python loop.
        if count < total_points * (1.0 - max_flagged_fraction) or count < 6 + n_bands:
            finished = False
            break

        # The gradient is kept until the fit stalls. Without a variance map the first one is
        # already pooled with the weights of the solve.
        if i == 0:
            measure = use_variance or not geometry_steps
        else:
            measure = not lazy_gradient or no_improvement_count >= 3 or np.isnan(gradient_error) or lexceed
        if measure:
            inner = _sample_statistics(intens, variances, use_variance)
            if first_near is None:
                near, near_count = _ring_means(
                    arrays, x0, y0, near_sma, eps, pa, use_eccentric_anomaly, clip, near_table
                )
            else:
                near, near_count = first_near  # the same ellipse
            if near_count == 0:
                finished = False
                break
            gradient, gradient_error, band_gradients, band_gradient_errors = _joint_gradient(
                arrays, x0, y0, sma, eps, pa, use_eccentric_anomaly, clip, inner, count, near, near_count,
                _pooling_weights(band_weights, variances, use_variance), previous_gradient, step, linear_growth,
                far_table,
            )  # fmt: skip
            if not np.isfinite(gradient):
                finished = False
                break
            if no_improvement_count >= 3:
                no_improvement_count = 0

        band_scale = unit_scale
        if geometry_steps:
            # From geometry steps to amplitudes: the step below divides by this gradient again.
            if gradient != 0.0:
                band_scale = shared_scale / gradient
            conversion = np.ones(n_bands + 4)
            conversion[n_bands:] = gradient
            coeffs = coeffs * conversion
            covariance = covariance * np.outer(conversion, conversion)

        if not np.isnan(gradient_error):
            previous_gradient = gradient
        if gradient == 0.0:
            stop_code = -1
            break
        relative_error = abs(gradient_error / gradient) if gradient < 0.0 else np.nan
        if not going_inwards and not (permissive_geometry and np.isnan(relative_error)):
            if np.isnan(relative_error) or relative_error > max_gradient_error:
                if lexceed:
                    stop_code = -1
                    break
                lexceed = True

        a1, b1, a2, b2, largest, amplitude = largest_free_harmonic(
            coeffs[n_bands], coeffs[n_bands + 1], coeffs[n_bands + 2], coeffs[n_bands + 3],
            gradient, eps, fix_center, fix_pa, fix_eps,
        )  # fmt: skip
        if abs(amplitude) < min_amplitude:
            min_amplitude = abs(amplitude)
            no_improvement_count = 0
            has_best = True
            best_x0, best_y0, best_eps, best_pa = x0, y0, eps, pa
            best_rms, best_gradient = rms, gradient
            best_gradient_error, best_relative_error = gradient_error, relative_error
            best_band_gradients, best_band_errors = band_gradients, band_gradient_errors
            best_scale, best_band_rms = band_scale, band_rms
            best_total_points = total_points
            best_angles, best_intens, best_variances = angles, intens, variances
            best_coeffs, best_covariance = coeffs, covariance
        else:
            no_improvement_count += 1

        scatter = weighted_rms if np.isfinite(weighted_rms) else rms
        if abs(amplitude) < convergence_limit * max(scatter, noise_floor) and i >= minit:
            converged = True
            break

        damping = geometry_damping
        if gradient_error > 0.0:  # False for NaN; an error of zero needs no damping
            damping *= min(max(abs(gradient / gradient_error) / 3.0, 0.1), 1.0)
        old_x0, old_y0, old_eps, old_pa = x0, y0, eps, pa
        x0, y0, eps, pa = step_geometry(
            x0, y0, eps, pa, sma, gradient, a1, b1, a2, b2, largest, damping, update_all,
            fix_center, fix_pa, fix_eps, clip_shift, clip_pa, clip_eps, 0.0, 0.0, 0.0, 0.0,
        )  # fmt: skip

        if geometry_convergence and i >= minit:
            turn = abs(pa - old_pa)
            change = max(
                abs(x0 - old_x0) / max(sma, 1.0),
                abs(y0 - old_y0) / max(sma, 1.0),
                abs(eps - old_eps),
                min(turn, np.pi - turn) / np.pi,
            )
            stable_count = stable_count + 1 if change < geometry_tolerance else 0
            if stable_count >= geometry_stable_iters:
                converged = True
                break

    return JointRingLoopResult(
        finished and has_best,
        stop_code,
        niter,
        converged,
        best_x0,
        best_y0,
        best_eps,
        best_pa,
        best_rms,
        best_gradient,
        best_gradient_error,
        best_relative_error,
        best_band_gradients,
        best_band_errors,
        best_scale,
        best_band_rms,
        best_total_points,
        best_angles,
        best_intens,
        best_variances,
        best_coeffs,
        best_covariance,
    )


def _compiled_joint_ring_loop(arrays, x0, y0, sma, eps, pa, config, band_weights, going_inwards, scale, noise_floor):
    """Fit one ring with the options of ``config`` (an ``IsosterConfigMB``); see :data:`JointRingLoopResult`.

    ``arrays`` are those of ``sampling_mb.compiled_read_arguments``; ``scale`` is the ring's
    ``convergence_scale`` and ``noise_floor`` the floor of the convergence scatter, 0 for
    none. The caller checks that the options are ones the compiled loop covers
    (``fitting_mb._joint_ring_loop_supports``) and that ``0 <= eps < 1``. A ring whose solve
    is singular counts as not finished.
    """
    step, linear_growth = config.astep, config.linear_growth
    near_sma = sma + step if linear_growth else sma * (1.0 + step)
    far_sma = sma + 2 * step if linear_growth else sma * (1.0 + 2 * step)
    clip = (
        float(config.sclip if config.sclip_low is None else config.sclip_low),
        float(config.sclip if config.sclip_high is None else config.sclip_high),
        int(config.nclip),
    )
    try:
        return _joint_ring_loop_numba(
            arrays,
            float(x0),
            float(y0),
            float(sma),
            float(eps),
            float(pa),
            bool(config.use_eccentric_anomaly),
            clip,
            band_weights,
            harmonic_table(sma),
            harmonic_table(near_sma),
            harmonic_table(far_sma),
            config.maxit,
            config.minit,
            float(config.conver * scale),
            float(step),
            linear_growth,
            config.fix_center,
            config.fix_pa,
            config.fix_eps,
            float(config.fflag),
            float(config.maxgerr),
            bool(going_inwards),
            config.permissive_geometry,
            config.use_lazy_gradient,
            config.geometry_parameterized_solve,
            float(noise_floor),
            float(config.geometry_damping),
            limit_or_infinity(config.clip_max_shift),
            limit_or_infinity(config.clip_max_pa),
            limit_or_infinity(config.clip_max_eps),
            config.geometry_update_mode == "simultaneous",
            config.geometry_convergence,
            float(config.geometry_tolerance),
            config.geometry_stable_iters,
        )
    except np.linalg.LinAlgError:
        return None


#: None when numba is not available: ``fit_isophote_mb`` then iterates in Python.
joint_ring_loop = _compiled_joint_ring_loop if NUMBA_AVAILABLE else None

stamp_all_sources(globals())
