"""The iteration loop of one ring, in one compiled call.

:func:`isoster.fitting.fit_isophote` iterates in Python: read the ring, fit its first and
second harmonics, measure the gradient when needed, test for convergence, move the
ellipse. Each step is compiled, but a small ring spends more time between the steps than
in them. ``ring_loop`` runs the whole loop compiled for the default kind of fit (mean
integrator, polar-angle sampling, no ISOFIT, no regularization). The Python loop serves
every other fit and is the reference: both give the same numbers.

Two rules are shared, so they cannot drift apart: :func:`largest_free_harmonic` (which
harmonic drives the step) and :func:`step_geometry` (the step). The Python loop calls them
too; without numba they run as plain Python. What is written twice, here and in
``fitting.py``, is the gradient (:func:`_ring_gradient` against ``compute_gradient``) and the
bookkeeping of the loop (stop codes, best iteration); ``tests/unit/test_ring_loop.py``
compares the two fits ring by ring.

This module is compiled without the rounding freedoms of ``numba_kernels``: NaN stands for
"not measured" here and must survive every test.
"""

from collections import namedtuple

import numpy as np

from ._numba_cache import stamp_all_sources
from ._shared import _tikhonov_alpha
from .numba_kernels import (
    NUMBA_AVAILABLE,
    _read_clipped_ring_numba,
    _ring_angle_table,
    _ring_iteration_numba,
    njit,
)

_step_shrinkage = njit(cache=True)(_tikhonov_alpha)

#: Ellipticity never exceeds this value.
MAX_ELLIPTICITY = 0.95

#: Fewest usable samples of a ring (``fitting.MIN_RING_SAMPLES``).
_MIN_RING_SAMPLES = 6


# =============================================================================
# Rules shared with the Python loop
# =============================================================================


@njit(cache=True)
def largest_free_harmonic(a1, b1, a2, b2, gradient, eps, fix_center, fix_pa, fix_eps):
    """``(a1, b1, a2, b2, index, amplitude)``: the harmonics that can move, and the largest.

    The harmonic of a fixed parameter counts as zero. So does ``b2`` on a circle whose PA
    is fixed when it asks for a negative ellipticity: that ellipse is the present one
    turned by 90 degrees, which ``fix_pa`` forbids, so the circle is the best allowed shape
    and the harmonic must neither block the convergence test nor hide the center's.
    """
    if fix_center:
        a1 = b1 = 0.0
    if fix_pa:
        a2 = 0.0
    if fix_eps or (fix_pa and eps == 0.0 and b2 * gradient > 0.0):
        b2 = 0.0
    index, amplitude = 0, a1
    if abs(b1) > abs(amplitude):
        index, amplitude = 1, b1
    if abs(a2) > abs(amplitude):
        index, amplitude = 2, a2
    if abs(b2) > abs(amplitude):
        index, amplitude = 3, b2
    return a1, b1, a2, b2, index, amplitude


@njit(cache=True)
def step_ellipticity(eps, pa, correction, fix_pa):
    """``(eps, pa)`` after subtracting ``correction`` from the ellipticity.

    A step below zero means that the long axis is the present short one: the ellipticity
    changes sign and the PA turns by 90 degrees. With ``fix_pa`` the PA may not turn, and
    the ellipse stops at the circle. Otherwise a circle becomes eps = 0.05, because its PA
    could not be fitted.
    """
    eps = min(eps - correction, MAX_ELLIPTICITY)
    if fix_pa:
        return max(eps, 0.0), pa
    if eps < 0.0:
        eps = min(-eps, MAX_ELLIPTICITY)
        pa = (pa + np.pi / 2) % np.pi
    if eps == 0.0:
        eps = 0.05
    return eps, pa


@njit(cache=True)
def step_geometry(
    x0,
    y0,
    eps,
    pa,
    sma,
    gradient,
    a1,
    b1,
    a2,
    b2,
    index,
    damping,
    update_all,
    fix_center,
    fix_pa,
    fix_eps,
    clip_shift,
    clip_pa,
    clip_eps,
    outer_strength,
    outer_center,
    outer_eps,
    outer_pa,
):
    """The next ``(x0, y0, eps, pa)`` of an iteration.

    Args:
        x0, y0, eps, pa, sma: The present ellipse.
        gradient: Radial intensity gradient (not zero).
        a1, b1, a2, b2, index: From :func:`largest_free_harmonic`.
        damping: Factor on every step.
        update_all: Move every free parameter (``geometry_update_mode='simultaneous'``)
            instead of the one with the largest harmonic.
        clip_shift, clip_pa, clip_eps: Largest step of the center, PA and ellipticity;
            infinity for no limit.
        outer_strength: Strength of the outer regularization, 0 when it is off.
        outer_center, outer_eps, outer_pa: The ring's harmonic-amplitude noise over the
            tolerance of the parameter. Times a step-per-amplitude coefficient it gives
            (1-sigma uncertainty of the parameter) / (its tolerance).
    """
    if update_all:
        if not fix_center:
            # Center corrections (minor/major axis)
            coeff_minor = (1.0 - eps) / gradient
            coeff_major = 1.0 / gradient
            aux_minor = -a1 * coeff_minor * damping
            aux_major = -b1 * coeff_major * damping
            aux_minor = (1.0 - _step_shrinkage(coeff_minor * outer_center, outer_strength)) * aux_minor
            aux_major = (1.0 - _step_shrinkage(coeff_major * outer_center, outer_strength)) * aux_major
            # The clip acts on the length of the shift, with a floor that grows with the
            # radius so that outer rings are not frozen by an absolute limit in pixels.
            # The one-parameter update below uses the plain limit.
            max_shift = max(clip_shift, 0.05 * sma)
            shift_length = np.sqrt(aux_minor**2 + aux_major**2)
            if shift_length > max_shift:
                scale = max_shift / shift_length
                aux_minor *= scale
                aux_major *= scale
            x0 += -aux_minor * np.sin(pa) + aux_major * np.cos(pa)
            y0 += aux_minor * np.cos(pa) + aux_major * np.sin(pa)
        move_pa, move_eps = not fix_pa, not fix_eps
    else:
        if index <= 1:
            # a1 moves the center along the minor axis, b1 along the major axis.
            coeff = (1.0 - eps) / gradient if index == 0 else 1.0 / gradient
            aux = -(a1 if index == 0 else b1) * coeff * damping
            aux = (1.0 - _step_shrinkage(coeff * outer_center, outer_strength)) * aux
            aux = min(max(aux, -clip_shift), clip_shift)
            if index == 0:
                x0 -= aux * np.sin(pa)
                y0 += aux * np.cos(pa)
            else:
                x0 += aux * np.cos(pa)
                y0 += aux * np.sin(pa)
        move_pa, move_eps = index == 2, index == 3
    if move_pa:
        denominator = (1.0 - eps) ** 2 - 1.0
        if abs(denominator) < 1e-10:
            denominator = -1e-10
        coeff = 2.0 * (1.0 - eps) / sma / gradient / denominator
        correction = a2 * coeff * damping
        correction = (1.0 - _step_shrinkage(coeff * outer_pa, outer_strength)) * correction
        pa = (pa + min(max(correction, -clip_pa), clip_pa)) % np.pi
    if move_eps:
        coeff = 2.0 * (1.0 - eps) / sma / gradient
        correction = b2 * coeff * damping
        correction = (1.0 - _step_shrinkage(coeff * outer_eps, outer_strength)) * correction
        eps, pa = step_ellipticity(eps, pa, min(max(correction, -clip_eps), clip_eps), fix_pa)
    return x0, y0, eps, pa


# =============================================================================
# The compiled loop
# =============================================================================


@njit(cache=True)
def _block_sum(values, start, size):
    """Sum of up to 128 values in the order of NumPy's inner loop (eight running sums)."""
    end = start + size
    if size < 8:
        total = 0.0
        for i in range(start, end):
            total += values[i]
        return total
    s0, s1, s2, s3 = values[start], values[start + 1], values[start + 2], values[start + 3]
    s4, s5, s6, s7 = values[start + 4], values[start + 5], values[start + 6], values[start + 7]
    i = start + 8
    while i + 8 <= end:
        s0 += values[i]
        s1 += values[i + 1]
        s2 += values[i + 2]
        s3 += values[i + 3]
        s4 += values[i + 4]
        s5 += values[i + 5]
        s6 += values[i + 6]
        s7 += values[i + 7]
        i += 8
    total = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
    while i < end:
        total += values[i]
        i += 1
    return total


@njit(cache=True)
def _pairwise_sum(values):
    """``np.add.reduce(values)`` to the last bit: NumPy's pairwise summation.

    NumPy halves an array until the pieces hold at most 128 values and adds the pieces'
    sums in pairs. Following it keeps the compiled loop equal to the Python loop instead of
    equal to rounding. Written with a stack because a cached recursive numba function
    crashes when it is loaded again.
    """
    if values.size <= 128:
        return _block_sum(values, 0, values.size)
    starts = np.empty(128, np.int64)
    sizes = np.empty(128, np.int64)
    sums = np.empty(64)
    starts[0], sizes[0] = 0, values.size
    pending, finished = 1, 0
    while pending > 0:
        pending -= 1
        start, size = starts[pending], sizes[pending]
        if size < 0:  # both halves are done
            finished -= 1
            sums[finished - 1] += sums[finished]
        elif size <= 128:
            sums[finished] = _block_sum(values, start, size)
            finished += 1
        else:
            half = size // 2
            half -= half % 8
            sizes[pending] = -1
            starts[pending + 1], sizes[pending + 1] = start + half, size - half
            starts[pending + 2], sizes[pending + 2] = start, half
            pending += 3
    return sums[0]


@njit(cache=True)
def _mean_and_its_variance(intens, variances, use_variance):
    """``_shared._ring_statistic_and_variance`` for the mean."""
    n = intens.size
    mean = _pairwise_sum(intens) / n
    if use_variance:
        return mean, _pairwise_sum(variances) / n**2
    deviations = intens - mean
    scatter = np.sqrt(_pairwise_sum(deviations * deviations) / n)
    return mean, scatter**2 / n


@njit(cache=True)
def _ring_gradient(
    image,
    order,
    mask,
    use_mask,
    variance_map,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    clip_low,
    clip_high,
    nclip,
    intens,
    variances,
    previous,
    step,
    linear_growth,
    near_sines,
    near_cosines,
    far_sines,
    far_cosines,
):
    """``fitting.compute_gradient`` for the mean: ``(gradient, error, measured)``.

    ``previous`` and ``error`` are NaN where the Python function has None. ``measured`` is
    False when the first comparison ring has no usable sample.
    """
    mean, mean_variance = _mean_and_its_variance(intens, variances, use_variance)
    near_sma = sma + step if linear_growth else sma * (1.0 + step)
    near_intens, near_variances = _read_clipped_ring_numba(
        image, order, mask, use_mask, variance_map, use_variance, x0, y0, near_sma, eps, pa,
        clip_low, clip_high, nclip, near_sines, near_cosines,
    )  # fmt: skip
    if near_intens.size == 0:
        return np.nan, np.nan, False
    near_mean, near_variance = _mean_and_its_variance(near_intens, near_variances, use_variance)
    distance = step if linear_growth else sma * step
    gradient = (near_mean - mean) / distance
    error = np.nan
    if np.isfinite(mean_variance) and np.isfinite(near_variance):
        error = np.sqrt(mean_variance + near_variance) / distance
    if np.isnan(previous):
        previous = gradient if np.isnan(error) else gradient + error
    relative_error = np.inf if (np.isnan(error) or gradient == 0.0) else abs(error / gradient)

    # A gradient that is neither steep enough nor reliable is measured over twice the step.
    if gradient >= previous / 3.0 and relative_error >= 0.3:
        far_sma = sma + 2 * step if linear_growth else sma * (1.0 + 2 * step)
        far_intens, far_variances = _read_clipped_ring_numba(
            image, order, mask, use_mask, variance_map, use_variance, x0, y0, far_sma, eps, pa,
            clip_low, clip_high, nclip, far_sines, far_cosines,
        )  # fmt: skip
        if far_intens.size > 0:
            far_mean, far_variance = _mean_and_its_variance(far_intens, far_variances, use_variance)
            distance = 2 * step if linear_growth else sma * 2 * step
            gradient = (far_mean - mean) / distance
            error = np.nan
            if np.isfinite(mean_variance) and np.isfinite(far_variance):
                error = np.sqrt(mean_variance + far_variance) / distance
    if gradient >= previous / 3.0:
        return previous * 0.8, np.nan, True
    return gradient, error, True


#: What the compiled loop hands back. ``finished`` False: the ring met a case the compiled
#: loop leaves to the Python loop, and nothing else in the tuple may be used. The fields
#: from ``x0`` on describe the best iteration, the one the ring reports. ``gradient_error``
#: and ``relative_error`` are NaN where the Python loop has None.
RingLoopResult = namedtuple(
    "RingLoopResult",
    "finished stop_code niter converged x0 y0 eps pa rms gradient gradient_error relative_error "
    "residual_variance total_points angles intens variances coeffs covariance",
)


@njit(cache=True)
def _ring_loop_numba(
    image,
    order,
    mask,
    use_mask,
    variance_map,
    use_variance,
    x0,
    y0,
    sma,
    eps,
    pa,
    clip_low,
    clip_high,
    nclip,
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
    """The compiled part of :func:`ring_loop`: the loop of ``fitting.fit_isophote``."""
    ring_angles, ring_sines, ring_cosines = ring_table
    _, near_sines, near_cosines = near_table
    _, far_sines, far_cosines = far_table

    finished, converged, lexceed, has_best = True, False, False, False
    stop_code = 0
    niter = 0
    min_amplitude = np.inf
    previous_gradient = np.nan
    gradient = gradient_error = np.nan
    no_improvement_count = 0
    stable_count = 0

    best_x0, best_y0, best_eps, best_pa = x0, y0, eps, pa
    best_rms = best_gradient = best_gradient_error = best_relative_error = np.nan
    best_residual_variance = 0.0
    best_total_points = 0
    best_angles = best_intens = best_variances = np.empty(0)
    best_coeffs = np.zeros(5)
    best_covariance = np.zeros((5, 5))

    for i in range(maxit):
        niter = i + 1
        angles, intens, variances, total_points, coeffs, covariance, rms, usable = _ring_iteration_numba(
            image, order, mask, use_mask, variance_map, use_variance, x0, y0, sma, eps, pa,
            clip_low, clip_high, nclip, ring_angles, ring_sines, ring_cosines,
        )  # fmt: skip
        count = intens.size
        # Stop codes 1 and 3 and degenerate fits belong to the Python loop.
        if not usable or count < total_points * (1.0 - max_flagged_fraction) or count < _MIN_RING_SAMPLES:
            finished = False
            break

        # The gradient is kept until the fit stalls.
        if i == 0 or not lazy_gradient or no_improvement_count >= 3 or np.isnan(gradient_error) or lexceed:
            gradient, gradient_error, measured = _ring_gradient(
                image, order, mask, use_mask, variance_map, use_variance, x0, y0, sma, eps, pa,
                clip_low, clip_high, nclip, intens, variances, previous_gradient, step, linear_growth,
                near_sines, near_cosines, far_sines, far_cosines,
            )  # fmt: skip
            if not measured or not np.isfinite(gradient):
                finished = False
                break
            if no_improvement_count >= 3:
                no_improvement_count = 0
        if not np.isnan(gradient_error):
            previous_gradient = gradient
        relative_error = abs(gradient_error / gradient) if gradient < 0.0 else np.nan
        if not going_inwards and not (permissive_geometry and np.isnan(relative_error)):
            if np.isnan(relative_error) or relative_error > max_gradient_error:
                if lexceed:
                    stop_code = -1
                    break
                lexceed = True
        if gradient == 0.0:
            stop_code = -1
            break

        a1, b1, a2, b2, index, amplitude = largest_free_harmonic(
            coeffs[1], coeffs[2], coeffs[3], coeffs[4], gradient, eps, fix_center, fix_pa, fix_eps
        )
        if abs(amplitude) < min_amplitude:
            min_amplitude = abs(amplitude)
            no_improvement_count = 0
            has_best = True
            best_x0, best_y0, best_eps, best_pa = x0, y0, eps, pa
            best_rms, best_gradient = rms, gradient
            best_gradient_error, best_relative_error = gradient_error, relative_error
            # Residual variance of the fit with five terms (count is at least 6).
            best_residual_variance = max(rms * rms * count / (count - 5), noise_floor**2)
            best_total_points = total_points
            best_angles, best_intens, best_variances = angles, intens, variances
            best_coeffs, best_covariance = coeffs, covariance
        else:
            no_improvement_count += 1

        if abs(amplitude) < convergence_limit * max(rms, noise_floor) and i >= minit:
            converged = True
            break

        damping = geometry_damping
        if gradient_error > 0.0:  # False for NaN; an error of zero needs no damping
            damping *= min(max(abs(gradient / gradient_error) / 3.0, 0.1), 1.0)
        old_x0, old_y0, old_eps, old_pa = x0, y0, eps, pa
        x0, y0, eps, pa = step_geometry(
            x0, y0, eps, pa, sma, gradient, a1, b1, a2, b2, index, damping, update_all,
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

    return RingLoopResult(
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
        best_residual_variance,
        best_total_points,
        best_angles,
        best_intens,
        best_variances,
        best_coeffs,
        best_covariance,
    )


def limit_or_infinity(limit):
    """A step limit as the shared rules take it: infinity for None (no limit)."""
    return np.inf if limit is None else float(limit)


#: Kinds of input arrays whose ring routines :func:`_load_ring_routines` has loaded.
_loaded_array_kinds = set()


def _load_ring_routines(arrays_and_ellipse, clip, table):
    """Load the two ring routines on their own before the compiled loop that contains them.

    numba puts a second copy of a routine into every compiled function that calls it, and
    optimizes that copy again. The ring routines may reorder sums, so the two copies differ
    in the last digit, and whichever is loaded first serves both. In the process that
    compiles the loop that is the routine itself; without this step a later process, which
    loads the loop from numba's cache, would use the other one. A last digit matters for a
    ring that does not converge: the iterations amplify it until the ring ends elsewhere.
    """
    kind = tuple(array.flags.num for array in arrays_and_ellipse if isinstance(array, np.ndarray))
    if kind not in _loaded_array_kinds:
        _ring_iteration_numba(*arrays_and_ellipse, *clip, *table)
        _read_clipped_ring_numba(*arrays_and_ellipse, *clip, *table[1:])
        _loaded_array_kinds.add(kind)


def _compiled_ring_loop(
    image, order, mask, use_mask, variance_map, use_variance, x0, y0, sma, eps, pa, config, going_inwards, scale
):
    """Fit one ring with the options of ``config`` (an ``IsosterConfig``); see :data:`RingLoopResult`.

    The arrays are those of :func:`isoster.numba_kernels.ring_iteration`; ``scale`` is the
    ring's ``convergence_scale``. The caller checks that the options are ones the compiled
    loop covers (``fitting._ring_loop_supports``) and that ``0 <= eps < 1``.
    """
    step, linear_growth = config.astep, config.linear_growth
    near_sma = sma + step if linear_growth else sma * (1.0 + step)
    far_sma = sma + 2 * step if linear_growth else sma * (1.0 + 2 * step)
    ellipse = (float(x0), float(y0), float(sma), float(eps), float(pa))
    arrays_and_ellipse = (image, order, mask, use_mask, variance_map, use_variance, *ellipse)
    clip = (
        float(config.sclip if config.sclip_low is None else config.sclip_low),
        float(config.sclip if config.sclip_high is None else config.sclip_high),
        config.nclip,
    )
    tables = [_ring_angle_table(max(64, int(2 * np.pi * radius))) for radius in (sma, near_sma, far_sma)]
    _load_ring_routines(arrays_and_ellipse, clip, tables[0])
    return _ring_loop_numba(
        *arrays_and_ellipse,
        *clip,
        *tables,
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
        0.0 if config.sigma_bg is None else float(config.sigma_bg),
        float(config.geometry_damping),
        limit_or_infinity(config.clip_max_shift),
        limit_or_infinity(config.clip_max_pa),
        limit_or_infinity(config.clip_max_eps),
        config.geometry_update_mode == "simultaneous",
        config.geometry_convergence,
        float(config.geometry_tolerance),
        config.geometry_stable_iters,
    )


#: None when numba is not available: ``fit_isophote`` then iterates in Python.
ring_loop = _compiled_ring_loop if NUMBA_AVAILABLE else None

stamp_all_sources(globals())
