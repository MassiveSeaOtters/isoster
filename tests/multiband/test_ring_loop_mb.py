"""The compiled loop of a multi-band ring against the Python loop of ``fit_isophote_mb``."""

import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from isoster.multiband import IsosterConfigMB, fit_image_multiband, fitting_mb
from isoster.multiband.numba_kernels_mb import NUMBA_AVAILABLE
from isoster.multiband.sampling_mb import prepare_inputs, prepare_sampling_stack

needs_numba = pytest.mark.skipif(not NUMBA_AVAILABLE, reason="the compiled loop needs numba")

SIZE = 121
NOISE = 0.15
LETTERS = "ugrizyjhk"


def _bands(n_bands=3, noise=NOISE, eps=0.3, pa=0.5, seed=3):
    """One galaxy in ``n_bands`` bands: own flux and scale length per band, a three-fold term, own noise."""
    random = np.random.default_rng(seed)
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    dx, dy = x - 60.3, y - 59.6
    major = dx * np.cos(pa) + dy * np.sin(pa)
    minor = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.hypot(major, minor / (1.0 - eps))
    shape = 1.0 + 0.03 * np.cos(3 * np.arctan2(minor, major))
    return [
        (50.0 + 40.0 * b) * np.exp(-radius / (9.0 + 0.7 * b)) * shape + random.normal(scale=noise, size=radius.shape)
        for b in range(n_bands)
    ]


def _variance_maps(n_bands, noise=NOISE):
    ramp = 1.0 + np.linspace(0, 1, SIZE)[None, :] * np.ones((SIZE, 1))
    return [noise**2 * (1.0 + 0.5 * b) * ramp for b in range(n_bands)]


def _mask():
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[30:38, 80:90] = True
    return mask


def _fit(images, mask=None, variances=None, **options):
    names = list(LETTERS[: len(images)])
    settings = {"x0": 60.0, "y0": 60.0, "eps": 0.2, "pa": 0.4, "sma0": 8.0, "maxsma": 55.0, "debug": True, **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config = IsosterConfigMB(bands=names, reference_band=names[0], **settings)
        return fit_image_multiband(images, mask, config, variance_maps=variances)["isophotes"]


def _count_loop(monkeypatch):
    """Record, for every ring given to the compiled loop, whether it finished it."""
    finished = []
    original = fitting_mb.joint_ring_loop

    def counted(*args):
        result = original(*args)
        finished.append(result is not None and bool(result.finished))
        return result

    monkeypatch.setattr(fitting_mb, "joint_ring_loop", counted)
    return finished


def _assert_same_rings(compiled, python):
    """Equal rings: to the last bit where this was written, but for the last digit of a gradient error.

    The tolerance leaves room for processors where numba's and NumPy's arithmetic differ in
    the last bit. ``pa`` is compared through its harmless wrap at pi.
    """
    assert len(compiled) == len(python)
    for new, old in zip(compiled, python):
        assert list(new) == list(old)
        assert (new["stop_code"], new["niter"]) == (old["stop_code"], old["niter"]), old["sma"]
        for key, value in old.items():
            assert type(new[key]) is type(value), key
            if key == "pa":
                assert abs((new[key] - value + np.pi / 2) % np.pi - np.pi / 2) < 1e-7
            else:
                np.testing.assert_allclose(new[key], value, rtol=1e-7, atol=1e-9, err_msg=f"{key} {old['sma']}")


OPTIONS = {
    "default": {},
    "amplitude_solve": {"geometry_parameterized_solve": False},
    "raw_units": {"band_noise_normalization": False},
    "band_weights": {"band_weights": {"u": 0.4, "g": 1.7, "r": 1.0}},
    "bilinear": {"sampling_interpolation": "bilinear"},
    "eccentric_anomaly": {"use_eccentric_anomaly": True},
    "simultaneous": {"geometry_update_mode": "simultaneous", "geometry_damping": 0.5},
    "every_gradient": {"use_lazy_gradient": False},
    "linear_growth": {"linear_growth": True, "astep": 2.0},
    "clipping": {"sclip_low": 2.0, "sclip_high": 2.5, "nclip": 3},
    "no_clipping": {"nclip": 0, "minit": 1},
    "noise_floor": {"sigma_bg": 0.3},
    "noise_floor_per_band": {"sigma_bg": {"u": 0.3, "g": 0.5, "r": 0.2}},
    "geometry_convergence": {"geometry_convergence": True, "conver": 0.001},
    "few_iterations": {"maxit": 8, "minit": 4, "conver": 0.001, "full_photometry": True},
    "strict_gradient": {"maxgerr": 0.05},
    "permissive": {"permissive_geometry": True, "maxgerr": 0.05},
    "no_step_limits": {"clip_max_shift": None, "clip_max_pa": None, "clip_max_eps": None},
    "tight_step_limits": {"clip_max_shift": 0.05, "clip_max_pa": 0.02, "clip_max_eps": 0.01},
    "fixed_center": {"fix_center": True},
    "fixed_pa": {"fix_pa": True},
    "fixed_eps": {"fix_eps": True},
    "no_debug": {"debug": False},
    "no_errors": {"compute_errors": False, "compute_deviations": False},
    "plain_errors": {"use_corrected_errors": False, "convergence_scaling": "none"},
    "shared_harmonics": {"multiband_higher_harmonics": "shared"},
    "joint_harmonics": {"multiband_higher_harmonics": "simultaneous_original"},
}


@needs_numba
@pytest.mark.parametrize("use_variance", [False, True], ids=["no_map", "map"])
@pytest.mark.parametrize("name", OPTIONS)
def test_compiled_loop_equals_python_loop(monkeypatch, name, use_variance):
    images, variances = _bands(), _variance_maps(3) if use_variance else None
    finished = _count_loop(monkeypatch)
    compiled = _fit(images, _mask(), variances, **OPTIONS[name])
    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)
    _assert_same_rings(compiled, _fit(images, _mask(), variances, **OPTIONS[name]))
    assert sum(finished) > 0.8 * len(finished) > 10


@needs_numba
@pytest.mark.parametrize("use_variance", [False, True], ids=["no_map", "map"])
@pytest.mark.parametrize("n_bands", [2, 5, 9])
def test_any_number_of_bands(monkeypatch, n_bands, use_variance):
    """Nine bands: from eight terms on, NumPy adds in another order, which the pooled gradient follows."""
    images, variances = _bands(n_bands), _variance_maps(n_bands) if use_variance else None
    finished = _count_loop(monkeypatch)
    compiled = _fit(images, _mask(), variances)
    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)
    _assert_same_rings(compiled, _fit(images, _mask(), variances))
    assert sum(finished) > 0.8 * len(finished) > 10


@needs_numba
def test_noisy_galaxies_with_large_masks(monkeypatch):
    """Fits where many rings lose their gradient, stall or are left to the Python loop."""
    finished = _count_loop(monkeypatch)
    compiled_loop = fitting_mb.joint_ring_loop
    stop_codes = set()
    for seed in range(8):
        random = np.random.default_rng(seed)
        images = _bands(3, noise=4.0, eps=random.uniform(0.0, 0.7), pa=random.uniform(0.0, 3.0), seed=seed)
        images[0][random.random((SIZE, SIZE)) < 0.01] = np.nan
        variances = _variance_maps(3, noise=4.0) if seed % 2 else None
        if variances is not None:
            variances[1][random.random((SIZE, SIZE)) < 0.01] = -1.0
        mask = np.zeros((SIZE, SIZE), dtype=bool)
        for y, x in random.integers(0, SIZE - 20, (12, 2)):
            mask[y : y + 20, x : x + 20] = True
        clipping = dict(nclip=3, sclip=2.0, fflag=0.05) if seed % 4 == 0 else {}  # many flagged samples
        options = dict(maxit=15, **clipping, use_lazy_gradient=seed % 3 != 0)
        compiled = _fit(images, mask, variances, **options)
        monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)
        python = _fit(images, mask, variances, **options)
        monkeypatch.setattr(fitting_mb, "joint_ring_loop", compiled_loop)
        _assert_same_rings(compiled, python)
        stop_codes |= {ring["stop_code"] for ring in python}
    assert stop_codes == {-1, 0, 1, 2, 3}
    assert 20 < sum(finished) < len(finished) - 20


@needs_numba
@pytest.mark.parametrize("use_variance", [False, True], ids=["no_map", "map"])
@pytest.mark.parametrize("interpolation", ["cubic", "bilinear"])
def test_rings_that_cross_the_image_edge(monkeypatch, interpolation, use_variance):
    """A galaxy near a corner, one mask per band, read-only single-precision images."""
    images = [np.asarray(image[45:, 35:], dtype=np.float32) for image in _bands()]
    masks = [np.zeros(images[0].shape, dtype=bool) for _ in images]
    for band, mask in enumerate(masks):
        mask[40 + 6 * band : 44 + 6 * band, 30:36] = True
    for array in images:
        array.setflags(write=False)
    variances = [variance[45:, 35:] for variance in _variance_maps(3)] if use_variance else None
    options = dict(x0=25.0, y0=14.5, sma0=6.0, maxsma=45.0, sampling_interpolation=interpolation)
    finished = _count_loop(monkeypatch)
    compiled = _fit(images, masks, variances, **options)
    monkeypatch.setattr(fitting_mb, "joint_ring_loop", None)
    _assert_same_rings(compiled, _fit(images, masks, variances, **options))
    assert sum(finished) > 15
    # Rings beyond the edge at y = 0 were fitted, with fewer samples than a whole ring has.
    assert any(ring["sma"] > 25 and ring["ndata"] < 5 * ring["sma"] and ring["stop_code"] == 0 for ring in compiled)


@needs_numba
@pytest.mark.parametrize(
    "overrides",
    [
        {"integrator": "median", "fit_per_band_intens_jointly": False},
        {"fit_per_band_intens_jointly": False},
        {"loose_validity": True},
        {"harmonic_combination": "ref"},
        {"multiband_higher_harmonics": "simultaneous_in_loop"},
        {"use_central_regularization": True},
    ],
    ids=lambda value: next(iter(value)) + "_" + str(next(iter(value.values()))),
)
def test_other_kinds_of_fit_stay_with_the_python_loop(monkeypatch, overrides):
    finished = _count_loop(monkeypatch)
    assert len(_fit(_bands(), maxsma=20.0, **overrides)) > 5
    assert not finished


@needs_numba
def test_outer_regularization_uses_the_compiled_loop_only_inwards(monkeypatch):
    finished = _count_loop(monkeypatch)
    rings = _fit(_bands(), maxsma=20.0, use_outer_center_regularization=True)
    assert len(finished) == sum(0.0 < ring["sma"] < 8.0 for ring in rings)


@needs_numba
def test_a_singular_solve_is_left_to_the_python_loop(monkeypatch):
    """The compiled call raises on a singular matrix; the ring is then fitted in Python."""
    from isoster.multiband import ring_loop_mb

    def singular(*args):
        raise np.linalg.LinAlgError("Matrix is singular to machine precision.")

    images = _bands()
    expected = _fit(images)
    monkeypatch.setattr(ring_loop_mb, "_joint_ring_loop_numba", singular)
    finished = _count_loop(monkeypatch)
    _assert_same_rings(_fit(images), expected)
    assert finished and not any(finished)


@needs_numba
@pytest.mark.parametrize("use_variance", [False, True], ids=["no_map", "map"])
@pytest.mark.parametrize("linear_growth", [False, True])
def test_gradient_equals_compute_joint_gradient(use_variance, linear_growth):
    """The pooled gradient, which is written twice, on random rings and random previous gradients."""
    from isoster.multiband import ring_loop_mb
    from isoster.multiband.numba_kernels_mb import harmonic_table
    from isoster.multiband.sampling_mb import compiled_read_arguments

    images, variances = _bands(3, noise=4.0), _variance_maps(3, noise=4.0) if use_variance else None
    image_stack, masks, var_stack = prepare_inputs(images, _mask(), variances)
    sampling_stack, order = prepare_sampling_stack(image_stack, "cubic")
    arrays = compiled_read_arguments(image_stack, masks, var_stack, sampling_stack, order)
    step = 1.7 if linear_growth else 0.13
    config = IsosterConfigMB(bands=list("ugr"), reference_band="u", astep=step, linear_growth=linear_growth, nclip=1)
    clip, weights = (3.0, 3.0, 1), np.array([0.6, 1.0, 2.0])
    random = np.random.default_rng(7)
    seen = {"decayed": 0, "measured": 0, "far ring": 0}
    for _ in range(400):
        sma, eps, pa = random.uniform(3.0, 50.0), random.uniform(0.0, 0.8), random.uniform(0.0, np.pi)
        x0, y0 = 60.0 + random.normal(0.0, 2.0, 2)
        previous = None if random.random() < 0.3 else -(10.0 ** random.uniform(-3.0, 1.0))
        geometry = dict(x0=x0, y0=y0, sma=sma, eps=eps, pa=pa)
        expected = fitting_mb.compute_joint_gradient(
            image_stack, masks, var_stack, geometry, config, weights, previous_gradient=previous,
            sampling_stack=sampling_stack, interpolation_order=order,
        )  # fmt: skip
        tables = [harmonic_table(sma + k * step if linear_growth else sma * (1.0 + k * step)) for k in (0, 1, 2)]
        near_sma = sma + step if linear_growth else sma * (1.0 + step)
        inner, near = (
            ring_loop_mb._ring_means(arrays, x0, y0, radius, eps, pa, False, clip, table)
            for radius, table in ((sma, tables[0]), (near_sma, tables[1]))
        )
        gradient, error, band_gradients, band_errors = ring_loop_mb._joint_gradient(
            arrays, x0, y0, sma, eps, pa, False, clip, *inner, *near, weights,
            np.nan if previous is None else previous, step, linear_growth, tables[2],
        )  # fmt: skip
        assert gradient == pytest.approx(expected[0], rel=1e-10)
        assert np.isnan(error) if expected[1] is None else error == pytest.approx(expected[1], rel=1e-10)
        np.testing.assert_allclose(band_gradients, expected[2], rtol=1e-10)
        np.testing.assert_allclose(band_errors, expected[3], rtol=1e-10)
        near_gradients = (near[0][0] - inner[0][0]) / (step if linear_growth else sma * step)
        seen["decayed" if expected[1] is None else "measured"] += 1
        seen["far ring"] += not np.allclose(near_gradients, band_gradients, rtol=1e-6)
    assert min(seen.values()) >= 20, seen


_SECOND_PROCESS = """
import sys
sys.path.insert(0, {folder!r})
from test_ring_loop_mb import _bands, _fit, _mask, _variance_maps
for variances in (None, _variance_maps(3)):
    for ring in _fit(_bands(), _mask(), variances):
        print([float(ring[key]).hex() for key in ("x0", "y0", "eps", "pa", "intens_g", "rms", "a4_r")])
"""


@needs_numba
def test_same_digits_from_a_fresh_and_from_a_filled_cache(tmp_path):
    """A process that compiles the routines and one that loads them from disk agree to the last bit."""
    environment = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path), "PYTHONPATH": os.pathsep.join(sys.path)}
    script = _SECOND_PROCESS.format(folder=os.path.dirname(__file__))
    runs = [
        subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True)
        for _ in range(2)
    ]
    assert runs[0].returncode == 0, runs[0].stderr
    assert runs[0].stdout.count("\n") > 40
    assert runs[0].stdout == runs[1].stdout
