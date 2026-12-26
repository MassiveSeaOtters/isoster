"""The compiled loop of a ring against the Python loop of ``fit_isophote``, and the rules they share."""

import os
import subprocess
import sys

import numpy as np
import pytest

import isoster.fitting as fitting
import isoster.ring_loop as ring_loop_module
from isoster import fit_image
from isoster.config import IsosterConfig
from isoster.numba_kernels import NUMBA_AVAILABLE
from isoster.ring_loop import _pairwise_sum, largest_free_harmonic, step_ellipticity, step_geometry

needs_numba = pytest.mark.skipif(not NUMBA_AVAILABLE, reason="the compiled loop needs numba")

SIZE = 121
NOISE = 0.05


def _galaxy(eps=0.3, pa=0.5, noise=NOISE, seed=3):
    """Exponential galaxy with a planted three-fold term and noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    dx, dy = x - 60.3, y - 59.6
    major = dx * np.cos(pa) + dy * np.sin(pa)
    minor = -dx * np.sin(pa) + dy * np.cos(pa)
    radius = np.hypot(major, minor / (1.0 - eps))
    image = 50.0 * np.exp(-radius / 9.0) * (1.0 + 0.03 * np.cos(3 * np.arctan2(minor, major)))
    return image + rng.normal(scale=noise, size=image.shape)


def _count_loop(monkeypatch):
    """Record, for every ring given to the compiled loop, whether it finished it."""
    finished = []
    original = fitting.ring_loop

    def counted(*args):
        result = original(*args)
        finished.append(result.finished)
        return result

    monkeypatch.setattr(fitting, "ring_loop", counted)
    return finished


def _assert_same_rings(compiled, python):
    """Equal rings. On the machine where this was written they are equal to the last bits.

    The tolerance leaves room for processors where numba's and NumPy's sine differ in the
    last bit. ``pa`` is compared through its harmless wrap at pi.
    """
    assert len(compiled) == len(python)
    for new, old in zip(compiled, python):
        assert list(new) == list(old)
        assert (new["stop_code"], new["niter"]) == (old["stop_code"], old["niter"]), old["sma"]
        for key, value in old.items():
            if key == "pa":
                assert abs((new[key] - value + np.pi / 2) % np.pi - np.pi / 2) < 1e-7
            else:
                np.testing.assert_allclose(new[key], value, rtol=1e-7, atol=1e-9, err_msg=f"{key} {old['sma']}")


OPTIONS = {
    "default": {},
    "bilinear": {"sampling_interpolation": "bilinear"},
    "simultaneous": {"geometry_update_mode": "simultaneous", "geometry_damping": 0.5},
    "every_gradient": {"use_lazy_gradient": False},
    "linear_growth": {"linear_growth": True, "astep": 2.0},
    "clipping": {"sclip_low": 2.0, "sclip_high": 2.5, "nclip": 3},
    "no_clipping": {"nclip": 0, "minit": 1},
    "noise_floor": {"sigma_bg": 0.3},
    "geometry_convergence": {"geometry_convergence": True, "conver": 0.001},
    "few_iterations": {"maxit": 8, "minit": 4, "conver": 0.001, "full_photometry": True},
    "strict_gradient": {"maxgerr": 0.05},
    "permissive": {"permissive_geometry": True, "maxgerr": 0.05},
    "no_step_limits": {"clip_max_shift": None, "clip_max_pa": None, "clip_max_eps": None},
    "tight_step_limits": {"clip_max_shift": 0.05, "clip_max_pa": 0.02, "clip_max_eps": 0.01},
    "fixed_center": {"fix_center": True},
    "fixed_pa": {"fix_pa": True},
    "fixed_eps": {"fix_eps": True},
    "debug": {"debug": True},
    "lsb_lock": {"lsb_auto_lock": True, "debug": True},
    "no_errors": {"compute_errors": False, "compute_deviations": False},
    "plain_errors": {"use_corrected_errors": False, "convergence_scaling": "none"},
}


@needs_numba
@pytest.mark.parametrize("use_variance", [False, True], ids=["no_map", "map"])
@pytest.mark.parametrize("name", OPTIONS)
def test_compiled_loop_equals_python_loop(monkeypatch, name, use_variance):
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    mask[30:38, 80:90] = True
    variance = np.full(image.shape, NOISE**2) * (1.0 + np.linspace(0, 1, SIZE))[None, :] if use_variance else None
    config = IsosterConfig(
        **{"x0": 60.0, "y0": 60.0, "eps": 0.2, "pa": 0.4, "sma0": 8.0, "maxsma": 55.0, **OPTIONS[name]}
    )

    def fit():
        return fit_image(image, mask=mask, config=config, variance_map=variance)["isophotes"]

    finished = _count_loop(monkeypatch)
    compiled = fit()
    monkeypatch.setattr(fitting, "ring_loop", None)
    _assert_same_rings(compiled, fit())
    assert sum(finished) > 0.8 * len(finished) > 10


@needs_numba
@pytest.mark.parametrize(
    "overrides",
    [
        {"integrator": "median"},
        {"integrator": "adaptive", "lsb_sma_threshold": 20.0},
        {"use_eccentric_anomaly": True},
        {"simultaneous_harmonics": True},
        {"use_central_regularization": True},
    ],
    ids=lambda value: next(iter(value)) + "_" + str(next(iter(value.values()))),
)
def test_other_kinds_of_fit_stay_with_the_python_loop(monkeypatch, overrides):
    finished = _count_loop(monkeypatch)
    fit_image(_galaxy(), config=IsosterConfig(x0=60.0, y0=60.0, sma0=8.0, maxsma=20.0, **overrides))
    assert not finished


@needs_numba
def test_outer_regularization_uses_the_compiled_loop_only_inwards(monkeypatch):
    finished = _count_loop(monkeypatch)
    config = IsosterConfig(x0=60.0, y0=60.0, sma0=8.0, maxsma=20.0, use_outer_center_regularization=True)
    rings = fit_image(_galaxy(), config=config)["isophotes"]
    assert len(finished) == sum(0.0 < ring["sma"] < 8.0 for ring in rings)


@needs_numba
@pytest.mark.parametrize("case, stop_code", [("flagged", 1), ("few_samples", 3), ("no_signal", -1)])
def test_unusual_rings_are_handed_to_the_python_loop(monkeypatch, case, stop_code):
    image = _galaxy()
    mask = np.zeros(image.shape, dtype=bool)
    settings = {}
    if case == "flagged":
        settings = {"fflag": 0.001, "sclip": 1.0}
    elif case == "few_samples":
        mask[:] = True
        mask[70:73, 60:62] = False
        settings = {"nclip": 0}
    else:
        image[:] = 1.0
    start = {"x0": 60.0, "y0": 60.0, "eps": 0.2, "pa": 0.4}
    finished = _count_loop(monkeypatch)
    got = fitting.fit_isophote(image, mask, 12.0, start, IsosterConfig(**settings))
    assert finished == [False]
    assert got["stop_code"] == stop_code
    monkeypatch.setattr(fitting, "ring_loop", None)
    expected = fitting.fit_isophote(image, mask, 12.0, start, IsosterConfig(**settings))
    assert all(np.array_equal(got[key], expected[key], equal_nan=True) for key in expected)


@needs_numba
def test_a_second_process_reproduces_the_first(tmp_path):
    """The process that compiles and the next one, which loads from numba's cache, agree exactly.

    Without ``_load_ring_routines`` they used differently optimized copies of the ring
    routines and differed in the last digit, which rings that do not converge amplify.
    """
    script = (
        "import numpy as np\n"
        "from isoster import fit_image\n"
        "from isoster.config import IsosterConfig\n"
        "y, x = np.mgrid[:121, :121].astype(float)\n"
        "image = 50 * np.exp(-np.hypot(x - 60.3, (y - 59.6) / 0.7) / 9)\n"
        "image += np.random.default_rng(1).normal(0, 0.3, image.shape)\n"
        "config = IsosterConfig(x0=60.0, y0=60.0, eps=0.2, pa=0.4, sma0=8.0, maxsma=50.0, conver=0.001)\n"
        "for ring in fit_image(image, config=config)['isophotes']:\n"
        "    print(ring['niter'], *(float(ring[key]).hex() for key in ('x0', 'y0', 'eps', 'pa', 'rms', 'intens')))\n"
    )
    environment = {
        **os.environ,
        "NUMBA_CACHE_DIR": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
    }
    first, second = (
        subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True, check=True)
        for _ in range(2)
    )
    assert any(tmp_path.rglob("*.nbc"))
    assert first.stdout.count("\n") > 20
    assert first.stdout == second.stdout


@needs_numba
@pytest.mark.parametrize("linear_growth", [False, True])
@pytest.mark.parametrize("use_variance", [False, True])
def test_gradient_equals_compute_gradient(use_variance, linear_growth):
    """Rings of every kind: steep, lost in noise, rising, with and without an earlier gradient."""
    rng = np.random.default_rng(8)
    image = _galaxy(noise=1.5)
    mask = np.zeros(image.shape, dtype=bool)
    mask[30:38, 80:90] = True
    variance = 2.25 * (1.0 + rng.random(image.shape)) if use_variance else None
    step = 1.5 if linear_growth else 0.1
    options = dict(
        astep=step, linear_growth=linear_growth, integrator="mean", use_eccentric_anomaly=False, sclip=3.0, nclip=1
    )
    seen = {"measured": 0, "slope_guard_fallback": 0, "second_ring": 0}
    for _ in range(400):
        sma = rng.uniform(4.0, 50.0)
        ellipse = (60.0 + rng.normal(), 60.0 + rng.normal(), sma, rng.uniform(0.0, 0.6), rng.uniform(0.0, 3.0))
        geometry = dict(zip(("x0", "y0", "sma", "eps", "pa"), ellipse))
        previous = None if rng.random() < 0.3 else -(10.0 ** rng.uniform(-4, 0))
        arrays = (image, 1, mask, True, image if variance is None else variance, use_variance)
        intens, variances = fitting._read_clipped_ring(
            image, mask, *ellipse, False, (3.0, 1, None, None), variance, True, 1
        )
        near, far = (sma + k * step if linear_growth else sma * (1.0 + k * step) for k in (1, 2))
        tables = [ring_loop_module._ring_angle_table(max(64, int(2 * np.pi * radius)))[1:] for radius in (near, far)]
        gradient, error, measured = ring_loop_module._ring_gradient(
            *arrays, *ellipse, 3.0, 3.0, 1, intens, np.empty(0) if variances is None else variances,
            np.nan if previous is None else previous, step, linear_growth, *tables[0], *tables[1],
        )  # fmt: skip
        current = (None, intens) if variances is None else (None, intens, variances)
        reads = []
        with pytest.MonkeyPatch.context() as patch:
            original = fitting.read_clipped_ring_samples
            patch.setattr(fitting, "read_clipped_ring_samples", lambda *args: reads.append(1) or original(*args))
            expected, expected_error, status = fitting.compute_gradient(
                image, mask, geometry, options, previous, current, variance, True, return_status=True
            )
        assert measured
        np.testing.assert_allclose(gradient, expected, rtol=1e-12)
        np.testing.assert_allclose(error, np.nan if expected_error is None else expected_error, rtol=1e-12)
        seen[status] += 1
        seen["second_ring"] += len(reads) == 2
    assert min(seen.values()) > 20, seen


# --- the shared rules ----------------------------------------------------------------


@pytest.mark.parametrize("size", [0, 1, 7, 8, 9, 64, 127, 128, 129, 200, 257, 1000, 4097])
def test_pairwise_sum_is_numpy_sum(size):
    values = np.random.default_rng(size).normal(size=size) * 10.0 ** np.random.default_rng(1).uniform(-6, 6, size)
    assert _pairwise_sum(values) == np.add.reduce(values)


def test_largest_free_harmonic():
    free = (False, False, False)
    assert largest_free_harmonic(1.0, -4.0, 3.0, 2.0, -1.0, 0.2, *free) == (1.0, -4.0, 3.0, 2.0, 1, -4.0)
    assert largest_free_harmonic(1.0, -4.0, 3.0, 2.0, -1.0, 0.2, True, False, False) == (0.0, 0.0, 3.0, 2.0, 2, 3.0)
    assert largest_free_harmonic(1.0, -4.0, 5.0, 2.0, -1.0, 0.2, False, True, True)[2:] == (0.0, 0.0, 1, -4.0)
    # On a circle with a fixed PA, b2 / gradient > 0 asks for a negative ellipticity.
    assert largest_free_harmonic(1.0, 0.0, 0.0, -2.0, -1.0, 0.0, False, True, False)[3:] == (0.0, 0, 1.0)
    assert largest_free_harmonic(1.0, 0.0, 0.0, 2.0, -1.0, 0.0, False, True, False)[3:] == (2.0, 3, 2.0)
    assert largest_free_harmonic(1.0, 0.0, 0.0, -2.0, -1.0, 0.0, False, False, False)[3:] == (-2.0, 3, -2.0)


def test_step_ellipticity():
    assert step_ellipticity(0.3, 0.4, 0.1, False) == (pytest.approx(0.2), 0.4)
    assert step_ellipticity(0.1, 0.4, 0.3, False) == (pytest.approx(0.2), pytest.approx(0.4 + np.pi / 2))
    assert step_ellipticity(0.1, 0.4, 0.1, False) == (0.05, 0.4)
    assert step_ellipticity(0.9, 0.4, -0.3, True) == (0.95, 0.4)
    assert step_ellipticity(0.1, 0.4, 0.3, True) == (0.0, 0.4)


@pytest.mark.parametrize("update_all", [False, True])
def test_step_geometry_moves_toward_the_isophote(update_all):
    """Steps from displaced ellipses, with the harmonics of an exponential profile, reduce the offset."""
    true = np.array([60.0, 60.0, 0.3, 0.5])
    for index, offset in enumerate([(0.3, 0, 0, 0), (0, 0.3, 0, 0), (0, 0, 0, 0.05), (0, 0, 0.03, 0)]):
        ellipse = true + np.array(offset)
        image = _galaxy(noise=0.0)
        y, x = np.mgrid[:SIZE, :SIZE].astype(float)
        dx, dy = x - 60.0, y - 60.0
        major, minor = dx * np.cos(0.5) + dy * np.sin(0.5), -dx * np.sin(0.5) + dy * np.cos(0.5)
        image = 50.0 * np.exp(-np.hypot(major, minor / 0.7) / 9.0)
        data = fitting.extract_isophote_data(image, None, *ellipse[:2], 15.0, *ellipse[2:])
        coeffs, _ = fitting.fit_first_and_second_harmonics(data.angles, data.intens)
        gradient = -50.0 * np.exp(-15.0 / 9.0) / 9.0
        harmonics = largest_free_harmonic(*(float(c) for c in coeffs[1:]), gradient, ellipse[2], False, False, False)
        moved = step_geometry(
            *(float(value) for value in ellipse), 15.0, gradient, *harmonics[:5], 1.0, update_all,
            False, False, False, np.inf, np.inf, np.inf, 0.0, 0.0, 0.0, 0.0,
        )  # fmt: skip
        before, after = np.abs(ellipse - true), np.abs(np.array(moved) - true)
        assert after.sum() < 0.7 * before.sum(), index


def test_without_numba_the_python_loop_serves_every_fit():
    assert (ring_loop_module.ring_loop is None) == (not NUMBA_AVAILABLE)
    assert fitting.ring_loop is ring_loop_module.ring_loop


# --- a fixed position angle ----------------------------------------------------------


@pytest.mark.parametrize("compiled", [pytest.param(True, marks=needs_numba), False], ids=["compiled", "python"])
@pytest.mark.parametrize("update_mode", ["largest", "simultaneous"])
def test_fixed_pa_never_turns(monkeypatch, compiled, update_mode):
    """A step to a negative ellipticity turned the ellipse by 90 degrees although ``fix_pa`` was set.

    The galaxy is elongated at right angles to the fixed PA, so the circle is the best
    allowed shape on every ring. The fit must stop there, converge, and still find the center.
    """
    if not compiled:
        monkeypatch.setattr(fitting, "ring_loop", None)
    config = IsosterConfig(
        x0=60.0, y0=60.0, eps=0.2, pa=0.5 + np.pi / 2, sma0=8.0, maxsma=30.0, fix_pa=True,
        geometry_update_mode=update_mode, geometry_damping=0.7,
    )  # fmt: skip
    rings = [ring for ring in fit_image(_galaxy(noise=0.02), config=config)["isophotes"] if ring["sma"] > 3.0]
    assert len(rings) > 15
    for ring in rings:
        assert ring["pa"] == pytest.approx(0.5 + np.pi / 2, abs=1e-12)
        assert ring["eps"] == 0.0
        assert ring["stop_code"] == 0
        assert np.hypot(ring["x0"] - 60.3, ring["y0"] - 59.6) < 0.4


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fixed_pa_holds_on_a_nearly_round_noisy_galaxy(seed):
    image = _galaxy(eps=0.03, noise=0.5, seed=seed)
    config = IsosterConfig(x0=60.0, y0=60.0, eps=0.2, pa=0.5, sma0=8.0, maxsma=45.0, fix_pa=True)
    rings = fit_image(image, config=config)["isophotes"]
    assert all(ring["pa"] == pytest.approx(0.5, abs=1e-12) for ring in rings if ring["sma"] > 0)
    assert any(ring["eps"] > 0.02 for ring in rings if ring["sma"] > 0)


def test_free_pa_still_turns_when_the_ellipticity_changes_sign():
    config = IsosterConfig(x0=60.0, y0=60.0, eps=0.2, pa=0.5 + np.pi / 2, sma0=8.0, maxsma=20.0)
    rings = [ring for ring in fit_image(_galaxy(noise=0.02), config=config)["isophotes"] if ring["sma"] > 5.0]
    assert all(abs((ring["pa"] - 0.5 + np.pi / 2) % np.pi - np.pi / 2) < 0.1 for ring in rings)


def test_extremely_faint_flux_does_not_stop_the_fit():
    """Gradients whose square leaves the range of a float give infinite errors, not an exception."""
    image = _galaxy(noise=0.0) * 1e-160
    with np.errstate(all="ignore"):
        rings = fit_image(image, config=IsosterConfig(x0=60.0, y0=60.0, sma0=8.0, maxsma=40.0))["isophotes"]
    assert len(rings) > 20


_BOUNDS_CHECKED = """
import warnings
import numpy as np
import isoster
warnings.simplefilter("ignore")
from isoster.config import IsosterConfig
from isoster.fitting import fit_isophote
from isoster.sampling import prepare_sampling_image
y, x = np.mgrid[:121, :121]
image = 100.0 * np.exp(-np.hypot(x - 60.0, y - 60.0) / 15.0)
prepared, order = prepare_sampling_image(image, "cubic")
start = dict(x0=60.0, y0=60.0, eps=0.2, pa=0.4)
for sma, change in ((30.0, dict(pa=np.nan)), (30.0, dict(pa=np.inf)), (30.0, dict(x0=np.nan)), (-30.0, {}), (-8.0, {})):
    row = fit_isophote(image, None, sma, {**start, **change}, IsosterConfig(), sampling_image=prepared,
                       interpolation_order=order)
    print(row["stop_code"])
strip = np.exp(-np.arange(101.0) / 20.0)[None, :]
for thin in (strip, strip.T):  # an image one pixel high, and one pixel wide
    isoster.fit_image(thin, config=IsosterConfig(sma0=3.0, minsma=1.0, maxsma=10.0))
"""


@needs_numba
def test_impossible_start_ellipses_read_no_pixel_outside_the_image(tmp_path):
    """A NaN angle or centre and a negative radius, with numba checking every array index."""
    environment = {
        **os.environ,
        "NUMBA_BOUNDSCHECK": "1",
        "NUMBA_CACHE_DIR": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    run = subprocess.run([sys.executable, "-c", _BOUNDS_CHECKED], env=environment, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.split()[:3] == ["3", "3", "3"]


@pytest.mark.parametrize("scale", [1e-300, 1e-170, 1e-120, 1e120, 1e170, 1e300])
def test_variance_maps_of_any_scale_give_the_same_intensity_error(scale):
    """Image and map in other flux units, far outside any real one: the errors scale with the image."""
    image, start = _galaxy(), {"x0": 60.0, "y0": 60.0, "sma0": 8.0, "minsma": 7.0, "maxsma": 9.0}

    def fit(factor):
        variance = np.full(image.shape, factor)
        with np.errstate(all="ignore"):
            ring = fit_image(image * np.sqrt(factor), config=IsosterConfig(**start), variance_map=variance)[
                "isophotes"
            ][-1]
        return ring["intens_err"], ring["intens_err_with_geometry"]

    np.testing.assert_allclose(np.array(fit(scale)) / np.sqrt(scale), fit(1.0), rtol=1e-6)


def test_deviations_with_a_zero_variance_do_not_raise():
    """``fit_image`` drops such samples; a direct call gets the answer of the NumPy solve."""
    angles = np.linspace(0.0, 2 * np.pi, 20, endpoint=False)
    variances = np.ones(20)
    variances[4] = 0.0
    with np.errstate(all="ignore"):
        a, b, _, _ = fitting.compute_deviations(angles, 10.0 + np.sin(3 * angles), 10.0, -1.0, 3, variances=variances)
    assert np.isnan(a) and np.isnan(b)
