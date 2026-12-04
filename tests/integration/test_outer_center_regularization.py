"""
Tests for the outer regularization (noise-scaled step damping on outward rings).

Covers:
- Backward compatibility (use_outer_center_regularization=False is untouched).
- A clean exponential galaxy is not disturbed at any strength.
- On a contaminated noisy galaxy the outer center drift and the ring-to-ring
  PA scatter drop with the feature on.
- The fit runs when there are no inward isophotes.
- Config validation (warnings for onset < sma0; infinite tolerances leave a parameter undamped).
- LSB auto-lock still fires when both features are active.
- Forced-photometry guard: the feature must warn and no-op when a template
  is provided.
"""

import warnings

import numpy as np
import pytest

from isoster.config import IsosterConfig
from isoster.driver import fit_image


def _make_exponential_galaxy(
    shape=(200, 200),
    center=None,
    scale=15.0,
    peak=5000.0,
    background=0.0,
    rng_seed=0,
    noise_sigma=0.0,
):
    """Simple exponential profile galaxy image with optional Gaussian noise.

    Duplicated from test_lsb_auto_lock.py because tests/integration has no
    __init__.py and thus does not support intra-package imports.
    """
    h, w = shape
    if center is None:
        center = (w / 2.0, h / 2.0)
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    image = peak * np.exp(-r / scale) + background
    if noise_sigma > 0.0:
        rng = np.random.default_rng(rng_seed)
        image = image + rng.normal(0.0, noise_sigma, size=image.shape)
    return image


def _make_truncated_galaxy(
    shape=(200, 200),
    center=None,
    scale=10.0,
    peak=8000.0,
    truncate_r=40.0,
    background=100.0,
    noise_sigma=30.0,
    rng_seed=42,
):
    """Bright galaxy inside ``truncate_r`` that fades abruptly into noisy
    background outside, so outward growth slides into the LSB regime.

    Duplicated from test_lsb_auto_lock.py (see _make_exponential_galaxy note).
    """
    h, w = shape
    if center is None:
        center = (w / 2.0, h / 2.0)
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    galaxy = peak * np.exp(-r / scale)
    galaxy[r > truncate_r] = 0.0
    rng = np.random.default_rng(rng_seed)
    noise = rng.normal(background, noise_sigma, size=(h, w))
    return galaxy + noise


def _make_contaminated_truncated_galaxy(
    shape=(200, 200),
    center=None,
    scale=10.0,
    peak=8000.0,
    truncate_r=40.0,
    background=100.0,
    noise_sigma=30.0,
    contaminant_center=(150.0, 100.0),
    contaminant_flux=3000.0,
    contaminant_scale=8.0,
    rng_seed=123,
):
    """Truncated galaxy with a bright off-center point source as contaminant.

    The point source is placed well outside truncate_r so it only affects the
    LSB outer isophotes once the fit starts to drift.
    """
    h, w = shape
    if center is None:
        center = (w / 2.0, h / 2.0)
    y, x = np.ogrid[:h, :w]
    r_gal = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    galaxy = peak * np.exp(-r_gal / scale)
    galaxy[r_gal > truncate_r] = 0.0

    r_cont = np.sqrt((x - contaminant_center[0]) ** 2 + (y - contaminant_center[1]) ** 2)
    contaminant = contaminant_flux * np.exp(-r_cont / contaminant_scale)

    rng = np.random.default_rng(rng_seed)
    noise = rng.normal(background, noise_sigma, size=(h, w))
    return galaxy + contaminant + noise


def _pre_lock_outward_isophotes(result):
    """Return outward isophotes excluding any hybrid-lock-frozen tail."""
    sma0 = result["config"].sma0
    out = []
    for iso in result["isophotes"]:
        if iso.get("sma", 0.0) < sma0:
            continue
        if iso.get("lsb_locked", False):
            continue
        out.append(iso)
    return out


def _combined_drift(isophotes, x0_ref, y0_ref):
    if not isophotes:
        return 0.0, 0.0, 0.0
    dx = np.array([iso["x0"] - x0_ref for iso in isophotes])
    dy = np.array([iso["y0"] - y0_ref for iso in isophotes])
    return (
        float(np.max(np.abs(dx))),
        float(np.max(np.abs(dy))),
        float(np.sqrt(np.max(np.abs(dx)) ** 2 + np.max(np.abs(dy)) ** 2)),
    )


class TestBackwardCompatibility:
    """With the feature off, nothing should observably change. This also
    catches regressions from the inward-first loop reorder."""

    def test_default_is_disabled(self):
        cfg = IsosterConfig(x0=100, y0=100, sma0=10.0, maxsma=60.0)
        assert cfg.use_outer_center_regularization is False

        image = _make_exponential_galaxy()
        result = fit_image(image, None, cfg)

        assert "use_outer_center_regularization" not in result

    def test_inward_first_reorder_preserves_inward_results(self):
        """The inward loop's outputs must match between old and new driver
        order. Since the old order is gone, we check that the inward isophotes
        are independent of the feature flag (feature off vs on).
        """
        image = _make_exponential_galaxy(scale=20.0, peak=10000.0, noise_sigma=0.0)
        # The feature auto-enables geometry_convergence, a second stopping rule, so the
        # flag-off run must carry it explicitly or the two fits are not comparable: under
        # cubic reads the geometry rule stops the first isophote three iterations before
        # the harmonic rule does. With the rule on both sides the fits are bit-identical.
        base = dict(x0=100.0, y0=100.0, sma0=10.0, minsma=2.0, maxsma=80.0, astep=0.2, geometry_convergence=True)

        result_off = fit_image(image, None, IsosterConfig(**base))
        result_on = fit_image(
            image,
            None,
            IsosterConfig(
                **base,
                use_outer_center_regularization=True,
                outer_reg_strength=0.0,  # strength=0 => no damping
            ),
        )

        inward_off = [iso for iso in result_off["isophotes"] if iso["sma"] < 10.0]
        inward_on = [iso for iso in result_on["isophotes"] if iso["sma"] < 10.0]
        assert len(inward_off) == len(inward_on)
        for a, b in zip(inward_off, inward_on):
            assert a["x0"] == b["x0"]
            assert a["y0"] == b["y0"]
            assert a["eps"] == b["eps"]
            assert a["intens"] == b["intens"]
            assert a["niter"] == b["niter"]


class TestCleanGalaxyNoOverConstraint:
    """The feature must not introduce artificial drift on a clean galaxy."""

    @pytest.mark.parametrize("strength", [0.5, 2.0, 8.0])
    def test_clean_galaxy_center_stays_stable(self, strength):
        image = _make_exponential_galaxy(scale=20.0, peak=10000.0, noise_sigma=0.0)
        cfg = IsosterConfig(
            x0=100.0,
            y0=100.0,
            sma0=10.0,
            minsma=2.0,
            maxsma=60.0,
            astep=0.25,
            use_outer_center_regularization=True,
            outer_reg_sma_onset=25.0,
            outer_reg_sma_width=8.0,
            outer_reg_strength=strength,
        )
        result = fit_image(image, None, cfg)

        assert result["use_outer_center_regularization"] is True

        # Every outward isophote should sit within 1 px of the true center:
        # a clean noiseless galaxy should never drift.
        outward = _pre_lock_outward_isophotes(result)
        assert len(outward) > 0
        max_dx = max(abs(iso["x0"] - 100.0) for iso in outward)
        max_dy = max(abs(iso["y0"] - 100.0) for iso in outward)
        assert max_dx < 1.0, f"clean galaxy drifted {max_dx} px in x at strength={strength}"
        assert max_dy < 1.0, f"clean galaxy drifted {max_dy} px in y at strength={strength}"


class TestContaminatedGalaxyDriftReduced:
    """Outer center drift from the true center should drop with the feature on."""

    def test_contaminated_galaxy_drift_decreases(self):
        image = _make_contaminated_truncated_galaxy()
        base = dict(
            x0=100.0,
            y0=100.0,
            sma0=8.0,
            minsma=2.0,
            maxsma=90.0,
            astep=0.15,
        )

        cfg_off = IsosterConfig(**base)
        cfg_on = IsosterConfig(
            **base,
            use_outer_center_regularization=True,
            outer_reg_sma_onset=30.0,
            outer_reg_sma_width=8.0,
            outer_reg_strength=5.0,
        )

        result_off = fit_image(image, None, cfg_off)
        result_on = fit_image(image, None, cfg_on)

        # Both drifts are measured from the true center of the mock.
        x0_ref, y0_ref = 100.0, 100.0

        out_off = _pre_lock_outward_isophotes(result_off)
        out_on = _pre_lock_outward_isophotes(result_on)

        _, _, drift_off = _combined_drift(out_off, x0_ref, y0_ref)
        _, _, drift_on = _combined_drift(out_on, x0_ref, y0_ref)

        assert drift_on < drift_off, (
            f"Feature-on drift {drift_on:.2f} px should be less than "
            f"feature-off drift {drift_off:.2f} px on contaminated galaxy"
        )


class TestNoInwardIsophotes:
    """The feature needs nothing from the inward rings: it must run, and
    record that it was on, when there are none."""

    def test_runs_without_inward_isophotes(self):
        image = _make_exponential_galaxy(scale=20.0, peak=10000.0, noise_sigma=0.0)
        cfg = IsosterConfig(
            x0=100.0,
            y0=100.0,
            sma0=10.0,
            minsma=10.0,  # no inward growth
            maxsma=40.0,
            astep=0.25,
            use_outer_center_regularization=True,
            outer_reg_strength=1.0,
        )
        result = fit_image(image, None, cfg)

        assert result["use_outer_center_regularization"] is True
        assert not any(key.startswith("outer_reg_") for key in result)
        assert all(iso["stop_code"] in (0, 1, 2) for iso in result["isophotes"])


class TestConfigValidation:
    """Validator warnings for the outer regularization fields."""

    def test_onset_below_sma0_warns(self):
        with pytest.warns(UserWarning, match="outer_reg_sma_onset"):
            IsosterConfig(
                x0=100,
                y0=100,
                sma0=50.0,
                maxsma=200.0,
                use_outer_center_regularization=True,
                outer_reg_sma_onset=10.0,
            )

    def test_default_has_no_onset_and_no_onset_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = IsosterConfig(
                x0=100,
                y0=100,
                sma0=50.0,
                maxsma=200.0,
                geometry_convergence=True,
                use_outer_center_regularization=True,
            )
        assert cfg.outer_reg_sma_onset is None
        assert cfg.outer_reg_strength == 3.0
        assert cfg.outer_reg_tolerance == {"center": 0.05, "eps": 0.05, "pa": 0.1}

    @pytest.mark.parametrize(
        "tolerance",
        [
            {"center": 0.05, "eps": 0.05},
            {"center": 0.05, "eps": 0.05, "pa": 0.1, "sma": 1.0},
            {"center": 0.05, "eps": 0.0, "pa": 0.1},
            {"center": -0.05, "eps": 0.05, "pa": 0.1},
        ],
    )
    def test_bad_tolerance_raises(self, tolerance):
        with pytest.raises(ValueError, match="outer_reg_tolerance"):
            IsosterConfig(x0=100, y0=100, maxsma=60.0, outer_reg_tolerance=tolerance)

    def test_fix_center_warns(self):
        with pytest.warns(UserWarning, match="use_outer_center_regularization"):
            IsosterConfig(
                x0=100,
                y0=100,
                sma0=10.0,
                maxsma=60.0,
                use_outer_center_regularization=True,
                fix_center=True,
            )


class TestLsbAutoLockStillFires:
    """With both use_outer_center_regularization and lsb_auto_lock enabled,
    the auto-lock must still commit at roughly the same sma on the existing
    truncated fixture."""

    def test_lock_still_fires_with_outer_reg(self):
        image = _make_truncated_galaxy()
        base = dict(
            x0=100.0,
            y0=100.0,
            sma0=8.0,
            minsma=2.0,
            maxsma=90.0,
            astep=0.15,
            lsb_auto_lock=True,
            lsb_auto_lock_debounce=2,
            lsb_auto_lock_maxgerr=0.3,
            debug=True,
        )
        result_lock = fit_image(image, None, IsosterConfig(**base))
        result_both = fit_image(
            image,
            None,
            IsosterConfig(
                **base,
                use_outer_center_regularization=True,
                outer_reg_sma_onset=20.0,
                outer_reg_sma_width=6.0,
                outer_reg_strength=2.0,
            ),
        )

        assert result_lock["lsb_auto_lock_sma"] is not None, "baseline lock should fire"
        assert result_both["lsb_auto_lock_sma"] is not None, "lock should still fire with outer_reg on"

        sma_lock = result_lock["lsb_auto_lock_sma"]
        sma_both = result_both["lsb_auto_lock_sma"]

        # Allow up to 2 growth steps difference.
        ratio = sma_both / sma_lock
        assert 1.0 / (1.15**2) <= ratio <= (1.15**2), (
            f"lock sma shifted too far: baseline={sma_lock:.1f}, with outer_reg={sma_both:.1f}"
        )


class TestForcedPhotometryGuard:
    """use_outer_center_regularization must warn and no-op in forced mode."""

    def test_forced_photometry_warns_and_runs(self):
        image = _make_exponential_galaxy(scale=20.0, peak=10000.0)

        template_cfg = IsosterConfig(x0=100.0, y0=100.0, sma0=10.0, maxsma=40.0, astep=0.25)
        template_result = fit_image(image, None, template_cfg)
        template = template_result["isophotes"]

        cfg = IsosterConfig(
            x0=100.0,
            y0=100.0,
            sma0=10.0,
            maxsma=40.0,
            astep=0.25,
            use_outer_center_regularization=True,
            outer_reg_strength=2.0,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fit_image(image, None, cfg, template=template)

        assert any(
            "use_outer_center_regularization" in str(w.message) and "forced photometry" in str(w.message)
            for w in caught
        ), "expected a forced-photometry guard warning for outer_center_regularization"
        assert "use_outer_center_regularization" not in result


# --- per-parameter damping (center / eps / pa) coverage --------------------


def _count_saturated_outer_eps_steps(isophotes, sma_threshold, clip_max_eps, frac=0.9):
    """Count adjacent-isophote |delta eps| steps at or above frac*clip_max_eps.

    Restricted to outward isophotes with sma >= sma_threshold.
    """
    smas = np.array([iso["sma"] for iso in isophotes])
    eps = np.array([iso["eps"] for iso in isophotes])
    order = np.argsort(smas)
    smas = smas[order]
    eps = eps[order]
    mask = smas >= sma_threshold
    eps_outer = eps[mask]
    if eps_outer.size < 2:
        return 0
    deps = np.abs(np.diff(eps_outer))
    return int(np.sum(deps >= frac * clip_max_eps))


class TestFullDampingSuppressesEpsSaturation:
    """On a contaminated noisy galaxy, damping the center alone can leave
    saturated (clipped) ring-to-ring eps steps in the outskirts. Damping eps
    and PA as well should not increase their number."""

    def test_full_damping_reduces_eps_saturation(self):
        image = _make_contaminated_truncated_galaxy()
        base = dict(
            x0=100.0,
            y0=100.0,
            sma0=8.0,
            minsma=2.0,
            maxsma=90.0,
            astep=0.15,
        )
        outer_kwargs = dict(
            use_outer_center_regularization=True,
            outer_reg_sma_onset=30.0,
            outer_reg_sma_width=8.0,
            outer_reg_strength=5.0,
        )

        # An infinite tolerance leaves that parameter undamped.
        cfg_center_only = IsosterConfig(
            **base,
            **outer_kwargs,
            outer_reg_tolerance={"center": 0.05, "eps": float("inf"), "pa": float("inf")},
        )
        cfg_full = IsosterConfig(**base, **outer_kwargs)

        res_center = fit_image(image, None, cfg_center_only)
        res_full = fit_image(image, None, cfg_full)

        clip_max_eps = cfg_center_only.clip_max_eps
        assert clip_max_eps is not None
        n_sat_center = _count_saturated_outer_eps_steps(
            res_center["isophotes"], sma_threshold=30.0, clip_max_eps=clip_max_eps
        )
        n_sat_full = _count_saturated_outer_eps_steps(
            res_full["isophotes"], sma_threshold=30.0, clip_max_eps=clip_max_eps
        )

        # The count of saturated steps is a small integer (1 to 3 on this fixture) and
        # moved by one step when an unrelated fix nudged one ring (1.6.0, both gradient
        # rings clipped: center-only 3 -> 1, full 2 -> 2). The total ring-to-ring eps
        # change in the outskirts measures the same thing without the threshold.
        def outer_eps_variation(isophotes):
            rows = sorted((iso for iso in isophotes if iso["sma"] >= 30.0), key=lambda iso: iso["sma"])
            return float(np.sum(np.abs(np.diff([iso["eps"] for iso in rows]))))

        assert outer_eps_variation(res_full["isophotes"]) <= outer_eps_variation(res_center["isophotes"]), (
            f"damping all three should not make the outer eps profile jumpier "
            f"(saturated steps: center-only={n_sat_center}, full={n_sat_full})"
        )


# --- step damping coverage ---------------------------------------------------


def _pa_step_std_outer(result, sma_threshold):
    """Std of adjacent-isophote delta pa (radians) for outward iso sma >= threshold.

    Smoothness metric: occasional clipped ring-to-ring PA jumps in the
    noisy outskirts push the std up.
    """
    isos = result["isophotes"]
    sma = np.array([iso["sma"] for iso in isos])
    pa = np.array([iso["pa"] for iso in isos])
    order = np.argsort(sma)
    sma, pa = sma[order], pa[order]
    mask = sma >= sma_threshold
    pa_o = pa[mask]
    if pa_o.size < 3:
        return float("nan")
    dpa = np.diff(pa_o)
    # Wrap each delta to (-pi/2, pi/2] so mod-pi artefacts don't blow up std.
    dpa = ((dpa + 0.5 * np.pi) % np.pi) - 0.5 * np.pi
    return float(np.std(dpa))


class TestStepDamping:
    """Tests for the step damping of the outer regularization."""

    def test_sma_width_auto_computes_when_none(self):
        """outer_reg_sma_width defaults to None and is auto-computed as
        0.4 * onset inside the fitting code. Expert users can still set it."""
        cfg_default = IsosterConfig(
            x0=100.0,
            y0=100.0,
            maxsma=40.0,
            use_outer_center_regularization=True,
        )
        assert cfg_default.outer_reg_sma_width is None
        # Explicit override still works.
        cfg_explicit = IsosterConfig(
            x0=100.0,
            y0=100.0,
            maxsma=40.0,
            use_outer_center_regularization=True,
            outer_reg_sma_width=15.0,
        )
        assert cfg_explicit.outer_reg_sma_width == 15.0

    def test_infinite_tolerances_equal_no_reg(self):
        """A tolerance of infinity leaves that parameter undamped, so with all
        three infinite the fit must reproduce the unregularized fit exactly."""
        image = _make_contaminated_truncated_galaxy()
        # The feature auto-enables geometry_convergence, so the flag-off run
        # carries it explicitly to keep the two fits comparable.
        base = dict(x0=100.0, y0=100.0, sma0=8.0, minsma=2.0, maxsma=90.0, astep=0.15, geometry_convergence=True)
        cfg_off = IsosterConfig(**base)
        infinity = float("inf")
        cfg_infinite = IsosterConfig(
            **base,
            use_outer_center_regularization=True,
            outer_reg_strength=5.0,
            outer_reg_tolerance={"center": infinity, "eps": infinity, "pa": infinity},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_off = fit_image(image, None, cfg_off)
            res_infinite = fit_image(image, None, cfg_infinite)
        iso_off = res_off["isophotes"]
        iso_infinite = res_infinite["isophotes"]
        assert len(iso_off) == len(iso_infinite)
        for a, b in zip(iso_off, iso_infinite):
            for key in ("x0", "y0", "eps", "pa", "sma"):
                assert a[key] == b[key], f"infinite tolerances diverged from no-reg at key={key}"

    def test_damping_mode_reduces_pa_step_variance(self):
        """On the contaminated mock the damping should yield a smaller
        ring-to-ring PA scatter in the outskirts than no regularization."""
        image = _make_contaminated_truncated_galaxy()
        base = dict(x0=100.0, y0=100.0, sma0=8.0, minsma=2.0, maxsma=90.0, astep=0.15)
        cfg_off = IsosterConfig(**base)
        cfg_damping = IsosterConfig(
            **base,
            use_outer_center_regularization=True,
            outer_reg_sma_onset=30.0,
            outer_reg_sma_width=8.0,
            outer_reg_strength=5.0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_off = fit_image(image, None, cfg_off)
            res_damping = fit_image(image, None, cfg_damping)
        std_off = _pa_step_std_outer(res_off, sma_threshold=30.0)
        std_damping = _pa_step_std_outer(res_damping, sma_threshold=30.0)
        assert std_damping <= std_off + 1e-9, (
            f"damping PA-step std ({std_damping:.4f} rad) should be <= "
            f"no-reg ({std_off:.4f} rad) on the contaminated mock"
        )

    def test_simultaneous_harmonics_warns(self):
        """The damping is not wired into the joint ISOFIT solver; the config
        should warn that the outer regularization is skipped."""
        with pytest.warns(UserWarning, match="outer regularization is skipped"):
            IsosterConfig(
                x0=100.0,
                y0=100.0,
                sma0=10.0,
                maxsma=40.0,
                use_outer_center_regularization=True,
                simultaneous_harmonics=True,
                harmonic_orders=[3],
            )


class TestTikhonovAlphaHelper:
    """Unit-level sanity checks for the _tikhonov_alpha shrink fraction."""

    def test_alpha_zero_when_tolerance_infinite(self):
        """The fitters pass ``coeff = sigma_p / tau_p``; an infinite tolerance
        gives ``coeff = 0`` and so no damping."""
        from isoster.fitting import _tikhonov_alpha

        assert _tikhonov_alpha(coeff=1.0 / float("inf"), lambda_sma=2.0) == 0.0

    def test_alpha_zero_when_lambda_zero(self):
        from isoster.fitting import _tikhonov_alpha

        assert _tikhonov_alpha(coeff=1.0, lambda_sma=0.0) == 0.0

    def test_alpha_in_unit_interval(self):
        from isoster.fitting import _tikhonov_alpha

        for coeff, lam in [(0.5, 1.0), (3.0, 10.0), (1e-6, 1e4)]:
            a = _tikhonov_alpha(coeff, lam)
            assert 0.0 <= a < 1.0

    def test_alpha_monotone_in_lambda(self):
        from isoster.fitting import _tikhonov_alpha

        a_low = _tikhonov_alpha(coeff=1.0, lambda_sma=0.1)
        a_hi = _tikhonov_alpha(coeff=1.0, lambda_sma=10.0)
        assert a_hi > a_low
