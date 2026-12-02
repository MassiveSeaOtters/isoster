"""Three side checks of the harmonic normalization, on Sersic mocks with a planted b4 = 0.02.

1. ``render``: the 2-D model drawn from the fit, compared with the image. The renderer
   applies a harmonic as a radius shift on the true profile, so a harmonic that is too
   large is drawn too large: the cos(4 phi) amplitude of the model over that of the image
   should be 1.
2. ``photutils``: photutils' b4 against the same analytic answer. photutils divides by the
   one-sided gradient, as isoster did up to 1.3.0.
3. ``errors``: the reported geometry errors against the seed-to-seed scatter of the fitted
   geometry on noisy mocks. They still divide by the fit's one-sided gradient.

Usage::

    uv run python benchmarks/harmonic_gradient/cross_checks.py render photutils errors
"""

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import isoster  # noqa: E402
from benchmarks.utils.sersic_model import (  # noqa: E402
    create_sersic_image_with_harmonics,
    integrated_harmonic_truth,
)
from isoster.config import IsosterConfig  # noqa: E402

EPS, PA, SHAPE, EFFECTIVE_RADIUS = 0.3, 0.5, (801, 801), 40.0
CENTER = (SHAPE[1] / 2.0, SHAPE[0] / 2.0)


def make_mock(sersic_index):
    return create_sersic_image_with_harmonics(
        sersic_index, EFFECTIVE_RADIUS, 1000.0, EPS, PA, SHAPE, {(4, "cos"): 0.02}
    )


def make_config(**overrides):
    return IsosterConfig(
        x0=CENTER[0],
        y0=CENTER[1],
        eps=EPS,
        pa=PA,
        sma0=20.0,
        minsma=3.0,
        maxsma=300.0,
        use_eccentric_anomaly=False,
        **overrides,
    )


def ring_values(image, sma, n_samples=720):
    """Image values on the true ellipse, with the polar angle from the major axis."""
    phi = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    radius = sma * (1 - EPS) / np.sqrt(((1 - EPS) * np.cos(phi)) ** 2 + np.sin(phi) ** 2)
    x = CENTER[0] + radius * np.cos(phi + PA)
    y = CENTER[1] + radius * np.sin(phi + PA)
    return phi, map_coordinates(image, [y, x], order=3)


def check_render():
    for sersic_index in (1, 4):
        image, _ = make_mock(sersic_index)
        isophotes = isoster.fit_image(image, config=make_config())["isophotes"]
        with_harmonics = isoster.build_isoster_model(
            SHAPE, isophotes, interp_kind="log_linear", use_eccentric_anomaly=False
        )
        for iso in isophotes:
            for key in ("a3", "b3", "a4", "b4"):
                iso[key] = 0.0
        without = isoster.build_isoster_model(SHAPE, isophotes, interp_kind="log_linear", use_eccentric_anomaly=False)
        print(
            f"\nrender, Sersic n = {sersic_index}: cos(4 phi) amplitude of the model / of the image; median |image - model| / image"
        )
        print("   sma  sma/R_e  amplitude ratio   residual with harmonics   without")
        for sma in (10, 20, 40, 80, 160, 240):
            phi, image_ring = ring_values(image, sma)
            _, model_ring = ring_values(with_harmonics, sma)
            _, plain_ring = ring_values(without, sma)
            amplitude = lambda values: 2 * np.mean(values * np.cos(4 * phi))  # noqa: E731
            print(
                f"{sma:6.0f} {sma / EFFECTIVE_RADIUS:7.2f} {amplitude(model_ring) / amplitude(image_ring):12.4f} "
                f"{np.median(np.abs(image_ring - model_ring) / image_ring):22.5f} "
                f"{np.median(np.abs(image_ring - plain_ring) / image_ring):12.5f}"
            )


def check_photutils():
    import photutils
    from photutils.isophote import Ellipse, EllipseGeometry

    print(f"\nphotutils {photutils.__version__} against isoster {isoster.__version__}: stored b4 / true")
    for sersic_index in (1, 4):
        image, meta = make_mock(sersic_index)
        geometry = EllipseGeometry(x0=CENTER[0], y0=CENTER[1], sma=20.0, eps=EPS, pa=PA)
        photutils_table = Ellipse(image, geometry).fit_image(sma0=20.0, minsma=12.0, maxsma=300.0, step=0.1)
        ours = {round(iso["sma"], 3): iso for iso in isoster.fit_image(image, config=make_config())["isophotes"]}
        print(f"  Sersic n = {sersic_index}\n     sma  sma/R_e   photutils   isoster")
        for row in list(photutils_table)[::3]:
            if row.stop_code != 0 or row.sma * (1 - EPS) < 12 or round(row.sma, 3) not in ours:
                continue
            truth = integrated_harmonic_truth(meta, row.sma, [4])[4]["b_bender"]
            print(
                f"  {row.sma:6.1f} {row.sma / EFFECTIVE_RADIUS:7.2f} {row.b4 / truth:10.4f} "
                f"{ours[round(row.sma, 3)]['b4'] / truth:10.4f}"
            )


def check_errors(n_seeds=100, noise_sigma=20.0):
    print(
        f"\ngeometry errors, Sersic n = 4, noise sigma {noise_sigma} (I_e = 1000), {n_seeds} seeds: "
        "median reported error / standard deviation of the fitted value over seeds;\n"
        "  last column: the fit's one-sided gradient over the true slope (errors divide by the gradient)"
    )
    image, meta = make_mock(4)
    stack = {}
    for seed in range(n_seeds):
        noisy = image + np.random.default_rng(seed).normal(0.0, noise_sigma, image.shape)
        for iso in isoster.fit_image(noisy, config=make_config(debug=True))["isophotes"]:
            if iso["stop_code"] == 0 and iso["sma"] >= 12:
                stack.setdefault(round(iso["sma"], 2), []).append(
                    [iso[k] for k in ("eps", "pa", "x0", "eps_err", "pa_err", "x0_err", "grad")]
                )
    print("     sma  sma/R_e  seeds   eps    pa     x0    one-sided / true gradient")
    for sma in sorted(stack)[::3]:
        values = np.array(stack[sma])
        if len(values) < n_seeds * 0.9 or sma > 130:
            continue
        ratios = [np.median(values[:, 3 + k]) / np.std(values[:, k], ddof=1) for k in range(3)]
        true_gradient = integrated_harmonic_truth(meta, sma, [4])[4]["gradient"]
        print(
            f"  {sma:6.1f} {sma / EFFECTIVE_RADIUS:7.2f} {len(values):6d} {ratios[0]:6.2f} {ratios[1]:6.2f} {ratios[2]:6.2f} "
            f"{np.median(values[:, 6]) / true_gradient:12.3f}"
        )


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    checks = {"render": check_render, "photutils": check_photutils, "errors": check_errors}
    for name in sys.argv[1:] or checks:
        checks[name]()
