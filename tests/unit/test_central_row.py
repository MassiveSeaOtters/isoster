"""The sma = 0 row and the default centre (1.6.0, decision 5).

The central pixel is read at the centre of the innermost fitted ring (with ``fix_center``
at the given centre), and the default centre is the middle of the pixel grid,
((w - 1) / 2, (h - 1) / 2), in single-band and multi-band.
"""

import numpy as np
import pytest

from isoster import IsosterConfig, fit_image
from isoster.multiband import IsosterConfigMB, fit_image_multiband

TRUE_X0, TRUE_Y0 = 62.0, 55.0


def offset_galaxy(shape=(121, 131), seed=3):
    """Round exponential galaxy centred on an integer pixel, away from the image middle."""
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(float)
    radius = np.hypot(xx - TRUE_X0, yy - TRUE_Y0)
    image = 1000.0 * np.exp(-radius / 8.0)
    # A distinct value on the true central pixel: equal to it only if that pixel is read.
    image[int(TRUE_Y0), int(TRUE_X0)] = 5000.0
    return image + np.random.default_rng(seed).normal(0.0, 0.5, shape)


def central_row(result):
    rows = [iso for iso in result["isophotes"] if iso["sma"] == 0.0]
    assert len(rows) == 1
    return rows[0]


def test_central_pixel_is_read_at_the_fitted_centre():
    """A start 3 px off: the sma = 0 row used to read the pixel under the start."""
    image = offset_galaxy()
    config = IsosterConfig(x0=TRUE_X0 + 3.0, y0=TRUE_Y0 - 2.0, sma0=10.0, minsma=0.0, maxsma=30.0)
    result = fit_image(image, None, config)
    row = central_row(result)
    innermost = min((iso for iso in result["isophotes"] if iso["sma"] > 0), key=lambda iso: iso["sma"])
    assert row["x0"] == innermost["x0"] and row["y0"] == innermost["y0"]
    assert abs(row["x0"] - TRUE_X0) < 0.5 and abs(row["y0"] - TRUE_Y0) < 0.5
    assert row["intens"] == pytest.approx(image[int(TRUE_Y0), int(TRUE_X0)])


def test_fixed_centre_keeps_the_given_centre():
    image = offset_galaxy()
    start = (TRUE_X0 + 3.0, TRUE_Y0 - 2.0)
    config = IsosterConfig(x0=start[0], y0=start[1], sma0=10.0, minsma=0.0, maxsma=30.0, fix_center=True)
    row = central_row(fit_image(image, None, config))
    assert (row["x0"], row["y0"]) == start
    assert row["intens"] == pytest.approx(image[int(start[1]), int(start[0])])


@pytest.mark.parametrize("shape", [(64, 64), (65, 81), (100, 51)])
def test_default_centre_is_the_middle_of_the_pixel_grid(shape):
    """A galaxy centred on the grid middle is fitted from the default start without a shift."""
    height, width = shape
    x_middle, y_middle = (width - 1) / 2.0, (height - 1) / 2.0
    yy, xx = np.mgrid[:height, :width].astype(float)
    image = 1000.0 * np.exp(-np.hypot(xx - x_middle, yy - y_middle) / 6.0)
    config = IsosterConfig(sma0=8.0, minsma=0.0, maxsma=15.0, fix_center=True)
    result = fit_image(image, None, config)
    first = next(iso for iso in result["isophotes"] if iso["sma"] > 0)
    assert (first["x0"], first["y0"]) == (x_middle, y_middle)
    assert central_row(result)["x0"] == x_middle


def test_multiband_central_pixel_and_default_centre():
    image = offset_galaxy()
    images = [image, 0.5 * image]
    config = IsosterConfigMB(
        bands=["g", "r"], reference_band="g", x0=TRUE_X0 + 3.0, y0=TRUE_Y0 - 2.0, sma0=10.0, minsma=0.0, maxsma=30.0
    )
    result = fit_image_multiband(images, None, config)
    row = central_row(result)
    innermost = min((iso for iso in result["isophotes"] if iso["sma"] > 0), key=lambda iso: iso["sma"])
    assert row["x0"] == innermost["x0"] and row["y0"] == innermost["y0"]
    assert row["intens_g"] == pytest.approx(image[int(TRUE_Y0), int(TRUE_X0)])

    fixed = IsosterConfigMB(bands=["g", "r"], reference_band="g", sma0=10.0, minsma=0.0, maxsma=20.0, fix_center=True)
    first = next(iso for iso in fit_image_multiband(images, None, fixed)["isophotes"] if iso["sma"] > 0)
    assert (first["x0"], first["y0"]) == ((image.shape[1] - 1) / 2.0, (image.shape[0] - 1) / 2.0)
