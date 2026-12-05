"""What a stop-code-3 row reports (C18, 1.6.0: documented, label kept).

Stop code 3 means an iteration of the ring kept fewer than 6 usable samples (or its solve
was singular) and the ring stopped there. If an earlier iteration had become the best
one, the row reports that iteration: finite intensity, its own ndata >= 6 and usable
fraction. The code says how the ring ended, not that the reported iteration was short of
samples. Measured on mocks (outputs/benchmark_prepaper_fixes/u3/e_stop3_quality.log), these
rows are far from the truth, so the code stays a failure code.
"""

import numpy as np
from scipy.special import gammaincinv

from isoster import IsosterConfig
from isoster.fitting import MIN_RING_SAMPLES, fit_isophote
from isoster.sampling import ring_sample_count

SIZE = 201
yy, xx = np.mgrid[:SIZE, :SIZE].astype(float)


def galaxy(seed=0):
    dx, dy = xx - 100.0, yy - 100.0
    radius = np.hypot(dx * np.cos(0.6) + dy * np.sin(0.6), (-dx * np.sin(0.6) + dy * np.cos(0.6)) / 0.6)
    truth = 50.0 * np.exp(-gammaincinv(2.0, 0.5) * (radius / 20.0 - 1.0))
    return truth + np.random.default_rng(seed).normal(0.0, 0.5, truth.shape)


def test_a_ring_that_runs_into_the_mask_reports_its_best_earlier_iteration():
    """Three quadrants masked: the trial ellipse walks off the usable quadrant (review C18)."""
    mask = ~((xx > 100) & (yy > 100))
    ring = fit_isophote(
        galaxy(), mask, 20.0, {"x0": 100.0, "y0": 100.0, "eps": 0.4, "pa": 0.6}, IsosterConfig(debug=True)
    )
    assert ring["stop_code"] == 3
    assert np.isfinite(ring["intens"]) and np.isfinite(ring["intens_err"])
    assert ring["ndata"] >= MIN_RING_SAMPLES  # the reported iteration had enough samples
    assert ring["usable_fraction"] == ring["ndata"] / ring_sample_count(20.0)
    assert ring["a4"] == 0.0 and ring["a4_err"] == 0.0  # harmonics are not measured on code 3


def test_a_ring_short_of_samples_from_the_start_reports_nothing():
    mask = np.ones((SIZE, SIZE), dtype=bool)
    mask[100:103, 118:122] = False  # a few usable pixels on the ring at sma 20
    ring = fit_isophote(
        galaxy(), mask, 20.0, {"x0": 100.0, "y0": 100.0, "eps": 0.0, "pa": 0.0}, IsosterConfig(debug=True)
    )
    assert ring["stop_code"] == 3
    assert np.isnan(ring["intens"]) and ring["ndata"] == 0
