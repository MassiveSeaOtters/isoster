"""Check that the explicit pixel weights K reproduce scipy's ring reads, and pick the truncation.

For bilinear and cubic reads, interior and edge-crossing rings: the largest
|K @ image - map_coordinates read| relative to the image rms, and how the
truncation half-width of the cardinal cubic kernel changes sum_p c_p^2 (the
variance factor of the ring mean). Also prints kappa, the 1-D mean squared
kernel weight, and the mean per-sample variance factor ||K_i||^2.
"""

import isoster
import numpy as np
from ring_error_core import KAPPA, Ring, cardinal_cubic, prepare

print("isoster from", isoster.__file__, isoster.__version__)
rng = np.random.default_rng(3)
shape = (201, 201)
img = rng.normal(0, 1, shape)
for order in (1, 3):
    arr = prepare(img, order)
    for label, (x0, y0) in {"interior": (100.3, 99.7), "edge": (20.2, 100.4)}.items():
        for sma in (3.0, 10.0, 40.0):
            for hw in ((4,) if order == 1 else (2, 3, 4, 6)):
                ring = Ring(shape, sma, 0.4, 0.6, x0, y0, order, half_width=hw)
                direct = ring.read(arr, order)
                via_k = ring.K @ img.ravel()
                err = np.max(np.abs(direct - via_k))
                c = np.asarray(ring.K.T @ np.full(ring.x.size, 1.0 / ring.x.size)).ravel()
                print(
                    f"order {order} {label:8s} sma {sma:5.1f} half_width {hw}: n={ring.x.size:4d} "
                    f"max|K.I - read| = {err:.2e}   sum c^2 = {c @ c:.6e}   mean||K_i||^2 = {ring.K.multiply(ring.K).sum() / ring.x.size:.4f}"
                )
print("kappa (mean 1-D sum of squared weights):", {k: round(v, 4) for k, v in KAPPA.items()})
print("cardinal cubic eta(d) at d = 0.5,1,1.5,2,2.5,3,4:", np.round(cardinal_cubic(np.array([0.5, 1, 1.5, 2, 2.5, 3, 4])), 5))
