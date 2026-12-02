"""Variance inflation of the five-term fit against the fraction of the ring that is left.

Used to set ``MAX_VARIANCE_INFLATION`` in ``isoster/numba_kernels.py``: prints, for a ring of 360
samples of which one contiguous arc survives, the largest ``cov[a, a] * normal[a, a]``, the
condition number of the normal matrix, and the error of the normal-equation solution relative to
the SVD solution (numpy.linalg.lstsq) in units of the coefficient's 1-sigma error for unit noise.
"""

import numpy as np

rng = np.random.default_rng(1)
angles = 2 * np.pi * np.arange(360) / 360
for kept_fraction in (1.0, 0.75, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05):
    phi = angles[: int(360 * kept_fraction)]
    design = np.column_stack([np.ones_like(phi), np.sin(phi), np.cos(phi), np.sin(2 * phi), np.cos(2 * phi)])
    values = 100.0 + 3.0 * np.sin(phi) + rng.normal(size=phi.size)
    normal = design.T @ design
    covariance = np.linalg.inv(normal)
    from_normal = covariance @ (design.T @ values)
    from_svd = np.linalg.lstsq(design, values, rcond=None)[0]
    inflation = np.max(np.diagonal(covariance) * np.diagonal(normal))
    error = np.max(np.abs(from_normal - from_svd) / np.sqrt(np.diagonal(covariance)))
    print(
        f"arc kept {kept_fraction:4.2f}: variance inflation {inflation:9.3g}  condition number {np.linalg.cond(normal):9.3g}  "
        f"normal equations vs SVD {error:.1e} sigma"
    )
