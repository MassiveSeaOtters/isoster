# Rough relative costs of the options in isoster 1.8.0 (2026-12-27)

**Rough numbers.** The laptop was in use (load average about 4). They show which options cost
more or less relative to the default fit. They are not a timing of 1.8.0 for the paper, and no
accurate timing of 1.8.0 exists yet.

**Why.** 1.8.0 runs the whole iteration loop of a default ring in one compiled call. Options that
keep the Python loop became relatively more expensive, so the relative costs measured with 1.7.0
no longer describe the package.

**How.** 12 SGA-2020 demonstration galaxies (g, r, z images, inverse variance, mask), fitted from
`sma0 = 10` to 0.45 of the image's shorter side with `astep = 0.1`. One untimed fit first, then the
shortest of three CPU times per fit, with the options taken in turn. Single thread. The same script
ran on 1.7.0 (a frozen copy) and 1.8.0. The table gives the median over the galaxies. A second run
gave medians within 0.02 on 1.8.0, except 0.06 for eccentric-anomaly sampling, 0.07 for in-loop
ISOFIT and 0.04 for the median, and within 0.11 on 1.7.0.
Script and printouts: `outputs/benchmark_relative_costs/` (not in git).

| Time of the fit divided by the default fit (r band) | 1.7.0 | 1.8.0 |
|---|---:|---:|
| Eccentric-anomaly sampling | 1.94 | 7.15 |
| ISOFIT, `isofit_mode='in_loop'` | 2.74 | 10.17 |
| ISOFIT, `isofit_mode='original'` | 0.96 | 2.07 |
| `integrator='median'` | 1.16 | 2.39 |
| Outer regularization with `geometry_convergence=True` | 1.01 | 1.41 |
| `lsb_auto_lock=True`, `debug=True` | 1.14 | 1.61 |
| `use_lazy_gradient=False` | 1.56 | 1.13 |
| `sampling_interpolation='bilinear'` | 0.87 | 0.83 |
| `compute_deviations=False` | 0.67 | 0.74 |
| Variance map | 1.05 | 1.11 |

| Joint multi-band fit divided by separate single-band fits | 1.7.0 | 1.8.0 |
|---|---:|---:|
| g, r, no variance maps | 0.57 | 0.88 |
| g, r, z, no variance maps | 0.43 | 0.71 |
| g, r, variance maps | 0.58 | 0.74 |
| g, r, z, variance maps | 0.44 | 0.62 |

**Reading it.** The options in the first table did not become slower. The default fit became about
four times faster (median 29.6 ms with 1.7.0, 7.4 ms with 1.8.0). A joint fit is still faster than
separate fits, by a smaller margin, because single-band fits gained more. The 1.7.0 column differs
from the archived 1.7.0 ratios (1.64 for eccentric-anomaly sampling and 2.10 for ISOFIT on the
technical chapter's fixtures; 0.59 and 0.45 for the joint fit), because the galaxies and settings
differ.
