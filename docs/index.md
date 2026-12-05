# ISOSTER

**ISOphote on STERoid**: fast elliptical isophote fitting for galaxy images.

ISOSTER measures how the light of a galaxy is distributed by fitting a sequence of
ellipses of growing size to its image. Each ellipse (an *isophote*) gives the mean
intensity, the centre, the ellipticity and the position angle at that radius, plus the
higher-order harmonics that describe boxy or disky departures from a pure ellipse. From
these come the surface-brightness profile, the curve of growth, and a two-dimensional
model of the galaxy.

It follows the Jedrzejewski (1987) method used by `photutils.isophote`, but reads each
ellipse from the image in one vectorized step. On a sweep of synthetic Sérsic galaxies
it runs a median of 40 times faster than `photutils.isophote` (interquartile range 30
to 50 times, slowest case 13 times; 237 of 243 configurations, the 6 that photutils
could not fit are excluded; measured with isoster 1.1.0 on 2026-10-11, to be
re-measured on 1.6.0). It is not a drop-in replacement: sampling, convergence
handling, defaults and the output format differ on purpose.

```python
import isoster
from isoster.config import IsosterConfig
from astropy.io import fits

image = fits.getdata("galaxy.fits")
results = isoster.fit_image(image, config=IsosterConfig(sma0=10.0, maxsma=100.0))
model = isoster.build_isoster_model(image.shape, results["isophotes"])
```

## Start here

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} User guide
:link: 01-user-guide
:link-type: doc

Fit an image, read the results, save them, build a model and draw the quality-check
figure. Includes the stop-code table.
:::

:::{grid-item-card} Configuration reference
:link: 02-configuration-reference
:link-type: doc

Every parameter of `IsosterConfig`, with units, defaults and when to change them.
:::

:::{grid-item-card} Which settings for my galaxy?
:link: reference/configuration-decision-tree
:link-type: doc

Decision trees by data type, galaxy shape, depth and workflow, ending in ready-to-copy
configurations.
:::

:::{grid-item-card} The fit in pictures
:link: reference/algorithm-walkthrough
:link-type: doc

Flowcharts of what one call to `fit_image` does, from the first ellipse to the last.
:::
::::

## How it works

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Algorithm notes
:link: 03-algorithm
:link-type: doc

How ellipses are sampled, how the geometry is updated, when a fit is declared
converged, and how harmonics and their errors are measured.
:::

:::{grid-item-card} Architecture
:link: 04-architecture
:link-type: doc

The modules, the interfaces between them, the result format, and the design decisions
behind them. This is the project's specification.
:::

:::{grid-item-card} Technical chapter
:link: technical/1.0-overview
:link-type: doc

A twelve-page, equation-level account of the method, the reasons for its speed, and
each feature. Every timing in it is checked against an archived measurement before the
site is published.
:::

:::{grid-item-card} Why it is fast
:link: technical/1.3-why-fast
:link-type: doc

The four choices that account for the speed difference from `photutils.isophote`.
:::
::::

## Features

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Elongated galaxies and higher harmonics
:link: technical/1.4.1-eccentric-anomaly-isofit
:link-type: doc

Sampling in eccentric anomaly for flattened galaxies, and fitting higher-order
harmonics together with the geometry.
:::

:::{grid-item-card} Using a variance map
:link: technical/1.4.2-variance-aware-fitting
:link-type: doc

Weighted fits and error bars that come from the pixel noise when a variance map is
supplied.
:::

:::{grid-item-card} Faint outskirts
:link: 07-lsb-features
:link-type: doc

Keeping the geometry stable where the galaxy fades into the noise: the automatic
geometry lock and the outer regularization
([full reference](08-outer-regularization.md)).
:::

:::{grid-item-card} Several bands at once
:link: 10-multiband
:link-type: doc

One shared geometry fitted to all bands together, or one band's geometry applied to
the others (forced photometry).
:::

:::{grid-item-card} Quality-check figures
:link: 06-qa-functions
:link-type: doc

The plotting functions that show image, model, residual and profiles on one page.
:::

:::{grid-item-card} Large samples
:link: technical/1.4.4-batch-robustness
:link-type: doc

Safeguards for unattended runs on many galaxies: a retry when the first ellipse
fails, limits on how far the geometry may move per step, and a noise floor for
convergence.
:::
::::

## Validation and limits

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Testing and benchmarks
:link: 05-testing
:link-type: doc

How the code is tested and how benchmark numbers are produced and archived.
:::

:::{grid-item-card} Benchmark campaigns
:link: 09-exhausted-benchmark
:link-type: doc

The framework that runs many settings of ISOSTER, photutils and AutoProf on the same
galaxies and scores them.
:::

:::{grid-item-card} Comparison with other tools
:link: technical/1.5-comparison
:link-type: doc

What matches `photutils.isophote`, AutoProf and IRAF `Isofit`, and what does not.
:::

:::{grid-item-card} Limitations and roadmap
:link: technical/1.6-limitations-roadmap
:link-type: doc

What ISOSTER does not do well yet, and what is planned.
:::
::::

## For contributors

The [specification entry point](SPEC.md) says which document is authoritative for each
topic and records the standard this site follows.

These live in a source checkout only; they are not pages of this site.

- `docs/agent/`: working notes of the coding agents (to-do list, lessons, journal). Not
  tracked in git.
- `docs/specs/`: designs for agreed work that is not implemented yet. Tracked.
- `docs/archive/`: retired dated reports. Tracked.
- `docs/publication/`: material for the paper. Tracked.

Maintenance rules:

- Public pages use numbered file names (`NN-name.md`) and are built into this site by
  Sphinx with MyST Markdown and the note-style Furo profile
  (`docs/html_documentation_guide.md`; configuration in `docs/conf.py`).
- A new public page must be added to one of the tables of contents at the end of
  `docs/index.md`; the build fails on a page that is in none of them. Add a card above
  if readers should find it from the home page.
- Update links in `README.md`, `docs/index.md` and `CLAUDE.md` when files move.

```{toctree}
:caption: Guides
:maxdepth: 1
:hidden:

Specification <SPEC>
User guide <01-user-guide>
Configuration <02-configuration-reference>
Algorithm <03-algorithm>
Architecture <04-architecture>
Testing <05-testing>
QA functions <06-qa-functions>
LSB features <07-lsb-features>
Outer regularization <08-outer-regularization>
Exhausted benchmark <09-exhausted-benchmark>
Multi-band <10-multiband>
```

```{toctree}
:caption: Technical chapter
:maxdepth: 1
:hidden:

technical/1.0-overview
technical/1.1-algorithmic-foundation
technical/1.2-implementation-overview
technical/1.3-why-fast
technical/1.4.1-eccentric-anomaly-isofit
technical/1.4.2-variance-aware-fitting
technical/1.4.3-lsb-outskirts
technical/1.4.4-batch-robustness
technical/1.4.5-multiband
technical/1.4.6-diagnostics-qa
technical/1.5-comparison
technical/1.6-limitations-roadmap
```

```{toctree}
:caption: Visual references
:maxdepth: 1
:hidden:

reference/algorithm-walkthrough
reference/configuration-decision-tree
```
