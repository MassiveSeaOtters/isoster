# CLAUDE.md

This file provides guidance to coding agents when working with code in this repository.

## Project Overview

ISOSTER (ISOphote on STERoid) is an accelerated Python library for elliptical isophote fitting in galaxy images. It runs tens of times faster than `photutils.isophote` (median 58x over the 237 of 243 synthetic Sersic configurations photutils could fit; median of 5 timings per case after a warm-up, archived in `benchmarks/performance/reference_speedup.json`; measured with isoster 1.7.0 on 2026-12-05). The whole iteration loop of a default ring fit (read, clipping, harmonic solve, geometry step) runs as one compiled Numba call since 1.8.0, single-band and multi-band; scipy's `map_coordinates` is the reference read.

## Non-negotiable Rules for developing

- Always create a new branch for new features and new development. Do not merge back into the main branch unless I approve it.
- Use clear, plain English in progress updates, plans, and final summaries. Assume the reader has an astrophysics background, not a professional software-engineering or project-management background. Avoid jargon when a plain phrase works; for example, say "run a realistic test that writes output" instead of "write-mode smoke refresh", "copy one galaxy's campaign folder and test there so the original data is not changed" instead of "on a copied single-galaxy campaign tree", and "find/list the matching galaxy folders" instead of "enumerate galaxies". If a technical term is needed, define it the first time.
- It is essential to provide informative and concise docstrings and inline comments.
- Warn the users when the context window has <30% left. Remind the users to save the conversation and start fresh. Also propose ways to compact the conversation and save the current progress in files.
- Keep record of development progress, important lessons, and critical decisions in markdown files in `docs/agent/journal/`.
- Keep `docs/04-architecture.md` updated for architecture and interface changes.
- Keep active execution checklist and end-of-phase review in `docs/agent/todo.md`.
- Use lowercase kebab-case for markdown file names (for example, `stop-codes.md`).
- Generated artifacts must be written under `outputs/` and not mixed into source folders.
- **Folder-name shorthand**: `benchmark_xxx` always means `benchmarks/xxx/`, `example_xxx` always means `examples/xxx/`, `test_xxx` always means `tests/xxx/`. Never create a sibling `benchmark_xxx/` at repo root — drop straight under the corresponding parent. Generated artifacts go under `outputs/benchmark_xxx/` etc., which stays gitignored.
- Use `uv` as the default tool for dependency management and environment execution.
- **Documentation site**: for science and technical HTML documentation, use note-style as defined in `docs/html_documentation_guide.md`. Its implementation here is Sphinx, MyST Markdown, and customized Furo (`docs/conf.py`). The adopted guide version and the project-specific decisions are recorded in `docs/SPEC.md`. Preserve source provenance, page file names, and working links; a new public page must be listed in a table of contents in `docs/index.md`. Gate every documentation commit with `uv run sphinx-build -E -W --keep-going -b html docs _build/html`.
- **Normalize harmonics exactly once, and know which path you are on.** The two
  code paths normalize at *different* points, so a second normalization is easy to
  add by accident and hard to see in a figure.
  - **Single-band**: `compute_deviations` divides by `sma * abs(gradient)` **before
    storing**, so `results['a4']` is already Bender-normalized. `plot_qa_summary*`
    plots it as-is and must **not** call `_normalize_harmonic_for_plot`. Since 1.4.0
    that gradient is the centred one from `compute_harmonic_gradient` (debug column
    `grad_harmonic`), measured once on the reported ellipse; the fit's one-sided
    `grad` no longer normalizes anything. To turn a stored `a_n` back into a raw
    amplitude multiply by `sma * abs(grad_harmonic)`, never by `grad`. Since 1.5.0
    multi-band does the same per band: `compute_harmonic_gradient_mb`, debug column
    `grad_harmonic_<b>`; the pooled one-sided `grad` and the per-band `grad_<b>` of a
    free fit normalize nothing.
  - **Multi-band `independent`** (default): per-band fits stored already
    normalized, exactly like single-band. Not touched at plot time.
  - **Multi-band `shared`**: stored **raw** and *band-distinct* — one shared
    dimensionless shape reconstructed into each band's raw units via `-sma*grad_b`.
    The invariant is that every band normalizes back to the same value.
  - **Multi-band `simultaneous_*`**: stored **raw**: one shared intensity residual
    fitted in each band's noise units (1.7.0, `band_noise_normalization`), stored as
    that amplitude times each band's noise scale `s_b`, so band-distinct; identical
    across bands only with the switch off. Still a shared residual, not a shared
    shape. Do not describe these two as the same thing.
  - Multi-band pooled `grad`, `grad_error` and `rms` are dimensionless since 1.7.0
    (each band's noise units); never use them to normalize harmonics.
  - The `shared` and `simultaneous_*` paths normalize at plot time via `plotting_mb._plot_harmonic`, with
    `grad_harmonic_<b>` (1.5.0); on rows without it `grad_<b>` (forced rows store the
    same centred gradient there); on rows with neither (a free fit without
    `debug=True`) a finite difference of `intens_<b>` against `sma`
    (`_shared._normalize_harmonic_for_plot`), so the `shared` invariant is exact only
    with `debug=True`. Gated on
    `harmonics_shared` — driven by which storage path produced the data, never by
    user preference. That helper uses the **signed** gradient
    (`-A_n/(sma*grad)`), whereas single-band storage uses the **absolute** one
    (`A_n/(sma*abs(grad))`); the two agree only where the gradient is negative.
  - Two bugs of this family have been fixed: a genuine double-Bender division in
    `plotting_mb.py` (review P1), and the single-band `normalize_harmonics=True`
    option, which divided the already-normalized amplitude by intensity and so
    produced a flux-calibration-dependent number. That option was **removed** in
    1.0.0; do not reintroduce an "extra normalization" switch on either path.
- **Surface brightness convention**: whenever intensity (per pixel) is converted to surface brightness in mag/arcsec², the formula is always `μ = -2.5·log10(I_per_pix / pixarea) + zp` where `pixarea = pixel_scale_arcsec**2`. The photometric zeropoint `zp` and the pixel scale `pixel_scale_arcsec` must be passed to the plotting/conversion code as **two separate inputs** and never pre-combined into a single effective zeropoint. Reference values: HSC coadd `zp=27.0`, `pixel_scale_arcsec=0.168`. LegacySurvey (DECaLS/BASS/MzLS) `zp=22.5`, pixel scale from the image header (typically 0.262″ for DECaLS). Callers that pass one of the two must pass both; passing only one is a hard error.

## Context and Memory Preservation

When a task is long or the context window is becoming constrained:

1. Write a concise status snapshot to `docs/agent/journal/` (what was done, what remains, blockers).
2. Update `docs/agent/todo.md` checklist status and review notes.
3. Update `docs/04-architecture.md` if architecture or interfaces changed.
4. Update `docs/agent/lessons.md` when a correction yields a reusable lesson.
5. Before ending, include exact file paths and commands needed to resume.

## Build and Test Commands

```bash
# Sync project environment (core + development + docs tooling)
uv sync --extra dev --extra docs

# Run all tests (main package)
uv run pytest tests/

# Run a single test file
uv run pytest tests/unit/test_fitting.py

# Run reference implementation tests (photutils-compatible)
uv run pytest reference/tests/   # local only: reference/ is gitignored, absent from a clone

# Run with verbose output
uv run pytest tests/ -v

# CLI usage
uv run isoster image.fits --output isophotes.fits --config config.yaml

# Build docs (note-style: Sphinx + MyST + Furo; see docs/html_documentation_guide.md)
uv run sphinx-build -E -W --keep-going -b html docs _build/html
uv run python -m http.server 8765 --directory _build/html --bind 127.0.0.1
```

## uv Workflow Rules

Follow these rules for all Python environment and dependency work in this repository:

1. Use `uv` as the single workflow for environment and dependency management.
2. Do not use `pip`, `poetry`, or `conda` commands for project dependency changes.
3. Install/sync environment with:
   - `uv sync --extra dev --extra docs`
4. Run project commands through the managed environment:
   - `uv run pytest ...`
   - `uv run python ...`
   - `uv run isoster ...`
   - `uv run sphinx-build ...`
5. When adding/removing dependencies, update `pyproject.toml` and then run:
   - `uv lock`
   - `uv sync --extra dev --extra docs`
6. Keep `uv.lock` committed and up to date with dependency changes.
7. For tools that are not compatible with all Python versions in `requires-python`,
   use dependency markers in `pyproject.toml` (for example `python_version >= '3.9'`).
8. Minimum verification after dependency changes:
   - `uv run pytest --collect-only -q`
   - `uv run sphinx-build --version`

## Documentation Index

### Public docs (tracked, built by Sphinx with the note-style profile)

| Document | Description |
|----------|-------------|
| `docs/index.md` | Documentation home page and map |
| `docs/archive/` | Retired dated reports (pre-publication review, QA refresh). Tracked so the history survives, excluded from the published site. |
| `docs/specs/` | Designs for agreed-but-unimplemented work, one dated file per branch. Tracked so a design survives a change of machine; excluded from the published site, because it describes work that does not exist yet. Durable content migrates to the canonical document once the work lands. |
| `docs/01-user-guide.md` | Usage guidance, stop-code reference, public API |
| `docs/02-configuration-reference.md` | All configuration parameters and guidelines |
| `docs/03-algorithm.md` | Fitting and sampling implementation notes |
| `docs/04-architecture.md` | Architecture, interfaces, and design decisions |
| `docs/05-testing.md` | Testing and benchmark directives |
| `docs/06-qa-functions.md` | QA plotting functions: usage, options, and examples |
| `docs/07-lsb-features.md` | Design + implementation notes for the automatic LSB lock and the outer regularization (noise-scaled step damping, 1.3.0) |
| `docs/08-outer-regularization.md` | Full reference for the outer regularization (1.3.0 rule: each outward geometry step damped against the ring's own noise, independent of flux units): formula, config, evidence, limitations, migration from 1.2.x |
| `docs/09-exhausted-benchmark.md` | Exhausted benchmark campaign framework: YAML schema, arm sentinels, output layout, composite score, adapter recipe |
| `docs/10-multiband.md` | Multi-band isoster: joint free fit as a complement to forced photometry; API, Schema 1 column reference, joint-solver math, demo. Default config is supported; `simultaneous_*` harmonics are experimental and warn; the CLI/Schema-1 layout is still unstable. |
| `docs/SPEC.md` | Short pointer to the architecture source of truth; records the documentation-site standard |
| `docs/html_documentation_guide.md` | The note-style rule book (copy of version 0.6). Tracked, not published as a page. |
| `docs/publication/` | Paper material. `README.md` is the status of the evidence; `reference/` holds one dated record per benchmark campaign or experiment, and a later record supersedes an earlier one (each superseded record says so at its top). |
| `docs/technical/1.0`–`1.6` | Long-form technical chapter. **Tracked and published.** Every timing in it is produced by `benchmarks/draft_timings/run_draft_timings.py` and checked against `reference_timings.json` by `check_draft_numbers.py`, which gates the docs CI job. Do not hand-edit a quoted number: re-archive and let the checker print the replacements. |

### Agent-internal docs (untracked, in `docs/agent/`)

| Document | Description |
|----------|-------------|
| `docs/agent/todo.md` | Active execution checklist and review notes |
| `docs/agent/lessons.md` | Development lessons and process guardrails |
| `docs/agent/future.md` | Long-term upgrades and research roadmap |
| `docs/agent/qa-figures.md` | QA figure layout and style conventions |
| `docs/agent/journal/` | Chronological project journal notes |


## Testing and Benchmark Directives

See `docs/05-testing.md`.

## QA Figure Rules

See `docs/agent/qa-figures.md`.

## Architecture and Key Concepts

See `docs/04-architecture.md` and `docs/03-algorithm.md`.

## Public API and Configuration

See `docs/01-user-guide.md` and `docs/02-configuration-reference.md`.

## Mock Generation

For high-fidelity mock generation with PSF convolution and realistic noise, use the external `mockgal.py` workflow referenced by `benchmarks/utils/mockgal_adapter.py`. Force `--engine libprofit` and do not rely on astropy fallback rendering.
