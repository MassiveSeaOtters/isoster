# ISOSTER Technical Specification

**This file is the specification entry point. It delegates, and the delegation
is the specification.** Agent workflow instructions name `docs/SPEC.md` as the
source-of-truth path; that contract is satisfied by the pointer table below
rather than by duplicating content here, because a second copy of the
architecture would drift from the first.

Authority, in order:

| Topic | Canonical document |
|---|---|
| Architecture, interfaces, design decisions | [`04-architecture.md`](04-architecture.md) |
| Fitting and sampling algorithm | [`03-algorithm.md`](03-algorithm.md) |
| Configuration parameters | [`02-configuration-reference.md`](02-configuration-reference.md) |
| Public API, stop codes, usage | [`01-user-guide.md`](01-user-guide.md) |
| Long-form derivations and measured performance | [`technical/`](technical/1.0-overview.md) |
| Designs for work not yet implemented | `docs/specs/` (tracked, not published) |

Where two documents disagree, the one named above for that topic wins. Where a
number is quoted in `technical/`, the archive under
`benchmarks/draft_timings/` wins over any prose, and CI enforces it.

Keep substantive architecture and interface changes in `04-architecture.md`;
update this file only when the authority table or the site standard below changes.

## Documentation site

The site follows **note-style**, rule book version 0.6 (2026-11-15), copied to
`docs/html_documentation_guide.md`. Adopted 2026-11-30; it replaced mkdocs-material.

| Item | Decision |
|---|---|
| Source format | The same Markdown files as before, read through MyST |
| Publisher and theme | Sphinx 9.1, MyST parser 5.2, Furo 2025.12.19, sphinx-design 0.8 (locked in `uv.lock`; the site builds on Python 3.12 or newer) |
| Configuration | `docs/conf.py`, `docs/mathjax_config.js`, `docs/_templates/base.html`, `docs/_static/` |
| Navigation | Three tables of contents at the end of `docs/index.md`: guides, technical chapter, visual references |
| Not published | `docs/agent/`, `docs/publication/`, `docs/specs/`, `docs/archive/`, `docs/todo.md`, `docs/lessons.md`, the rule book itself |
| Fonts and mathematics | Source Sans 3, Source Code Pro and MathJax 4.1.3 served from `docs/_static/` with their licence notices |
| Callouts | mkdocs `!!!` blocks became MyST admonitions: note and info as note, example as tip, warning as warning |
| Diagrams | Mermaid through `sphinxcontrib-mermaid`; the script loads from the jsdelivr CDN (the only asset not served by the site) |
| Page addresses | File names are unchanged, so every page keeps its path, but pages now end in `.html` (mkdocs served `page/`) |
| Build gate | `uv run sphinx-build -E -W --keep-going -b html docs _build/html`, run by `.github/workflows/docs.yml` after the number checkers; published to the `gh-pages` branch with `ghp-import` |

Verification record (2026-11-30): fresh gated build with no warnings; 431 internal
links and anchors resolved; headless Chrome (macOS) screenshots checked for the dark
first visit, a saved light choice, rendered mathematics and diagrams, and a 390 px
viewport with no horizontal page overflow. Not checked: Firefox, Safari, keyboard
operation of the theme control, and the published GitHub Pages address.
