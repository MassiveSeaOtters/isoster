"""Sphinx configuration for the isoster documentation site (note-style 0.6).

Standard: docs/html_documentation_guide.md. Build:
    uv run sphinx-build -E -W --keep-going -b html docs _build/html
"""

from importlib.metadata import version as _package_version

project = "isoster"
copyright = "2026, isoster contributors"
release = _package_version("isoster")
version = release

extensions = ["myst_parser", "sphinx.ext.mathjax", "sphinx_design", "sphinxcontrib.mermaid"]
source_suffix = {".md": "markdown"}
root_doc = "index"
language = "en"
# Tracked but not published: agent records, paper drafting, unimplemented designs,
# retired reports. The standard itself is a working copy, not a page of this site.
exclude_patterns = [
    "agent/**",
    "publication/**",
    "specs/**",
    "archive/**",
    "journal/**",
    "todo.md",
    "lessons.md",
    "html_documentation_guide.md",
    "_templates/**",
    "_static/**",
]
nitpicky = True
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 4
numfig = True
math_numfig = True
mathjax_path = "vendor/mathjax/tex-mml-chtml.js"
mathjax_config_path = "mathjax_config.js"

# ponytail: Mermaid loads from the jsdelivr CDN (two pages use it); its ESM build is
# split into many chunks, so vendor the whole dist only if offline reading is needed.
mermaid_version = "11.12.1"
mermaid_height = "auto"

html_theme = "furo"
html_title = f"isoster {release}"
html_logo = "isoster_logo.svg"
html_static_path = ["_static"]
templates_path = ["_templates"]
html_css_files = ["note_style.css"]
html_js_files = ["note_style_theme.js"]
html_theme_options = {
    "top_of_page_buttons": [],
    "source_repository": "https://github.com/MassiveSeaOtters/isoster",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "font-stack": (
            '"Source Sans 3", "Source Han Sans SC", "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", sans-serif'
        ),
        "font-stack--monospace": ('"Source Code Pro", "SFMono-Regular", Consolas, "PingFang SC", monospace'),
        "color-brand-primary": "#236b69",
        "color-brand-content": "#236b69",
        "color-background-primary": "#fafaf8",
        "color-background-secondary": "#f0f1ee",
        "color-foreground-primary": "#262d31",
    },
    "dark_css_variables": {
        "color-brand-primary": "#83b5b2",
        "color-brand-content": "#83b5b2",
        "color-background-primary": "#171b20",
        "color-background-secondary": "#1d2329",
        "color-foreground-primary": "#dce1e5",
        "color-foreground-secondary": "#b0bac2",
    },
}
