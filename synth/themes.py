"""Visual themes.

Four structural templates times these themes gives 20+ visually distinct
layouts. That ratio is the point: for document AI, **layout variety matters far
more than document count**. Fifteen layouts with 300 invoices each teaches the
model what a total looks like in general; one layout with 5,000 teaches it
where the total sits on that one page.
"""

from __future__ import annotations

THEMES: tuple[dict[str, str], ...] = (
    {
        "name": "plain-mono",
        "--font-body": "'DejaVu Sans Mono', monospace",
        "--font-size": "8.5pt",
        "--accent": "#000000",
        "--thead-bg": "#ffffff",
        "--cell-border": "1px solid #000",
        "--vendor-size": "14pt",
        "--title-rule": "1px solid #000",
    },
    {
        "name": "navy-serif",
        "--font-body": "'DejaVu Serif', Georgia, serif",
        "--accent": "#1e3a5f",
        "--thead-bg": "#1e3a5f",
        "--thead-ink": "#ffffff",
        "--cell-border": "1px solid #b9c4d2",
        "--vendor-case": "uppercase",
        "--vendor-spacing": "1px",
    },
    {
        "name": "teal-flat",
        "--accent": "#0f766e",
        "--thead-bg": "#0f766e",
        "--thead-ink": "#ffffff",
        "--cell-border": "none",
        "--stripe": "#f0fdfa",
        "--title-bg": "#0f766e",
        "--title-ink": "#ffffff",
        "--box-border": "none",
    },
    {
        "name": "grey-boxed",
        "--accent": "#333333",
        "--thead-bg": "#dddddd",
        "--cell-border": "1px solid #666",
        "--box-border": "2px solid #333",
        "--cell-padding": "6px 8px",
    },
    {
        "name": "maroon-classic",
        "--accent": "#7f1d1d",
        "--font-body": "'DejaVu Serif', serif",
        "--thead-bg": "#fee2e2",
        "--cell-border": "1px solid #7f1d1d",
        "--vendor-size": "19pt",
        "--title-rule": "2px double #7f1d1d",
    },
    {
        "name": "compact-dense",
        "--font-size": "8pt",
        "--cell-padding": "2px 4px",
        "--page-margin": "8mm",
        "--vendor-size": "12pt",
        "--thead-bg": "#eeeeee",
        "--cell-border": "1px solid #aaa",
    },
    {
        "name": "wide-airy",
        "--font-size": "10.5pt",
        "--cell-padding": "8px 10px",
        "--page-margin": "18mm",
        "--accent": "#4338ca",
        "--thead-bg": "#eef2ff",
        "--cell-border": "none",
        "--stripe": "#f8fafc",
        "--title-align": "left",
    },
    {
        "name": "green-ledger",
        "--accent": "#14532d",
        "--thead-bg": "#14532d",
        "--thead-ink": "#ffffff",
        "--stripe": "#f0fdf4",
        "--cell-border": "1px solid #86efac",
        "--grand-size": "12pt",
    },
)


def theme_css(base_css: str, theme: dict[str, str]) -> str:
    """Prepend a theme's custom properties to the shared stylesheet."""
    variables = "\n".join(f"  {k}: {v};" for k, v in theme.items() if k.startswith("--"))
    return f":root {{\n{variables}\n}}\n{base_css}"


def layout_names(templates: tuple[str, ...]) -> list[str]:
    return [f"{t.removesuffix('.html')}/{theme['name']}" for t in templates for theme in THEMES]
