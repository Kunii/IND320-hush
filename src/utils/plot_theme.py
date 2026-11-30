"""Theme constants so the app's colours live in one place.

`.streamlit/config.toml` sets the Streamlit chrome (dark by default); this
module sets the matching Plotly templates. Two templates are registered — one
for each of Streamlit's theme types — and :func:`sync` points Plotly at the one
the viewer is currently using. The viewer's own theme control (top-right menu)
is what switches between them; Streamlit 1.63 has no Python setter for the app
theme.
"""

from __future__ import annotations

import streamlit as st

import plotly.graph_objects as go
import plotly.io as pio

# Accents that stay legible on both the light and the dark background. The
# templates carry the structural colours (paper, ink, grid); these are for the
# few places a page needs a semantic colour.
PRIMARY = "#0f8a7d"
ACCENT = "#d97706"
SELECTED = "#f59e0b"
BAD = "#dc2626"
GOOD = "#0f8a7d"
NEUTRAL = "#8a9a96"
MUTED = "#7c8c88"

# Categorical order for the light template: teal first, then warm and cool
# contrasts that stay legible on white.
PALETTE = (
    "#00796b",
    "#d97706",
    "#2563eb",
    "#9333ea",
    "#dc2626",
    "#0f766e",
    "#65a30d",
    "#0891b2",
)

# The same order, lifted for a near-black background.
DARK_PALETTE = (
    "#2dd4bf",
    "#fbbf24",
    "#60a5fa",
    "#c084fc",
    "#f87171",
    "#34d399",
    "#a3e635",
    "#22d3ee",
)

# Light-to-dark teal for a filled choropleth on the light basemap.
FILL_SCALE = (
    (0.0, "#e8f5f2"),
    (0.25, "#a7dcd3"),
    (0.5, "#5cb8ab"),
    (0.75, "#1f8a7d"),
    (1.0, "#00574c"),
)

# On the dark basemap, low values sit near the land colour and high values glow.
DARK_FILL_SCALE = (
    (0.0, "#123a36"),
    (0.25, "#176b62"),
    (0.5, "#1f8a7d"),
    (0.75, "#2dd4bf"),
    (1.0, "#99f6e4"),
)

# Dark-to-warm scale for a heat map: the eye reads the annual band as a bright
# ridge, which is the point of the spectrogram. It works on either background.
POWER_SCALE = (
    (0.0, "#0b2f2c"),
    (0.4, "#176b62"),
    (0.7, "#4fb3a6"),
    (0.9, "#f2b134"),
    (1.0, "#fff3d6"),
)

TEMPLATE_NAME = "ind320-light"
DARK_TEMPLATE_NAME = "ind320-dark"

# Streamlit renders Source Sans; charts must not fall back to another family.
FONT_FAMILY = "Source Sans, sans-serif"
INK = "#14201e"
MUTED_INK = "#5b6b68"
GRID = "rgba(20, 32, 30, 0.12)"
DARK_INK = "#e8f3f0"
DARK_GRID = "rgba(232, 243, 240, 0.14)"

# Panel colours for controls drawn inside a figure (the forecast Play/Pause
# menu). They must match the app surface in each theme, not Plotly's defaults.
LIGHT_SURFACE = "#ffffff"
DARK_SURFACE = "#13201e"
LIGHT_BORDER = "rgba(20, 32, 30, 0.25)"
DARK_BORDER = "rgba(232, 243, 240, 0.28)"


def _template(
    colorway: tuple[str, ...], ink: str, grid: str, hover_bg: str
) -> go.layout.Template:
    """Build the layout shared by both themes, with the palette swapped."""
    return go.layout.Template(
        layout=go.Layout(
            colorway=list(colorway),
            font={"family": FONT_FAMILY, "color": ink, "size": 13},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title={"x": 0.01, "xanchor": "left", "font": {"size": 15}},
            xaxis={
                "gridcolor": grid,
                "zerolinecolor": grid,
                "linecolor": grid,
                "automargin": True,
                "title": {"standoff": 8},
            },
            yaxis={
                "gridcolor": grid,
                "zerolinecolor": grid,
                "linecolor": grid,
                "automargin": True,
                "title": {"standoff": 8},
            },
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
            margin={"l": 10, "r": 10, "t": 48, "b": 10},
            hoverlabel={"font": {"family": FONT_FAMILY, "size": 12}, "bgcolor": hover_bg},
        )
    )


pio.templates[TEMPLATE_NAME] = _template(PALETTE, INK, GRID, "#ffffff")
pio.templates[DARK_TEMPLATE_NAME] = _template(
    DARK_PALETTE, DARK_INK, DARK_GRID, "#13201e"
)
# The app ships dark; a page rendered before sync() still looks right.
pio.templates.default = DARK_TEMPLATE_NAME


def is_dark() -> bool:
    """Whether the viewer's current theme is dark.

    ``st.context.theme`` is inferred from the app background; ``None`` on the
    first frame, which is dark here. Streamlit documents that it can lag one
    rerun behind a theme change, so this is a best-effort match, not a switch.
    """
    try:
        return st.context.theme.get("type") != "light"
    except Exception:
        return True


def template_name() -> str:
    """The Plotly template matching the viewer's current theme."""
    return DARK_TEMPLATE_NAME if is_dark() else TEMPLATE_NAME


def sync() -> None:
    """Point Plotly's default template at the viewer's current theme."""
    pio.templates.default = template_name()


def area_palette() -> tuple[str, ...]:
    """Categorical colours lifted for the current background."""
    return DARK_PALETTE if is_dark() else PALETTE


def fill_scale() -> tuple[tuple[float, str], ...]:
    """Choropleth scale matching the current basemap."""
    return DARK_FILL_SCALE if is_dark() else FILL_SCALE


def surface() -> str:
    """Panel colour for controls drawn inside a figure."""
    return DARK_SURFACE if is_dark() else LIGHT_SURFACE


def border() -> str:
    """Panel border for controls drawn inside a figure."""
    return DARK_BORDER if is_dark() else LIGHT_BORDER


def ink() -> str:
    """Text colour for controls drawn inside a figure."""
    return DARK_INK if is_dark() else INK


def apply_theme(figure: go.Figure, *, height: int | None = None) -> go.Figure:
    """Apply the current template, returning the same figure for chaining."""
    figure.update_layout(template=template_name())
    if height is not None:
        figure.update_layout(height=height)
    return figure
