"""Theme constants so the app's colours live in one place.

`.streamlit/config.toml` sets the Streamlit chrome; this module sets the same
palette for Plotly, and both derive from the NMBU green the course pages use.
Pages call :func:`apply_theme` on every figure so a chart never ships with
Plotly's default colours next to a themed frame.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

PRIMARY = "#00796b"
ACCENT = "#d97706"
INK = "#14201e"
MUTED = "#5b6b68"
GRID = "rgba(20, 32, 30, 0.12)"

# Categorical order: teal first, then warm and cool contrasts that stay legible
# on the light background and against each other.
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

TEMPLATE_NAME = "ind320"

_template = go.layout.Template(
    layout=go.Layout(
        colorway=list(PALETTE),
        font={"family": "Inter, system-ui, sans-serif", "color": INK, "size": 13},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title={"x": 0.01, "xanchor": "left"},
        xaxis={"gridcolor": GRID, "zerolinecolor": GRID},
        yaxis={"gridcolor": GRID, "zerolinecolor": GRID},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
    )
)
pio.templates[TEMPLATE_NAME] = _template
# Every figure that does not name a template picks this one up, so pages do not
# have to remember to call apply_theme().
pio.templates.default = TEMPLATE_NAME


def apply_theme(figure: go.Figure, *, height: int | None = None) -> go.Figure:
    """Apply the shared template, returning the same figure for chaining."""
    figure.update_layout(template=TEMPLATE_NAME)
    if height is not None:
        figure.update_layout(height=height)
    return figure
