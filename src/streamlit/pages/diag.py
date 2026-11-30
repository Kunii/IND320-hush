"""Chart tab for the reservoir overview page.

The CA2 app shipped this as its own ``Reservoir plot`` page. CA4 merges it with
the table: one set of controls, one shared interval, and both views on
``reservoir_overview.py``. ``main()`` is kept so the module still runs alone.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

from src.utils.magasin import (
    AREA_TYPES,
    MEASUREMENT_COLUMNS,
    area_numbers_for,
    load_all,
)

ALL_OPTION = "all"
MEASUREMENT_DASHES = {
    "water_level": "solid",
    "twh_cap": "dash",
    "twh_fill": "dot",
    "water_level_prev_week": "dashdot",
    "water_level_change": "longdash",
}
# One label per measurement, with the unit the series actually carries. The raw
# column names are what the table used to show; a reviewer should never have to
# read ``water_level_prev_week``.
MEASUREMENT_LABELS = {
    "water_level": "Filling (fraction)",
    "twh_cap": "Capacity (TWh)",
    "twh_fill": "Filled volume (TWh)",
    "water_level_prev_week": "Filling, previous week (fraction)",
    "water_level_change": "Weekly change (fraction)",
}


def pretty_name(column: str) -> str:
    """Return the sentence-case label and unit for a data column."""
    return MEASUREMENT_LABELS.get(column, column.replace("_", " ").title())


def render_single_chart(df: pd.DataFrame, column: str) -> None:
    """Draw one measurement with one line per area number."""
    chart_df = (
        df.pivot(index="date", columns="area_number", values=column).sort_index()
    )
    figure = go.Figure()
    for area_number in chart_df.columns:
        figure.add_trace(
            go.Scatter(
                x=chart_df.index,
                y=chart_df[area_number],
                mode="lines",
                name=f"Area {int(area_number)}",
                hovertemplate=(
                    f"<b>Area {int(area_number)}</b><br>%{{x|%Y-%m-%d}}<br>"
                    "%{y:.3f}<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        height=440,
        xaxis_title="Date",
        yaxis_title=pretty_name(column),
        hovermode="x unified",
    )
    st.plotly_chart(figure, width="stretch")


def build_normalized_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Put every measurement on one 0-1 scale and return a long-format frame.

    Each measurement is min-max scaled across the selected area type and
    interval, so the columns share a comparable vertical range while the
    relative differences between area numbers within a measurement are kept.
    """
    frames: list[pd.DataFrame] = []

    for column in MEASUREMENT_COLUMNS:
        pivot = (
            df.pivot(index="date", columns="area_number", values=column)
            .sort_index()
            .astype(float)
        )

        low = pivot.min().min()
        high = pivot.max().max()
        if pd.notna(low) and pd.notna(high) and high > low:
            pivot = (pivot - low) / (high - low)
        else:
            # A constant series has no range; draw it at zero instead of NaN.
            pivot = pivot * 0.0

        pivot = pivot.clip(lower=0.0, upper=1.0)
        long_df = (
            pivot.reset_index()
            .melt(
                id_vars="date",
                var_name="area_number",
                value_name="value",
            )
            .dropna(subset=["value"])
        )
        long_df["area_number"] = long_df["area_number"].astype(int)
        long_df["measurement"] = column
        frames.append(long_df)

    return pd.concat(frames, ignore_index=True)


def render_all_chart(df: pd.DataFrame, area_numbers: list[int]) -> None:
    """
    Draw all measurements on one normalized chart.

    Colour identifies the area number and line style identifies the
    measurement. The legend therefore contains one entry per area and one per
    measurement instead of one entry per line, which keeps it inside the page.
    """
    normalized = build_normalized_data(df)

    palette = plot_theme.area_palette()
    area_colors = {
        area: palette[index % len(palette)]
        for index, area in enumerate(sorted(area_numbers))
    }
    fig = go.Figure()

    # Actual data traces are hidden from the legend; the dummy traces below
    # build the compact two-part legend.
    for (column, area_number), group in normalized.groupby(
        ["measurement", "area_number"], sort=False
    ):
        label = pretty_name(column)
        fig.add_trace(
            go.Scatter(
                x=group["date"],
                y=group["value"],
                mode="lines",
                name=f"{label} - Area {area_number}",
                showlegend=False,
                line={
                    "color": area_colors.get(area_number, "#777777"),
                    "dash": MEASUREMENT_DASHES.get(column, "solid"),
                    "width": 1.2,
                },
                hovertemplate=(
                    f"<b>{label} - Area {area_number}</b><br>"
                    "%{x|%Y-%m-%d}<br>"
                    "Normalized: %{y:.3f}<extra></extra>"
                ),
            )
        )

    # Legend part 1: colours represent area numbers.
    for area_number in sorted(area_numbers):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name=f"Area {area_number}",
                line={"color": area_colors[area_number], "width": 2.5},
            )
        )

    # Legend part 2: dash styles represent measurements.
    for column in MEASUREMENT_COLUMNS:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name=pretty_name(column),
                line={
                    "color": plot_theme.MUTED,
                    "dash": MEASUREMENT_DASHES.get(column, "solid"),
                    "width": 2.5,
                },
            )
        )

    fig.update_layout(
        height=560,
        margin={"l": 10, "r": 170, "t": 10, "b": 10},
        xaxis_title="Date",
        yaxis_title="Normalized value (0-1)",
        yaxis={"range": [-0.02, 1.02]},
        legend={
            "title": {"text": "Colour = area · style = measurement"},
            "orientation": "v",
            "x": 1.02,
            "xanchor": "left",
            "y": 1,
            "yanchor": "top",
            "font": {"size": 10},
        },
    )

    st.plotly_chart(fig, width="stretch")


def main() -> None:
    """Render controls and the selected reservoir chart."""
    st.title("Reservoir overview — chart")
    st.write(
        "Select an area type and a measurement. Every area in that type is drawn "
        "as a separate line."
    )

    area_type = st.radio(
        "Area type",
        options=AREA_TYPES,
        horizontal=True,
        help="EL = Elspot areas, NO = Norway as one area, VASS = catchment areas.",
    )

    try:
        all_data = load_all()
    except Exception as exc:  # Network/API errors should be shown, not traced.
        st.error(f"Could not load the NVE data: {exc}")
        st.stop()

    total_months = int(all_data["date"].dt.to_period("M").nunique())
    months = st.slider(
        "History shown (last N months)",
        min_value=1,
        max_value=total_months,
        value=int(st.session_state.get("download_months", 24)),
        step=1,
        key="plot_months",
    )

    # Widget keys can be cleaned up when navigating between pages, so mirror the
    # value in an ordinary session-state entry read by the table tab.
    st.session_state["download_months"] = months

    measurement = st.selectbox(
        "Measurement",
        options=[ALL_OPTION, *MEASUREMENT_COLUMNS],
        format_func=lambda value: (
            "All measurements" if value == ALL_OPTION else pretty_name(value)
        ),
        help=(
            "Choose one measurement, or show all of them on one chart. "
            "The all view scales each measurement to 0-1."
        ),
    )

    cutoff = all_data["date"].max() - pd.DateOffset(months=months)
    df = all_data.loc[all_data["date"] > cutoff].copy()

    df = df[df["area_type"] == area_type].copy()
    if df.empty:
        st.warning("No data for this area type.")
        st.stop()

    render_selection(df, measurement, area_type, months)


def render_selection(
    df: pd.DataFrame, measurement: str, area_type: str, months: int
) -> None:
    """Draw one measurement for the given area type and interval."""
    area_numbers = area_numbers_for(df, area_type)
    period = "1 month" if months == 1 else f"{months} months"
    st.caption(
        f"{area_type} areas {', '.join(map(str, area_numbers))} · "
        f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d} · {period}"
    )

    if measurement == ALL_OPTION:
        st.caption(
            "All measurements, each scaled to 0-1 over this interval. "
            "Colour marks the area, line style marks the measurement."
        )
        render_all_chart(df, area_numbers)
    else:
        render_single_chart(df, measurement)

    with st.expander("How the interval and scaling work"):
        st.write(
            "The NVE endpoint returns the full history in one response. The app "
            "reads a committed snapshot, so moving the slider downloads nothing; "
            "it only trims the rows handed to the chart and the table."
        )
        st.write(
            "When **All measurements** is selected, each measurement is min-max "
            "scaled to 0-1 across this area type and interval. That puts TWh and "
            "water-level fractions on one axis without changing the shape of "
            "either series. The Table tab shows the same rows."
        )


if __name__ == "__main__":
    main()
