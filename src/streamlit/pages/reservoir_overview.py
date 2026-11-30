"""Reservoir overview: the plot and the table on one page.

The two pages CA2 shipped separately (``Reservoir plot`` and ``Reservoir table``)
answered the same question for the same audience, so CA4 merges them: one set of
controls, one shared interval, and the table — including its
``st.column_config.LineChartColumn`` sparklines — as a tab rather than a page of
its own. That is the answer the task text asks for when it asks whether the
LineChartColumn page should go or join "other data overview stuff".
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.streamlit.pages import diag, table
from src.utils.magasin import AREA_TYPES, MEASUREMENT_COLUMNS, load_all


def main() -> None:
    """Render shared controls, then the plot and the table as tabs."""
    st.title("Reservoir overview")
    st.write(
        "One interval and one area type, shown two ways: the chart for shape, "
        "the table for exact values."
    )

    area_type = st.radio(
        "Area type",
        options=AREA_TYPES,
        horizontal=True,
        key="overview_area_type",
        help="EL = Elspot areas, NO = Norway as one area, VASS = catchment areas.",
    )
    st.caption(
        "EL = the five price areas · NO = the national aggregate · "
        "VASS = the three NVE reservoir regions."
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
        key="overview_months",
        help=(
            "The window ends at the latest observation. 24 months = two years; "
            "drag right for the full series. The table reads the same interval."
        ),
    )
    # Plain session-state entry, so the table tab and the chart read the same
    # interval. The name predates the merge of the CA2 plot and table pages.
    st.session_state["download_months"] = months

    # Last N months, not the first N: a reviewer opening the page should see the
    # recent series, while the slider still trims it.
    cutoff = all_data["date"].max() - pd.DateOffset(months=months)
    df = all_data.loc[all_data["date"] > cutoff].copy()

    df = df[df["area_type"] == area_type].copy()
    if df.empty:
        st.warning("No data for this area type.")
        st.stop()

    plot_tab, table_tab = st.tabs(["Plot", "Table"])
    with plot_tab:
        measurement = st.selectbox(
            "Measurement",
            options=[diag.ALL_OPTION, *MEASUREMENT_COLUMNS],
            index=1,  # Filling is the series every other page talks about.
            format_func=lambda value: (
                "All measurements" if value == diag.ALL_OPTION else diag.pretty_name(value)
            ),
            help=(
                "Choose one measurement, or show all of them on one chart. "
                "The all view scales each measurement to 0-1."
            ),
        )
        diag.render_selection(df, measurement, area_type, months)
    with table_tab:
        table.render_table(df, area_type, months)


if __name__ == "__main__":
    main()
