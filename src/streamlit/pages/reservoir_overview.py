"""Reservoir overview: the plot and the table on one page.

The two pages CA2 shipped separately (``Reservoir plot`` and ``Reservoir table``)
answered the same question for the same audience, so CA4 merges them: one set of
controls, one shared interval, and the table — including its
``st.column_config.LineChartColumn`` sparklines — as a tab rather than a page of
its own. That is the answer the task text asks for when it asks whether the
LineChartColumn page should go or join "other data overview stuff".
"""

from __future__ import annotations

import streamlit as st

from src.streamlit.pages import diag, table
from src.utils.magasin import AREA_TYPES, MEASUREMENT_COLUMNS, load_all, load_interval


def main() -> None:
    """Render shared controls, then the plot and the table as tabs."""
    st.title("Reservoir overview")
    st.write(
        "One interval, one area type, two views of the same Magasinstatistikk "
        "series: the chart for shape, the table for exact numbers."
    )

    area_type = st.radio(
        "Area type",
        options=AREA_TYPES,
        horizontal=True,
        key="overview_area_type",
        help="EL = Elspot areas, NO = Norway as one area, VASS = catchment areas.",
    )

    try:
        all_data = load_all()
    except Exception as exc:  # Network/API errors should be shown, not traced.
        st.error(f"Could not load the NVE data: {exc}")
        st.stop()

    total_months = int(all_data["date"].dt.to_period("M").nunique())
    months = st.slider(
        "Download interval (months from the start of the data series)",
        min_value=1,
        max_value=total_months,
        value=int(st.session_state.get("download_months", 1)),
        step=1,
        key="overview_months",
    )
    # Plain session-state entry, so other pages read the same interval.
    st.session_state["download_months"] = months

    try:
        df = load_interval(months)
    except Exception as exc:
        st.error(f"Could not load the selected interval: {exc}")
        st.stop()

    df = df[df["area_type"] == area_type].copy()
    if df.empty:
        st.warning("No data for this area type.")
        st.stop()

    plot_tab, table_tab = st.tabs(["Plot", "Table"])
    with plot_tab:
        measurement = st.selectbox(
            "Measurement",
            options=[diag.ALL_OPTION, *MEASUREMENT_COLUMNS],
            help=(
                "Choose one measurement, or plot all measurements on one chart. "
                "The 'all' view normalizes each measurement to 0-1."
            ),
        )
        diag.render_selection(df, measurement, area_type, months)
    with table_tab:
        table.render_table(df, area_type, months)


if __name__ == "__main__":
    main()
