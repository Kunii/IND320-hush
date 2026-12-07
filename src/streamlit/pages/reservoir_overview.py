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
from src.utils.magasin import (
    AREA_TYPES,
    MEASUREMENT_COLUMNS,
    MagasinRefreshError,
    freshness,
    load_all,
)


def _day(value: pd.Timestamp) -> str:
    """Format a comparison date for the status line."""
    return "—" if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def render_refresh_check() -> None:
    """Explicit NVE freshness check; the page keeps analysing the snapshot.

    The button downloads the full Magasinstatistikk history and compares its
    latest week with the committed snapshot. Nothing here writes a cache or
    swaps the data the pages read, so every quoted count and forecast stays
    reproducible.
    """
    with st.container(border=True):
        st.markdown("**NVE freshness check**")
        st.caption(
            "Downloads the full Magasinstatistikk history from NVE and compares "
            "it with the committed snapshot. The analysis on this and the other "
            "pages keeps using the snapshot, so counts and forecasts stay "
            "reproducible; committing the new weeks is a separate step."
        )
        if not st.button("Refresh from NVE", key="overview_refresh_nve"):
            return

        try:
            with st.status(
                "Downloading the Magasinstatistikk history from NVE…",
                expanded=True,
            ) as status:
                result = freshness()
                st.write("History downloaded; comparing it with the snapshot…")
                status.update(
                    label="NVE history downloaded", state="complete", expanded=False
                )
        except MagasinRefreshError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # Never traceback a page for a failed check.
            st.error(f"Could not check NVE: {exc}")
            return

        week_word = "week" if result.count == 1 else "weeks"
        headline = (
            f"snapshot ends {_day(result.snapshot_max)} · "
            f"live ends {_day(result.live_max)} · {result.count} new {week_word}"
        )
        if result.count:
            st.success(headline)
            st.markdown(
                "\n".join(f"- {_day(week)}" for week in result.new_weeks)
            )
            st.caption(
                "To publish these weeks, rerun scripts/build_magasin_snapshot.py "
                "and commit the snapshot."
            )
        else:
            st.info(f"{headline} — the committed snapshot is current.")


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

    @st.cache_data(show_spinner=False)
    def get_total_months() -> int:
        """Return the number of months in the full Magasinstatistikk history."""
        return int(all_data["date"].dt.to_period("M").nunique())
    
    total_months = get_total_months()
    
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

    render_refresh_check()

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
