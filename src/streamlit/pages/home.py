"""Home page: what this app is, and the three groups to start from."""

from __future__ import annotations

import streamlit as st

# One card per group. Each links to the page a reader should open first, so the
# front page is a way in, not a table of contents.
GROUPS = (
    {
        "name": "Reservoir",
        "body": (
            "Weekly filling from NVE Magasinstatistikk: the overview chart and "
            "table, the STL and spectrogram analysis, and the River forecast."
        ),
        "page": "src/streamlit/pages/reservoir_overview.py",
        "label": "Open the reservoir overview",
        "icon": ":material/query_stats:",
    },
    {
        "name": "Weather",
        "body": (
            "Hourly ERA5 data for 2024: outlier and anomaly checks, the GeoJSON "
            "map that sets the shared area, and the weather-versus-filling "
            "correlation."
        ),
        "page": "src/streamlit/pages/map_page.py",
        "label": "Open the map",
        "icon": ":material/map:",
    },
    {
        "name": "Market",
        "body": (
            "ENTSO-E cross-border flows read from MongoDB, and Norges Bank's "
            "official NOK rates for EUR and USD."
        ),
        "page": "src/streamlit/pages/flows.py",
        "label": "Open cross-border flows",
        "icon": ":material/swap_horiz:",
    },
)


def main() -> None:
    """Render the front page, the current selection and the three group cards."""
    st.title("Reservoir, weather and market data")
    st.write(
        "Four rounds of IND320 project work in one app: NVE reservoir statistics, "
        "ERA5 weather, ENTSO-E cross-border flows and Norges Bank exchange rates. "
        "Part 4 adds the weekly forecast and the interactive map."
    )

    selected = st.session_state.get("selected_area")
    if selected:
        st.info(
            f"Selected area: **{selected}**. The analysis, correlation and "
            "forecast pages use it."
        )
    else:
        st.caption("No area selected yet. Pick one on the map to set it for the analysis pages.")

    st.subheader("Start here")
    columns = st.columns(3, gap="medium")
    for column, group in zip(columns, GROUPS):
        with column, st.container(border=True):
            st.markdown(f"### {group['name']}")
            st.write(group["body"])
            st.page_link(group["page"], label=group["label"], icon=group["icon"])

    st.divider()
    st.caption(
        "Data: NVE Magasinstatistikk · ERA5 via Open-Meteo · ENTSO-E · Norges Bank. "
        "Code and notebooks: [github.com/Kunii/IND320-hush]"
        "(https://github.com/Kunii/IND320-hush)."
    )


if __name__ == "__main__":
    main()
