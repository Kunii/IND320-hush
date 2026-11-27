import streamlit as st

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

# CRS: the map page is the only place that touches geometry. Areas arrive as
# GeoJSON in EPSG:4326, which is what Plotly's MapLibre traces want, so nothing
# is reprojected at request time. The sampling behind the weather caches happened
# once in EPSG:3035 (equal-area) and is documented in docs/CA3/crs.md.

# Navigation. Sections group the pages by the question they answer, and every
# analysis page reads the same session-state selection, so the map, the reservoir
# views and the forecast talk about one area.
pages = {
    "": [
        st.Page("src/streamlit/pages/home.py", title="Home", icon="🏠"),
    ],
    "Reservoir": [
        st.Page("src/streamlit/pages/reservoir_overview.py", title="Overview", icon="📋"),
        st.Page(
            "src/streamlit/pages/reservoir_analysis.py",
            title="Analysis",
            icon="📉",
        ),
        st.Page("src/streamlit/pages/forecast_page.py", title="Forecast", icon="🔮"),
    ],
    "Weather": [
        st.Page(
            "src/streamlit/pages/weather_quality.py",
            title="Quality",
            icon="🌦️",
        ),
        st.Page("src/streamlit/pages/map_page.py", title="Map", icon="🗺️"),
        st.Page(
            "src/streamlit/pages/correlation.py",
            title="Weather vs filling",
            icon="🔗",
        ),
    ],
    "Market": [
        st.Page("src/streamlit/pages/flows.py", title="Cross-border flows", icon="🌍"),
        st.Page("src/streamlit/pages/exchange_rates.py", title="Exchange rates", icon="💱"),
    ],
}

sidebar = st.navigation(pages, position="sidebar")
sidebar.run()
