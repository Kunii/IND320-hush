import streamlit as st

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

# Wide layout: every page is chart-led, and the map and forecast columns were
# cramped in the default 730 px column. Prose is kept short so line length stays
# readable.
st.set_page_config(
    page_title="IND320",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Match the Plotly template to the viewer's theme before any page draws.
plot_theme.sync()

# One-time default: Streamlit stores the theme preference per page path, with
# "System" as the initial value. Seed every page to Dark on the first visit so
# the app opens dark; a viewer who picks Light or System writes their own value
# for that page and is left alone afterwards.
st.html(
    """
    <script>
    (() => {
      try {
        if (localStorage.getItem("stThemeSeeded")) {
          // Streamlit applies a theme switch on the client. The map basemap is
          // chosen in Python, so reload once when this page's choice changes;
          // that rerun also refreshes st.context.theme for the Plotly template.
          if (!window.__themeWatcher) {
            const key = `stActiveTheme-${location.pathname}-v2`;
            const last = localStorage.getItem(key);
            window.__themeWatcher = setInterval(() => {
              if (localStorage.getItem(key) !== last) {
                window.location.reload();
              }
            }, 600);
          }
          return;
        }
        const paths = [
          "/",
          "/reservoir_overview",
          "/reservoir_analysis",
          "/forecast_page",
          "/weather_quality",
          "/map_page",
          "/correlation",
          "/flows",
          "/exchange_rates"
        ];
        for (const path of paths) {
          localStorage.setItem(`stActiveTheme-${path}-v2`, JSON.stringify("Dark"));
        }
        localStorage.setItem("stThemeSeeded", "1");
        window.location.reload();
      } catch (error) {
        console.warn("theme bootstrap skipped", error);
      }
    })();
    </script>
    """,
    unsafe_allow_javascript=True,
)

# CRS: the map page is the only place that touches geometry. Areas arrive as
# GeoJSON in EPSG:4326, which is what Plotly's MapLibre traces want, so nothing
# is reprojected at request time. The sampling behind the weather caches happened
# once in EPSG:3035 (equal-area) and is documented in docs/CA3/crs.md.

# Navigation. Sections group the pages by the question they answer, and every
# analysis page reads the same session-state selection, so the map, the reservoir
# views and the forecast talk about one area. Material Symbols keep one icon
# family across the menu instead of nine different emoji.
pages = {
    "": [
        st.Page("src/streamlit/pages/home.py", title="Home", icon=":material/home:"),
    ],
    "Reservoir": [
        st.Page(
            "src/streamlit/pages/reservoir_overview.py",
            title="Overview",
            icon=":material/query_stats:",
        ),
        st.Page(
            "src/streamlit/pages/reservoir_analysis.py",
            title="Analysis",
            icon=":material/insights:",
        ),
        st.Page(
            "src/streamlit/pages/forecast_page.py",
            title="Forecast",
            icon=":material/online_prediction:",
        ),
    ],
    "Weather": [
        st.Page(
            "src/streamlit/pages/weather_quality.py",
            title="Quality",
            icon=":material/fact_check:",
        ),
        st.Page("src/streamlit/pages/map_page.py", title="Map", icon=":material/map:"),
        st.Page(
            "src/streamlit/pages/correlation.py",
            title="Weather vs filling",
            icon=":material/compare_arrows:",
        ),
    ],
    "Market": [
        st.Page(
            "src/streamlit/pages/flows.py",
            title="Cross-border flows",
            icon=":material/swap_horiz:",
        ),
        st.Page(
            "src/streamlit/pages/exchange_rates.py",
            title="Exchange rates",
            icon=":material/currency_exchange:",
        ),
    ],
}

sidebar = st.navigation(pages, position="sidebar")
sidebar.run()

# The theme control is Streamlit's viewer menu, not a Python widget: 1.63 has
# no setter for the app theme (st.context.theme is read-only). Give the sidebar
# a visible shortcut to the same switch so a reviewer does not hunt for it.
with st.sidebar:
    st.caption("Appearance")
    is_dark = plot_theme.is_dark()
    if st.button(
        "Switch to light" if is_dark else "Switch to dark",
        icon=":material/contrast:",
        width="stretch",
        help="The same switch is in the top-right ⋮ menu under Theme.",
        key="theme_toggle_button",
    ):
        # Streamlit stores the choice per page path, so write the target to
        # every page: the sidebar switch is the app-wide control, while the
        # native menu remains a per-page override.
        target = "Light" if is_dark else "Dark"
        st.html(
            f"""
            <script>
            for (const path of [
              "/",
              "/reservoir_overview",
              "/reservoir_analysis",
              "/forecast_page",
              "/weather_quality",
              "/map_page",
              "/correlation",
              "/flows",
              "/exchange_rates"
            ]) {{
              localStorage.setItem(
                `stActiveTheme-${{path}}-v2`,
                JSON.stringify("{target}")
              );
            }}
            window.location.reload();
            </script>
            """,
            unsafe_allow_javascript=True,
        )
