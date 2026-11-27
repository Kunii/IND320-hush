"""Sliding-window correlation page: weather property against reservoir filling.

The CA3 notebook computed a sliding-window correlation with a selectable lag and
window; this page is the Streamlit equivalent, with Plotly graphics, a property
selector that includes precipitation, and the same weekly labels the forecast
uses. It exists to be *played with*: the lag slider is the interesting control,
because precipitation and temperature lead the filling by different amounts in
different seasons.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import forecast, plot_theme, weather  # noqa: F401  (sets the Plotly template)
from src.utils.analysis import sliding_correlation

AREAS = ("NO1", "NO2", "NO3", "NO4", "NO5", "East", "West", "North")
# The map's water groups; the weather caches label them ``East (VASS 1)`` etc.
WATER_AREAS = {"East": 1, "West": 2, "North": 3}
PROPERTIES = {"Temperature": "temperature", "Precipitation": "precipitation"}


def _area_label(area: str) -> str:
    """The label the weather caches use for a price or water area."""
    if area in WATER_AREAS:
        return f"{area} (VASS {WATER_AREAS[area]})"
    return area


def _weekly_weather(area: str) -> pd.DataFrame:
    """Weekly temperature and precipitation for a price or water area."""
    label = _area_label(area)
    if area not in WATER_AREAS:
        return forecast.weekly_weather(label)
    # ``forecast.weekly_weather`` reads the electricity caches; the three water
    # groups live under their own model kind, so they are read from the same
    # precomputed weather files and aggregated to week-ending Sundays exactly
    # as the forecast module aggregates its own series.
    frame = weather.weather_frame(label)
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("UTC").tz_localize(None)
    weekly = pd.DataFrame(
        {
            "temperature": frame["temperature_2m"].resample("W-SUN").mean(),
            "precipitation": frame["precipitation"].resample("W-SUN").sum(),
        }
    )
    return weekly.dropna()


@st.cache_data(show_spinner="Correlating...", ttl=3600)
def _series(area: str, prop: str) -> tuple:
    """Filling and the chosen weekly driver for one area."""
    if area in WATER_AREAS:
        filling = forecast.load_filling(str(WATER_AREAS[area]), area_type="VASS")
    else:
        filling = forecast.load_filling(area)
    return filling, _weekly_weather(area)[PROPERTIES[prop]]


def main() -> None:
    """Render the correlation controls and charts."""
    st.title("Weather and filling")
    st.write(
        "A sliding-window correlation between one meteorological property and the "
        "Magasinstatistikk filling of one area. The lag is in weeks and is "
        "applied to the weather, so a positive lag asks whether weather leads "
        "the reservoir."
    )

    selected = st.session_state.get("selected_area", "")
    area_default = selected if selected in AREAS else forecast.DEFAULT_AREA

    left, middle, right = st.columns(3)
    area = left.selectbox("Area", AREAS, index=AREAS.index(area_default))
    prop = middle.radio("Property", list(PROPERTIES), horizontal=True)
    lag = right.slider("Lag [weeks]", -12, 12, 0)

    window = st.slider(
        "Window length [weeks]",
        min_value=13,
        max_value=156,
        value=52,
        step=13,
        help="A window shorter than 52 weeks cannot resolve an annual cycle; the "
        "correlation then measures weather, not season.",
    )

    filling, driver = _series(area, prop)
    correlation = sliding_correlation(filling, driver, window=window, lag=lag)

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=correlation.index, y=correlation.to_numpy(), mode="lines", name="correlation")
    )
    figure.add_hline(y=0, line_dash="dash", line_color="#9ca3af")
    figure.update_layout(
        height=460,
        yaxis={"title": "Pearson r", "range": [-1, 1]},
        xaxis_title="Week ending",
        title=f"{area}: {window}-week correlation with {prop.lower()}, lag {lag:+d} weeks",
    )
    st.plotly_chart(figure, width="stretch")

    # One curve per lag, so the lead time can be read off directly.
    lags = list(range(-12, 13))
    scores = []
    for candidate in lags:
        series = sliding_correlation(filling, driver, window=window, lag=candidate)
        scores.append(float(series.dropna().iloc[-1]) if not series.dropna().empty else float("nan"))

    bars = go.Figure(
        go.Bar(x=lags, y=scores, marker_color=plot_theme.PRIMARY, name="correlation")
    )
    bars.update_layout(
        height=320,
        xaxis_title="Lag [weeks] (positive = weather leads)",
        yaxis_title="r at the latest window",
        title="Latest window by lag",
    )
    st.plotly_chart(bars, width="stretch")

    best = max(
        ((lag_value, score) for lag_value, score in zip(lags, scores) if score == score),
        key=lambda pair: abs(pair[1]),
        default=(0, float("nan")),
    )
    cols = st.columns(3)
    cols[0].metric("Current r", f"{correlation.dropna().iloc[-1]:.2f}" if correlation.notna().any() else "n/a")
    cols[1].metric("Strongest |r|", f"{best[1]:.2f}", help=f"at lag {best[0]:+d} weeks")
    cols[2].metric("Weeks compared", f"{int(correlation.notna().sum()):,}")

    st.caption(
        "A correlation is not a cause: both series are seasonal, and a 52-week "
        "window can make two annual cycles look related at any lag. Shorter "
        "windows remove the seasonal signal but add noise — the slider is there "
        "to make that trade visible."
    )


if __name__ == "__main__":
    main()
