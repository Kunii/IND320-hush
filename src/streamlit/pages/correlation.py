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

@st.cache_data()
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
    st.title("Weather vs filling")
    st.write(
        "A sliding-window correlation between one meteorological property and "
        "the Magasinstatistikk filling of one area. The lag is in weeks and is "
        "applied to the weather, so a positive lag asks whether weather leads "
        "the reservoir."
    )

    selected = st.session_state.get("selected_area", "")
    area_default = selected if selected in AREAS else forecast.DEFAULT_AREA
    if selected in ("NO", "NO0"):
        # The national aggregate has no weather cache of its own, so it cannot
        # be correlated; say which area the page falls back to.
        st.caption(
            f"The weather caches cover the **EL** and **VASS** areas, so the "
            f"national aggregate **{selected}** is not offered here; this page "
            f"correlates the default electricity area **{area_default}** instead."
        )

    top_left, top_right = st.columns(2)
    area = top_left.selectbox("Area", AREAS, index=AREAS.index(area_default))
    prop = top_right.radio("Property", list(PROPERTIES), horizontal=True)

    bottom_left, bottom_right = st.columns(2)
    window = bottom_left.slider(
        "Window length [weeks]",
        min_value=13,
        max_value=156,
        value=52,
        step=13,
        help="A window shorter than 52 weeks cannot resolve an annual cycle; the "
        "correlation then measures weather, not season.",
    )
    lag = bottom_right.slider(
        "Lag [weeks]",
        -12,
        12,
        0,
        help="Positive: weather leads the reservoir. Negative: the reservoir "
        "leads the weather.",
    )

    try:
        filling, driver = _series(area, prop)
    except (FileNotFoundError, KeyError, ValueError) as error:
        st.error(f"Could not load the series for {area}: {error}")
        st.stop()

    if filling.empty or driver.empty:
        st.warning(f"No weekly weather and filling data overlap for {area}.")
        st.stop()

    correlation = sliding_correlation(filling, driver, window=window, lag=lag)
    if correlation.dropna().empty:
        st.warning("No complete window at this lag. Shorten the window.")
        st.stop()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=correlation.index,
            y=correlation.to_numpy(),
            mode="lines",
            name="correlation",
            line={"color": plot_theme.PRIMARY, "width": 2},
        )
    )
    figure.add_hline(y=0, line_dash="dash", line_color=plot_theme.NEUTRAL)
    figure.update_layout(
        height=420,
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

    best = max(
        ((lag_value, score) for lag_value, score in zip(lags, scores) if score == score),
        key=lambda pair: abs(pair[1]),
        default=(0, float("nan")),
    )
    cols = st.columns(3)
    cols[0].metric(
        "Current r",
        f"{correlation.dropna().iloc[-1]:.2f}",
        help="Pearson r at the chosen lag, latest complete window.",
    )
    cols[1].metric(
        "Strongest |r|",
        f"{best[1]:.2f}",
        help=(
            "Largest absolute correlation across lags −12 to +12, "
            f"at lag {best[0]:+d} weeks."
        ),
    )
    cols[2].metric(
        "Weeks compared",
        f"{int(correlation.notna().sum()):,}",
        help="Weeks with a complete window behind the correlation line.",
    )

    bars = go.Figure(
        go.Bar(
            x=lags,
            y=scores,
            marker_color=[
                plot_theme.PRIMARY if score == score and score >= 0 else plot_theme.BAD
                for score in scores
            ],
            name="correlation",
        )
    )
    bars.add_hline(y=0, line_color=plot_theme.NEUTRAL, line_width=1)
    bars.update_layout(
        height=300,
        xaxis_title="Lag [weeks] (positive = weather leads)",
        yaxis_title="Pearson r at the latest window",
        title="Correlation by lag, latest window",
    )
    st.plotly_chart(bars, width="stretch")

    st.caption(
        "A correlation is not a cause: both series are seasonal, and a 52-week "
        "window can make two annual cycles look related at any lag. Shorter "
        "windows remove the seasonal signal but add noise."
    )


if __name__ == "__main__":
    main()
