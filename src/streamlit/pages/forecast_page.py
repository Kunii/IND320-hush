"""Forecast page: the River model from ``src/utils/forecast.py`` with controls.

Everything the task asks to be selectable is selectable here: the model, its
parameters (ARIMA order, lags), the training window, the horizon, and which data
sources feed the exogenous block. The defaults come from the measured sweep in
``DEFAULT_SETTINGS``; the page never invents its own.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

from src.utils import forecast

AREAS = ("NO1", "NO2", "NO3", "NO4", "NO5")
WATER_AREAS = ("East", "West", "North")


@st.cache_data(show_spinner="Fitting the forecast...", ttl=3600)
def _run(
    area: str,
    model: str,
    history_weeks: int,
    horizon_months: int,
    sources: tuple[str, ...],
    lags: tuple[int, ...],
    order: tuple[int, int, int, int],
    as_of: str | None,
) -> dict:
    """Run one forecast and hand back plain data the cache can pickle."""
    result = forecast.forecast_filling(
        area,
        model=model,
        history_weeks=history_weeks,
        horizon_months=horizon_months,
        sources=sources,
        exog=None,
        lags=lags,
        snarimax_order=order,
        as_of=as_of,
        with_metrics=True,
    )
    return {
        "index": result.index,
        "mean": result.mean,
        "history": result.history,
        "metrics": result.metrics,
        "meta": result.meta,
    }


def main() -> None:
    """Render the forecast controls, the chart and the measured error."""
    st.title("Forecast")
    st.write(
        "Weekly filling for one Magasinstatistikk area, from River. The defaults "
        "are the configuration that won the sweep in the CA4 notebook."
    )

    defaults = dict(forecast.DEFAULT_SETTINGS)
    selected = st.session_state.get("selected_area", "")
    area_default = selected if selected in AREAS else forecast.DEFAULT_AREA
    if selected in WATER_AREAS:
        # Water-group forecasts are not offered; the page still has to say
        # which series the user is looking at.
        st.caption(
            f"The map selection **{selected}** is a water group; this page "
            f"forecasts electricity area **{area_default}** (EL), not the VASS group."
        )

    controls, preview = st.columns([1, 2])

    with controls:
        area = st.selectbox("Area", options=AREAS, index=AREAS.index(area_default))
        model = st.radio("Model", options=forecast.MODELS, index=forecast.MODELS.index(defaults["model"]))
        history = st.slider("History (weeks)", 104, 1040, int(defaults["history_weeks"]), step=52)
        horizon = st.slider("Horizon (months)", 1, 12, int(defaults["horizon_months"]))
        sources = st.multiselect(
            "Data sources",
            options=list(forecast.SOURCES),
            default=list(defaults["sources"]),
            help="A source contributes all of its variables; weather and rates are "
            "coverage-checked, and missing weeks are skipped and reported.",
        )
        lags = tuple(defaults["lags"])
        if model == "lag":
            lags = tuple(
                st.multiselect(
                    "Target lags [weeks]",
                    options=list(range(1, 53)),
                    default=list(defaults["lags"]),
                    help="Lags of the target used by the lag model, one feature per lag.",
                )
            ) or tuple(defaults["lags"])
        order = defaults["snarimax_order"]
        if model == "snarimax":
            p, d, q, m, sp = st.columns(5)
            order = (
                p.number_input("p", 0, 3, int(order[0])),
                d.number_input("d", 0, 2, int(order[1])),
                q.number_input("q", 0, 3, int(order[2])),
                m.number_input("m", 1, 52, int(order[3]), step=13,
                               help="Season length in weeks; 52 is annual."),
                sp.number_input("sp", 0, 3, int(order[4]),
                                help="Seasonal AR order. 0 removes the seasonal term."),
            )

    as_of = st.session_state.get("selected_week")
    try:
        payload = _run(
            area, model, history, horizon, tuple(sources), lags, tuple(order), as_of
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        st.error(f"Could not fit that configuration: {exc}")
        st.stop()

    history_series: pd.Series = payload["history"]
    mean = payload["mean"]
    index: pd.DatetimeIndex = payload["index"]
    metrics = payload["metrics"]

    with preview:
        figure = go.Figure()
        recent = history_series.iloc[-156:]
        figure.add_trace(
            go.Scatter(x=recent.index, y=recent.to_numpy(), name="observed", mode="lines")
        )
        figure.add_trace(
            go.Scatter(
                x=index,
                y=mean,
                name="forecast",
                mode="lines+markers",
                line={"width": 3},
            )
        )
        figure.add_vline(x=index[0], line_dash="dash", line_color="#888888")

        # The task asks for a Plotly animation: pressing Play grows the forecast
        # week by week, so the horizon is visible rather than just stated.
        figure.frames = [
            go.Frame(
                name=str(step),
                traces=[1],
                data=[
                    go.Scatter(
                        x=index[: step + 1],
                        y=mean[: step + 1],
                        mode="lines+markers",
                        line={"width": 3},
                    )
                ],
            )
            for step in range(len(index))
        ]
        figure.update_layout(
            height=520,
            margin={"l": 10, "r": 10, "t": 30, "b": 10},
            yaxis_title="% of capacity",
            title=f"{area}: {len(index)} weeks ahead ({model})",
            legend={"orientation": "h"},
            updatemenus=[
                {
                    "type": "buttons",
                    "showactive": False,
                    "x": 1.0,
                    "xanchor": "right",
                    "y": 1.15,
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {"duration": 220, "redraw": True},
                                    "fromcurrent": True,
                                },
                            ],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}],
                        },
                    ],
                }
            ],
        )
        st.plotly_chart(figure, width="stretch")

    cols = st.columns(4)
    cols[0].metric("MAE", f"{metrics.get('mae_pct_points', float('nan')):.2f} pct")
    cols[1].metric("RMSE", f"{metrics.get('rmse_pct_points', float('nan')):.2f} pct")
    cols[2].metric("Bias", f"{metrics.get('bias_pct_points', float('nan')):+.2f} pct")
    cols[3].metric("Scored weeks", str(metrics.get("scored_weeks", 0)))

    with st.expander("What was fitted, and on what"):
        st.json(payload["meta"])
        st.write(
            "`training_rows` counts the weeks the model could actually learn "
            "from; `exog_last_observation` shows how far the covariates reach. "
            "A weather run whose covariate ends before the target is still "
            "valid, but the last weeks carry no weather information."
        )


if __name__ == "__main__":
    main()
