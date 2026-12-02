"""Forecast page: the River model from ``src/utils/forecast.py`` with controls.

Everything the task asks to be selectable is selectable here: the model, its
parameters (ARIMA order, lags), the training window, the horizon, and which data
sources feed the exogenous block. The defaults come from the measured sweep in
``DEFAULT_SETTINGS``; the page never invents its own.
"""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

from src.utils import forecast

AREAS = ("NO1", "NO2", "NO3", "NO4", "NO5")
WATER_AREAS = ("East", "West", "North")

# Display labels for the model's identifiers. The values stay ``lag`` and
# ``snarimax`` so the module's contract (and the tests) are unchanged.
MODEL_LABELS = {
    "lag": "Lag regression",
    "snarimax": "Seasonal ARIMAX",
}
SOURCE_LABELS = {
    "magasin": "Reservoir",
    "weather": "Weather",
    "rates": "Rates",
}


@st.cache_data(show_spinner="Fitting the forecast...", ttl=3600)
def _run(
    area: str,
    model: str,
    history_weeks: int,
    horizon_months: int,
    sources: tuple[str, ...],
    lags: tuple[int, ...],
    order: tuple[int, int, int, int, int],
    as_of: str | None,
) -> dict:
    """Run one forecast and hand back plain data the cache can pickle.

    The chart and the tiles must describe the same path, so the one-step
    ``with_metrics`` score is switched off and the score comes from
    :func:`forecast.multi_step_backtest`: rolling origins over the horizon that
    is actually drawn, computed on the clamped path.
    """
    horizon_weeks = max(1, int(round(horizon_months * forecast.WEEKS_PER_MONTH)))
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
        with_metrics=False,
    )
    score = forecast.multi_step_backtest(
        area,
        model=model,
        history_weeks=history_weeks,
        horizon_weeks=horizon_weeks,
        sources=sources,
        exog=None,
        lags=lags,
        snarimax_order=order,
        as_of=as_of,
    )
    return {
        "index": result.index,
        "mean": result.mean,
        "history": result.history,
        "metrics": score,
        "meta": result.meta,
    }


def main() -> None:
    """Render the forecast controls, the chart and the measured error."""
    st.title("Forecast")
    st.write(
        "A River model forecasts weekly reservoir filling for one price area. "
        "The controls start at the configuration that won the CA4 sweep."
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
    elif selected in ("NO", "NO0"):
        # The country map mode selects the national aggregate, which has no
        # forecast of its own; say which series is actually being fitted.
        st.caption(
            f"The map selection **{selected}** is the national aggregate; this "
            f"page forecasts electricity area **{area_default}** (EL), not the "
            "country series."
        )

    controls, preview = st.columns([1, 2])

    with controls:
        area = st.selectbox(
            "Area",
            options=AREAS,
            index=AREAS.index(area_default),
            format_func=lambda value: f"{value} (price area)",
        )
        model = st.radio(
            "Model",
            options=forecast.MODELS,
            index=forecast.MODELS.index(defaults["model"]),
            format_func=lambda value: MODEL_LABELS.get(value, value),
        )
        history = st.slider(
            "History [weeks]",
            104,
            1040,
            int(defaults["history_weeks"]),
            step=52,
            help="Training window ending at the forecast origin. 156 weeks = 3 years.",
        )
        horizon = st.slider(
            "Horizon [months]",
            1,
            12,
            int(defaults["horizon_months"]),
            help="One month is 52/12 ≈ 4.33 weeks; the chart title gives the exact weeks.",
        )
        sources = st.multiselect(
            "Data sources",
            options=list(forecast.SOURCES),
            default=list(defaults["sources"]),
            format_func=lambda value: SOURCE_LABELS.get(value, value),
            help="A source contributes all of its variables; weather and rates are "
            "coverage-checked. SNARIMAX learns an uncovered week without "
            "covariates and reports the last cover; the lag model skips it.",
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
            st.caption(
                "Seasonal order: p, d, q, m (season length in weeks), sp "
                "(seasonal AR order)."
            )
            p, d, q, m, sp = st.columns(5)
            order = (
                p.number_input("p", 0, 3, int(order[0]), help="AR order."),
                d.number_input("d", 0, 2, int(order[1]), help="Differencing order."),
                q.number_input("q", 0, 3, int(order[2]), help="MA order."),
                m.number_input(
                    "m", 1, 52, int(order[3]), step=13,
                    help="Season length in weeks; 52 is annual.",
                ),
                sp.number_input(
                    "sp", 0, 3, int(order[4]),
                    help="Seasonal AR order. 0 removes the seasonal term.",
                ),
            )

    as_of = st.session_state.get("selected_week")
    try:
        payload = _run(
            area, model, history, horizon, tuple(sources), lags, order, as_of
        )
    except (forecast.UnstableForecastError, ValueError) as exc:
        # A divergent path or a window too short to score: the message names the
        # setting to change, so show it and draw neither chart nor tiles.
        st.error(str(exc))
        st.stop()
    except (KeyError, FileNotFoundError) as exc:
        st.error(f"Could not fit that configuration: {exc}")
        st.stop()

    history_series: pd.Series = payload["history"]
    mean = payload["mean"]
    index: pd.DatetimeIndex = payload["index"]
    metrics = payload["metrics"]
    horizon_weeks = int(metrics.get("horizon_weeks", len(index)))

    with preview:
        figure = go.Figure()
        recent = history_series.iloc[-156:]
        figure.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent.to_numpy(),
                name="observed",
                mode="lines",
                line={"color": plot_theme.PRIMARY, "width": 2},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=index,
                y=mean,
                name="forecast",
                mode="lines+markers",
                line={"color": plot_theme.ACCENT, "width": 3},
            )
        )
        figure.add_vline(x=index[0], line_dash="dash", line_color=plot_theme.NEUTRAL)

        # The task asks for a Plotly animation: pressing Play grows the forecast
        # week by week, so the horizon is visible rather than just stated. The
        # frame carries the forecast colour explicitly; an unstyled frame trace
        # would fall back to the first colour in the template mid-animation.
        figure.frames = [
            go.Frame(
                name=str(step),
                traces=[1],
                data=[
                    go.Scatter(
                        x=index[: step + 1],
                        y=mean[: step + 1],
                        mode="lines+markers",
                        name="forecast",
                        line={"color": plot_theme.ACCENT, "width": 3},
                    )
                ],
            )
            for step in range(len(index))
        ]
        figure.update_layout(
            height=540,
            margin={"l": 10, "r": 10, "t": 96, "b": 10},
            title={
                "text": f"{area}: {len(index)} weeks ahead · "
                f"{MODEL_LABELS.get(model, model)}"
            },
            xaxis_title="Week ending",
            yaxis_title="% of capacity",
            legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "right",
                    "showactive": False,
                    "x": 1.0,
                    "xanchor": "right",
                    "y": 1.02,
                    "yanchor": "bottom",
                    "bgcolor": plot_theme.surface(),
                    "bordercolor": plot_theme.border(),
                    "font": {
                        "color": plot_theme.ink(),
                        "family": plot_theme.FONT_FAMILY,
                        "size": 12,
                    },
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

        meta = payload["meta"]
        last = meta.get("last_observation")
        as_of = meta.get("as_of")
        if last:
            origin = f"Forecast origin: {last}"
            origin += (
                f" (week ending {as_of} chosen on the map)."
                if as_of
                else " (latest observation)."
            )
            st.caption(
                f"{origin} Dashed line marks the last observation; the orange "
                "path is the forecast."
            )

        clamped = int(meta.get("clamped_weeks", 0) or 0)
        raw_min = meta.get("raw_min_pct")
        raw_max = meta.get("raw_max_pct")
        if clamped > 0 and raw_min is not None and raw_max is not None:
            st.caption(
                f"{clamped} of {horizon_weeks} weeks clamped to [0, 100]; "
                f"raw range {raw_min:.1f} % to {raw_max:.1f} %"
            )

    cols = st.columns(4)
    mae = metrics.get("mae_pct_points")
    rmse = metrics.get("rmse_pct_points")
    bias = metrics.get("bias_pct_points")
    if any(
        value is None or not math.isfinite(float(value)) for value in (mae, rmse, bias)
    ):
        st.error("Score unavailable for this configuration; no error tile is shown.")
    else:
        cols[0].metric(
            f"{horizon_weeks}-week MAE",
            f"{mae:.2f} pct",
            help="Mean absolute error in percentage points of capacity over the backtest.",
        )
        cols[1].metric(
            f"{horizon_weeks}-week RMSE",
            f"{rmse:.2f} pct",
            help="Root mean squared error, same units as the MAE.",
        )
        cols[2].metric(
            "Bias",
            f"{bias:+.2f} pct",
            help=(
                f"Mean signed error over the same {horizon_weeks} weeks; a positive "
                "value means the forecast runs high."
            ),
        )
        cols[3].metric(
            "Scored weeks",
            f"{metrics.get('scored_weeks', 0):,}",
            help="Weeks in the rolling-origin backtest behind these tiles.",
        )

    with st.expander("What was fitted, and on what"):
        meta = payload["meta"]
        display = dict(meta)
        for key in ("raw_min_pct", "raw_max_pct"):
            if isinstance(display.get(key), float):
                display[key] = round(display[key], 2)
        st.write(
            f"Trained on **{meta.get('training_rows', 0):,}** weeks; the forecast "
            f"starts after **{meta.get('last_observation')}** and covers "
            f"**{meta.get('horizon_weeks')}** weeks."
        )
        st.json(display)
        st.write(
            "`training_rows` counts the weeks the model could actually learn "
            "from; `exog_last_observation` shows how far the covariates reach. "
            "A weather run whose covariate ends before the target is still "
            "valid, but the last weeks carry no weather information."
        )


if __name__ == "__main__":
    main()
