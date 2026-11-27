"""Tests for the CA4 weekly filling forecast (no network, no API calls)."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from src.utils import forecast

AS_OF = "2026-06-14"
"""A week-ending date well inside the history, so an `as_of` run can be compared."""


# --- Series -----------------------------------------------------------------


def test_load_filling_is_weekly_percent():
    series = forecast.load_filling("NO3")
    assert isinstance(series.index, pd.DatetimeIndex)
    assert series.index.is_monotonic_increasing
    assert (series.index.day_name() == "Sunday").all()
    assert series.index.to_series().diff().dropna().dt.days.eq(7).all()
    assert series.between(0, 100).all(), "filling is a percentage of capacity"
    assert series.name == "EL3_fill_pct"


def test_load_filling_accepts_name_and_number():
    named = forecast.load_filling("NO3")
    numbered = forecast.load_filling("3")
    pd.testing.assert_series_equal(named, numbered)


def test_load_filling_rejects_an_unknown_area():
    with pytest.raises(ValueError):
        forecast.load_filling("NO9")


# --- Configuration -----------------------------------------------------------


def test_defaults_come_from_the_measured_setting():
    """156 is the measured winner; the constants and the defaults must agree."""
    assert forecast.DEFAULT_SETTINGS["history_weeks"] == 156
    assert forecast.DEFAULT_HISTORY_WEEKS == forecast.DEFAULT_SETTINGS["history_weeks"]
    for function in (
        forecast.forecast_filling,
        forecast.backtest,
        forecast.multi_step_backtest,
    ):
        default = inspect.signature(function).parameters["history_weeks"].default
        assert default == forecast.DEFAULT_HISTORY_WEEKS, function.__name__


def test_a_source_declares_the_variables_it_contributes():
    assert forecast.EXOGENOUS_BY_SOURCE == {
        "weather": ("temperature", "precipitation"),
        "rates": ("eur_nok",),
    }


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        forecast.forecast_filling("NO3", model="prophet")


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="Unknown sources"):
        forecast.forecast_filling("NO3", sources=("magasin", "moonphase"))


def test_quantile_intervals_are_not_claimed():
    with pytest.raises(NotImplementedError):
        forecast.forecast_filling("NO3", quantiles=(0.1, 0.9))


def test_short_history_is_rejected():
    with pytest.raises(ValueError, match="usable weeks"):
        forecast.forecast_filling("NO3", sources=("magasin",), history_weeks=60, exog=())


# --- Weather by area ---------------------------------------------------------


def test_the_weather_block_follows_the_area():
    """NO1 and NO3 read different points, so they cannot share a covariate."""
    index = pd.date_range("2024-01-07", "2024-12-29", freq="W-SUN")
    no1 = forecast._exogenous(("weather",), index, area="NO1")
    no3 = forecast._exogenous(("weather",), index, area="NO3")

    assert list(no1.columns) == ["temperature", "precipitation"]
    assert no1.notna().all().all() and no3.notna().all().all()
    assert not np.allclose(no1["temperature"], no3["temperature"])
    assert not np.allclose(no1["precipitation"], no3["precipitation"])
    assert float((no1["temperature"] - no3["temperature"]).abs().max()) > 0.5


def test_forecast_and_backtest_ask_for_the_selected_area_weather(monkeypatch):
    seen: list[str] = []
    real = forecast._exogenous

    def spy(sources, index, area=forecast.DEFAULT_AREA):
        seen.append(area)
        return real(sources, index, area=area)

    monkeypatch.setattr(forecast, "_exogenous", spy)
    forecast.forecast_filling(
        "NO1", sources=("magasin",), history_weeks=200, exog=(), with_metrics=False
    )
    forecast.backtest(
        area="NO1", model="lag", sources=("magasin",), exog=(), history_weeks=200,
        window_weeks=2,
    )
    assert seen == ["NO1", "NO1"]


# --- Forecast shape ----------------------------------------------------------


def test_horizon_months_convert_to_weeks():
    result = forecast.forecast_filling(
        "NO3", sources=("magasin",), history_weeks=200, horizon_months=6,
        exog=(), with_metrics=False,
    )
    assert len(result.index) == round(6 * 52 / 12)
    assert result.meta["horizon_weeks"] == round(6 * 52 / 12)
    gaps = result.index.to_series().diff().dropna().dt.days.unique()
    assert list(gaps) == [7], "forecast weeks stay on the weekly grid"
    assert result.index[0] > result.history.index[-1]


def test_forecast_is_deterministic():
    first = forecast.forecast_filling(
        "NO3", sources=("magasin",), history_weeks=200, exog=(), with_metrics=False
    )
    second = forecast.forecast_filling(
        "NO3", sources=("magasin",), history_weeks=200, exog=(), with_metrics=False
    )
    np.testing.assert_allclose(first.mean, second.mean)


def test_weather_source_reports_its_coverage():
    """A 1,200-week request cannot use weather back to 1995, and meta says so."""
    result = forecast.forecast_filling(
        "NO3", sources=("magasin", "weather"), history_weeks=1200,
        exog=("temperature",), with_metrics=False,
    )
    meta = result.meta
    assert meta["history_weeks_effective"] == 1200
    assert meta["training_rows"] < meta["history_weeks_effective"]
    assert meta["exog_last_observation"] is not None
    assert meta["last_observation"] == str(result.history.index[-1].date())


# --- As-of -------------------------------------------------------------------


def test_as_of_truncates_the_target_and_moves_the_origin():
    latest = forecast.forecast_filling(
        "NO3", sources=("magasin",), exog=(), with_metrics=False
    )
    earlier = forecast.forecast_filling(
        "NO3", sources=("magasin",), exog=(), as_of=AS_OF, with_metrics=False
    )

    assert latest.meta["as_of"] is None
    assert earlier.meta["as_of"] == AS_OF
    assert earlier.meta["last_observation"] == AS_OF
    assert earlier.history.index.max() == pd.Timestamp(AS_OF)
    assert earlier.meta["last_observation"] != latest.meta["last_observation"]
    assert earlier.index[0] > pd.Timestamp(AS_OF), "never forecasts a week it has seen"
    assert earlier.index[0] == pd.Timestamp(AS_OF) + pd.Timedelta(weeks=1)
    assert len(earlier.history) == forecast.DEFAULT_HISTORY_WEEKS


def test_as_of_metrics_use_only_the_truncated_series():
    earlier = forecast.forecast_filling(
        "NO3", sources=("magasin",), exog=(), as_of=AS_OF, horizon_months=1.0
    )
    truncated = forecast.load_filling("NO3").loc[: pd.Timestamp(AS_OF)]
    direct = forecast.backtest(
        truncated, model="snarimax", sources=("magasin",), exog=(),
        history_weeks=forecast.DEFAULT_HISTORY_WEEKS, horizon_months=1.0, folds=3,
    )
    assert earlier.metrics["scored_weeks"] == direct["scored_weeks"] == 78
    assert earlier.metrics["mae_pct_points"] == pytest.approx(direct["mae_pct_points"])


def test_as_of_after_the_data_uses_every_observation():
    result = forecast.forecast_filling(
        "NO3", sources=("magasin",), exog=(), as_of="2030-01-01", with_metrics=False
    )
    last = forecast.load_filling("NO3").index.max()
    assert result.meta["as_of"] == "2030-01-01"
    assert result.meta["last_observation"] == str(last.date())


def test_as_of_before_the_first_observation_is_rejected():
    with pytest.raises(ValueError, match="before the first observation"):
        forecast.forecast_filling("NO3", as_of="1990-01-01", with_metrics=False)


# --- Source and variable selection -------------------------------------------


def test_a_source_brings_all_of_its_variables():
    result = forecast.forecast_filling(
        "NO3", sources=("magasin", "weather"), history_weeks=1200, with_metrics=False
    )
    assert result.meta["exog"] == ("temperature", "precipitation")
    assert result.meta["exog_requested"] is None
    assert result.meta["training_rows"] < result.meta["history_weeks_effective"] - 52


def test_empty_exog_selects_no_variables():
    result = forecast.forecast_filling(
        "NO3", sources=("magasin", "weather"), history_weeks=1200, exog=(),
        with_metrics=False,
    )
    assert result.meta["exog"] == ()
    assert result.meta["training_rows"] == 1200 - 52


def test_an_explicit_exog_list_is_respected():
    result = forecast.forecast_filling(
        "NO3", sources=("magasin", "weather"), history_weeks=500,
        exog=("temperature",), with_metrics=False,
    )
    assert result.meta["exog"] == ("temperature",)
    assert result.meta["exog_requested"] == ("temperature",)


def test_the_rates_source_contributes_its_variable():
    result = forecast.forecast_filling(
        "NO3", sources=("magasin", "rates"), history_weeks=300, with_metrics=False
    )
    assert result.meta["exog"] == forecast.EXOGENOUS_BY_SOURCE["rates"] == ("eur_nok",)
    assert result.meta["exog_last_observation"] is not None


# --- One-step scoring --------------------------------------------------------


def test_backtest_reports_a_window_of_errors():
    metrics = forecast.backtest(
        model="lag", sources=("magasin",), exog=(), history_weeks=200, window_weeks=26
    )
    assert metrics["scored_weeks"] == 26
    assert metrics["mae_pct_points"] > 0
    assert metrics["rmse_pct_points"] >= metrics["mae_pct_points"]


def test_three_folds_score_exactly_seventy_eight_weeks():
    for history in (156, 260):
        metrics = forecast.backtest(
            model="lag", sources=("magasin",), exog=(), history_weeks=history,
            horizon_months=1.0, folds=3,
        )
        assert metrics["windows"] == 3
        assert metrics["scored_weeks"] == 78


def test_each_origin_trains_on_exactly_the_requested_history(monkeypatch):
    lengths: list[int] = []
    real = forecast._fit_lag

    def spy(series, lags, exog, **kwargs):
        lengths.append(len(series))
        return real(series, lags, exog, **kwargs)

    monkeypatch.setattr(forecast, "_fit_lag", spy)
    metrics = forecast.backtest(
        model="lag", sources=("magasin",), exog=(), history_weeks=156,
        horizon_months=1.0, window_weeks=6, folds=2,
    )
    assert metrics["scored_weeks"] == 12
    assert set(lengths) == {156}, "every origin trains on the same 156 weeks"


def test_the_lag_backtest_predicts_with_the_scored_weeks_covariate(monkeypatch):
    rows: list[tuple[pd.Timestamp, dict[str, float] | None]] = []
    real = forecast._feature_row

    def spy(history, stamp, lags, exog_row):
        rows.append((stamp, None if exog_row is None else dict(exog_row)))
        return real(history, stamp, lags, exog_row)

    monkeypatch.setattr(forecast, "_feature_row", spy)
    series = forecast.load_filling("NO3")
    metrics = forecast.backtest(
        area="NO3", model="lag", sources=("magasin", "weather"), exog=None,
        history_weeks=260, horizon_months=0.25, window_weeks=3,
    )
    assert metrics["scored_weeks"] == 3

    exog_frame = forecast._exogenous(("weather",), series.index, area="NO3")
    scored = series.index[-3:]
    predictions = {stamp: row for stamp, row in rows if stamp in set(scored)}
    assert len(predictions) == 3
    for stamp, exog_row in predictions.items():
        assert exog_row is not None
        assert exog_row["temperature"] == pytest.approx(
            float(exog_frame.loc[stamp, "temperature"])
        )
        previous = float(exog_frame["temperature"].shift(1).loc[stamp])
        assert exog_row["temperature"] != pytest.approx(previous), "not last week's row"


def test_the_snarimax_backtest_predicts_with_the_scored_weeks_covariate(monkeypatch):
    seen: list[list[dict[str, float]] | None] = []
    real = forecast._snarimax_forecast

    def spy(series, horizon, order, exog=None, future_exog=None):
        seen.append(None if future_exog is None else [dict(row) for row in future_exog])
        return real(series, horizon, order, exog, future_exog=future_exog)

    monkeypatch.setattr(forecast, "_snarimax_forecast", spy)
    series = forecast.load_filling("NO3")
    metrics = forecast.backtest(
        area="NO3", model="snarimax", sources=("magasin", "weather"), exog=None,
        history_weeks=156, horizon_months=0.25, window_weeks=3,
    )
    assert metrics["scored_weeks"] == 3
    assert len(seen) == 3

    exog_frame = forecast._exogenous(("weather",), series.index, area="NO3")
    positions = range(len(series) - 3, len(series))
    for position, future in zip(positions, seen):
        assert future is not None and len(future) == 1
        assert future[0]["temperature"] == pytest.approx(
            float(exog_frame.iloc[position]["temperature"])
        )


def test_a_deployed_forecast_holds_the_last_observed_covariate(monkeypatch):
    """Production has no future weather, so it holds the last observed row."""
    seen: list[object] = []
    real = forecast._snarimax_forecast

    def spy(series, horizon, order, exog=None, future_exog=None):
        seen.append(future_exog)
        return real(series, horizon, order, exog, future_exog=future_exog)

    monkeypatch.setattr(forecast, "_snarimax_forecast", spy)
    forecast.forecast_filling(
        "NO3", sources=("magasin", "weather"), history_weeks=260,
        horizon_months=1.0, with_metrics=False,
    )
    assert seen == [None]


# --- Multi-step scoring ------------------------------------------------------


def test_multi_step_backtest_walks_fourteen_origins():
    metrics = forecast.multi_step_backtest("NO3", history_weeks=156)

    assert metrics["model"] == "snarimax"
    assert metrics["horizon_weeks"] == 26
    assert metrics["origin_count"] == 14
    assert len(metrics["per_origin_mae"]) == len(metrics["origins"]) == 14
    assert metrics["scored_weeks"] == 14 * 26 == 364
    assert metrics["mae_pct_points"] > 0
    assert metrics["rmse_pct_points"] >= metrics["mae_pct_points"]
    assert metrics["mae_pct_points"] == pytest.approx(
        float(np.mean(metrics["per_origin_mae"]))
    ), "every origin scores the same 26 weeks"

    origins = pd.DatetimeIndex(metrics["origins"])
    assert origins.is_monotonic_increasing
    assert (origins.to_series().diff().dropna().dt.days == 28).all()

    series = forecast.load_filling("NO3")
    assert origins[-1] == series.index[-26], "the newest origin still has 26 weeks to score"
    assert origins[0] == series.index[-78]


def test_multi_step_backtest_scales_with_the_horizon():
    metrics = forecast.multi_step_backtest(
        "NO3", model="lag", history_weeks=156, horizon_weeks=8,
        window_weeks=40, step_weeks=8,
    )
    assert metrics["horizon_weeks"] == 8
    assert metrics["origin_count"] == (40 - 8) // 8 + 1 == 5
    assert metrics["scored_weeks"] == 5 * 8


# --- Sweep -------------------------------------------------------------------


def test_sweep_is_sorted_and_labelled():
    frame = forecast.sweep(
        models=("lag",), histories=(156,), sources=(("magasin",),), horizon_months=1
    )
    assert list(frame.columns) == [
        "model", "history_weeks", "sources", "mae_pct_points",
        "rmse_pct_points", "mae_relative_pct", "scored_weeks", "windows",
        "seconds", "error",
    ]
    assert len(frame) == 1
    assert frame["model"].iloc[0] == "lag"
