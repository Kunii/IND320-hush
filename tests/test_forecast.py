"""Tests for the CA4 weekly filling forecast (no network, no API calls)."""

from __future__ import annotations

import inspect
from typing import cast

import numpy as np
import pandas as pd
import pytest

from src.utils import forecast

AS_OF = "2026-06-14"
"""A week-ending date well inside the history, so an `as_of` run can be compared."""


@pytest.fixture
def fast_fit(monkeypatch):
    """One fitting pass instead of 500 for tests that assert control flow.

    ``LAG_EPOCHS`` is 500 ordered River passes, so one 156-week fit costs about
    0.15 s and a three-fold backtest fits 78 of them (~13 s). The tests using
    this fixture never read a fitted value: they assert which weeks were
    scored, which covariate row was passed, or how a table is assembled, so the
    other 499 passes buy nothing. Numerical regressions keep the shipped fit.
    """
    monkeypatch.setattr(forecast, "LAG_EPOCHS", 1)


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


def test_snarimax_accepts_the_104_week_minimum():
    """The seasonal model needs no lag warmup, so 104 weeks is 104 rows."""
    result = forecast.forecast_filling(
        "NO3",
        model="snarimax",
        sources=("magasin",),
        history_weeks=104,
        with_metrics=False,
    )

    assert len(result.mean) == 26
    assert result.meta["training_rows"] == 104


def test_lag_history_must_cover_the_lag_warmup():
    """104 weeks with a 52-week lag leaves 52 rows; name the history needed."""
    with pytest.raises(ValueError, match="at least 156 history weeks"):
        forecast.forecast_filling(
            "NO3",
            model="lag",
            sources=("magasin",),
            history_weeks=104,
            with_metrics=False,
        )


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
    assert meta["training_rows"] == 1200, "SNARIMAX learns every target week"
    assert meta["exog_last_observation"] is not None
    exog = forecast._exogenous(
        ("weather",), cast(pd.DatetimeIndex, result.history.index), area="NO3"
    )
    assert bool(exog["temperature"].isna().any()), (
        "the 1,200-week window reaches before the weather cover"
    )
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
    assert result.meta["training_rows"] == result.meta["history_weeks_effective"]


def test_empty_exog_selects_no_variables():
    result = forecast.forecast_filling(
        "NO3", sources=("magasin", "weather"), history_weeks=1200, exog=(),
        with_metrics=False,
    )
    assert result.meta["exog"] == ()
    assert result.meta["training_rows"] == result.meta["history_weeks_effective"]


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


def test_backtest_reports_a_window_of_errors(fast_fit):
    metrics = forecast.backtest(
        model="lag", sources=("magasin",), exog=(), history_weeks=200, window_weeks=26
    )
    assert metrics["scored_weeks"] == 26
    assert metrics["mae_pct_points"] > 0
    assert metrics["rmse_pct_points"] >= metrics["mae_pct_points"]


def test_three_folds_score_exactly_seventy_eight_weeks(fast_fit):
    for history in (156, 260):
        metrics = forecast.backtest(
            model="lag", sources=("magasin",), exog=(), history_weeks=history,
            horizon_months=1.0, folds=3,
        )
        assert metrics["windows"] == 3
        assert metrics["scored_weeks"] == 78


def test_each_origin_trains_on_exactly_the_requested_history(monkeypatch, fast_fit):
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


def test_the_lag_backtest_predicts_with_the_scored_weeks_covariate(monkeypatch, fast_fit):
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

    def spy(series, horizon, order, exog=None, future_exog=None, clamp=True):
        seen.append(None if future_exog is None else [dict(row) for row in future_exog])
        return real(series, horizon, order, exog, future_exog=future_exog, clamp=clamp)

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


def test_a_missing_covariate_week_keeps_the_target_stream_contiguous(monkeypatch):
    """A covariate gap must not hand SNARIMAX a multi-week change as ``y-1``.

    ``_snarimax_forecast`` used to drop a week whose covariate row was
    incomplete. SNARIMAX differences consecutive ``learn_one`` calls, so the next
    value became a multi-week change labelled as a one-week one: on the committed
    snapshot a four-week hole in the covariate turned a 2.97-point weekly change
    into a 16.47-point "weekly" one and moved the 26-week path end by 14 points.
    The target must stay contiguous; only the covariates may be dropped.
    """
    seen: list[tuple[float, dict[str, float] | None]] = []
    real = forecast.time_series.SNARIMAX

    class Recorder(real):  # type: ignore[misc, valid-type]
        def learn_one(self, y, x=None):
            seen.append((float(y), None if x is None else dict(x)))
            return super().learn_one(y, x=x)

    monkeypatch.setattr(forecast.time_series, "SNARIMAX", Recorder)

    index = pd.date_range("2021-01-03", periods=80, freq="W-SUN")
    values = 60 + 10 * np.sin(np.arange(80) * 2 * np.pi / 52)
    series = pd.Series(values, index=index)
    exog = pd.DataFrame({"temperature": np.linspace(-5.0, 15.0, 80)}, index=index)
    exog.iloc[40:44] = np.nan

    forecast._snarimax_forecast(
        series, 3, forecast.DEFAULT_SETTINGS["snarimax_order"], exog
    )

    assert [value for value, _ in seen] == pytest.approx(list(values)), (
        "every week must reach the differencer, in order"
    )
    assert [row for _, row in seen[40:44]] == [None] * 4, "no fabricated covariates"


def test_a_deployed_forecast_holds_the_last_observed_covariate(monkeypatch):
    """Production has no future weather, so it holds the last observed row."""
    seen: list[object] = []
    real = forecast._snarimax_forecast

    def spy(series, horizon, order, exog=None, future_exog=None, **kwargs):
        seen.append(future_exog)
        return real(series, horizon, order, exog, future_exog=future_exog, **kwargs)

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


def test_multi_step_backtest_scales_with_the_horizon(fast_fit):
    metrics = forecast.multi_step_backtest(
        "NO3", model="lag", history_weeks=156, horizon_weeks=8,
        window_weeks=40, step_weeks=8,
    )
    assert metrics["horizon_weeks"] == 8
    assert metrics["origin_count"] == (40 - 8) // 8 + 1 == 5
    assert metrics["scored_weeks"] == 5 * 8


# --- Stability and clamping ---------------------------------------------------


def test_the_default_lag_fit_is_stable():
    """The fitted recursion has a fixed point; one pass of SGD did not (2.283)."""
    series = forecast.load_filling("NO3")
    window = series.iloc[-forecast.DEFAULT_HISTORY_WEEKS :]
    lags = forecast.DEFAULT_SETTINGS["lags"]
    exog = forecast._select_exog(
        forecast._exogenous(("magasin",), window.index, area="NO3"), ("magasin",), ()
    )
    scaler, model = forecast._fit_lag(window, lags, exog)
    stability = forecast._lag_stability(scaler, model, lags)

    assert stability["ar_sum"] == pytest.approx(0.876, abs=5e-3), "was 2.283"
    assert stability["spectral_radius"] == pytest.approx(0.9974, abs=5e-3), "was 1.0429"
    # Marginally stable, not comfortably so: 7 of the 14 scoring windows sit above
    # 1.0 (0.9751-1.0418), so the clamp and the divergence gate are what keep a
    # path physical, not the fit's radius alone.
    assert stability["spectral_radius"] < 1.0


def test_the_default_lag_forecast_stays_physical():
    """The regression: this path fell to -203.5 % of capacity, 16 weeks negative."""
    result = forecast.forecast_filling(
        "NO3", model="lag", history_weeks=156, horizon_months=6,
        sources=("magasin",), exog=(), with_metrics=False,
    )
    assert result.mean.min() >= 0.0
    assert result.mean.max() <= 100.0
    assert result.meta["clamped_weeks"] == 0, "the converged fit needs no clamp here"

    metrics = forecast.multi_step_backtest(
        "NO3", model="lag", history_weeks=156, horizon_weeks=26
    )
    assert metrics["origin_count"] == 14
    assert metrics["mae_pct_points"] < 100, "was 2644.99 with the one-pass fit"


def test_a_diverged_lag_fit_is_refused_rather_than_clamped():
    """NO2 / 1040 weeks / 52 lags reached -1.8e202; 26 weeks of 0 % would lie."""
    with pytest.raises(forecast.UnstableForecastError) as caught:
        forecast.forecast_filling(
            "NO2", model="lag", history_weeks=1040, lags=tuple(range(1, 53)),
            sources=("magasin",), exog=(), with_metrics=False,
        )
    message = str(caught.value)
    assert "numerically unstable" in message.lower()
    assert "NO2" in message
    assert "history_weeks=1040" in message
    assert isinstance(caught.value, ValueError), "callers catch ValueError"


def test_the_divergence_gate_and_the_clamp_agree_on_the_cutoff():
    context = {"area": "NO9", "model": "lag"}
    for raw in (float("nan"), float("inf"), -1000.5, 1e12):
        with pytest.raises(forecast.UnstableForecastError):
            forecast._clamp_path([50.0, raw], context)

    path = forecast._clamp_path([-3.0, 50.0, 102.0], context)
    assert path.clamped_weeks == 2
    np.testing.assert_allclose(path.values, [0.0, 50.0, 100.0])
    assert path.raw_min_pct == pytest.approx(-3.0)
    assert path.raw_max_pct == pytest.approx(102.0)


def test_every_forecast_carries_the_clamp_it_applied():
    for model in ("lag", "snarimax"):
        result = forecast.forecast_filling(
            "NO3", model=model, history_weeks=156, horizon_months=6,
            sources=("magasin",), exog=(), with_metrics=False,
        )
        meta = result.meta
        assert meta["clamped_weeks"] == 0
        assert meta["raw_min_pct"] == pytest.approx(float(result.mean.min()))
        assert meta["raw_max_pct"] == pytest.approx(float(result.mean.max()))
        assert meta["raw_min_pct"] <= meta["raw_max_pct"]


def test_the_lag_forecast_is_deterministic():
    first = forecast.forecast_filling(
        "NO3", model="lag", history_weeks=156, horizon_months=6,
        sources=("magasin",), exog=(), with_metrics=False,
    )
    second = forecast.forecast_filling(
        "NO3", model="lag", history_weeks=156, horizon_months=6,
        sources=("magasin",), exog=(), with_metrics=False,
    )
    np.testing.assert_array_equal(first.mean, second.mean)
    assert first.meta["raw_min_pct"] == second.meta["raw_min_pct"]


def test_backtest_and_the_forecast_share_one_fit(monkeypatch, fast_fit):
    """No hidden second model: neither caller overrides the fit."""
    assert list(inspect.signature(forecast._fit_lag).parameters) == [
        "series", "lags", "exog"
    ], "the fit takes no per-caller settings"

    calls: list[dict[str, object]] = []
    real = forecast._fit_lag

    def spy(series, lags, exog, **kwargs):
        calls.append(dict(kwargs))
        return real(series, lags, exog, **kwargs)

    monkeypatch.setattr(forecast, "_fit_lag", spy)
    metrics = forecast.backtest(
        model="lag", sources=("magasin",), exog=(), history_weeks=156,
        horizon_months=0.25, window_weeks=3,
    )
    forecast.forecast_filling(
        "NO3", model="lag", history_weeks=156, horizon_months=1.0,
        sources=("magasin",), exog=(), with_metrics=False,
    )
    assert metrics["scored_weeks"] == 3
    assert len(calls) == 4, "three one-step origins plus the deployed fit"
    assert all(option == {} for option in calls), calls


def test_the_one_step_lag_score_uses_the_shipped_fit():
    """It moved with the fit (9.8048 -> 1.555); that is the point, not a drift."""
    metrics = forecast.backtest(
        model="lag", sources=("magasin",), exog=(), history_weeks=156,
        horizon_months=1.0, folds=3,
    )
    assert metrics["scored_weeks"] == 78
    assert metrics["mae_pct_points"] == pytest.approx(1.555, abs=1e-3)


def test_multi_step_backtest_as_of_stops_before_its_own_horizon(fast_fit):
    metrics = forecast.multi_step_backtest(
        "NO3", model="lag", history_weeks=156, horizon_weeks=26, as_of=AS_OF
    )
    origins = pd.DatetimeIndex(metrics["origins"])
    truncated = forecast.load_filling("NO3").loc[: pd.Timestamp(AS_OF)]

    assert metrics["origin_count"] == 14
    assert origins[-1] == truncated.index[-26], "the scored block ends at as_of"
    assert pd.Timestamp(AS_OF) - origins[-1] == pd.Timedelta(weeks=25)
    assert metrics["min_as_of"] == metrics["origins"][0]
    assert pd.Timestamp(metrics["min_as_of"]) == origins[0]
    assert origins[0] < forecast.load_filling("NO3").index[-78], "shifts 25 weeks earlier"


def test_a_short_training_window_is_refused_not_shortened():
    """Every origin here would have to train on fewer than the named 1650 weeks."""
    with pytest.raises(ValueError, match="less than 1650 weeks"):
        forecast.multi_step_backtest(
            "NO3", model="lag", history_weeks=1650, window_weeks=78,
            horizon_weeks=26,
        )


# --- Sweep -------------------------------------------------------------------


def test_sweep_measures_the_snarimax_order_it_is_given(monkeypatch):
    """`sweep` builds the table DEFAULT_SETTINGS comes from, so it must be able
    to vary the order that defines the model, not only the window.

    The order was hard-wired to the default: every `snarimax` row of the sweep
    measured `DEFAULT_SETTINGS["snarimax_order"]` whatever the caller wanted, so
    the sweep could not have found the order it ships.
    """
    seen: list[object] = []

    def spy(**kwargs):
        seen.append(kwargs.get("snarimax_order"))
        return {
            "mae_pct_points": 1.0,
            "rmse_pct_points": 1.0,
            "mae_relative_pct": 1.0,
            "scored_weeks": 1,
            "windows": 1,
        }

    monkeypatch.setattr(forecast, "backtest", spy)
    forecast.sweep(
        models=("snarimax",),
        histories=(156,),
        sources=(("magasin",),),
        horizon_months=1.0,
        snarimax_order=(0, 1, 0, 52, 1),
    )

    assert seen == [(0, 1, 0, 52, 1)]


def test_sweep_is_sorted_and_labelled(monkeypatch):
    """The table assembly is the unit here; the backtest is scored elsewhere."""
    measured = {
        "mae_pct_points": 1.5,
        "rmse_pct_points": 2.0,
        "mae_relative_pct": 3.0,
        "scored_weeks": 78,
        "windows": 3,
    }
    monkeypatch.setattr(forecast, "backtest", lambda **kwargs: dict(measured))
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
