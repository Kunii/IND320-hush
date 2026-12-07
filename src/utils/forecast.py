"""Weekly magazine-filling forecasts with River, for CA4.

The target is the Magasinstatistikk filling of one area, in percent of capacity,
forecast a few months ahead. Two models are offered, both from River:

* ``"lag"`` — :class:`river.linear_model.LinearRegression` on lagged fillings,
  week-of-year seasonality and any selected exogenous series. Multi-step forecasts
  are recursive: each prediction becomes an input for the next week.
* ``"snarimax"`` — :class:`river.time_series.SNARIMAX`, a seasonal ARIMA with a
  River regressor inside, which forecasts the whole horizon in one call.

**Why weekly.** Magasinstatistikk is published weekly, so weekly is the finest
resolution at which the target exists; interpolating it to daily or hourly would
invent the motion the model is supposed to predict. The exogenous series are
hourly, so they are aggregated to week-ending-Sunday means (temperature) and sums
(precipitation) — the same labels the reservoir series carries.

**Why sources are coverage-checked.** The shipped weather caches cover 2024 only;
the backfilled years, when present, live in ``data/cache``. A caller may ask for
ten years of history *and* a weather covariate, and the covariate may not reach
the last observation. Missing covariate weeks are never cut from the target: the
lag model skips a week whose feature row would be incomplete, while SNARIMAX
learns the target without covariates for that week. The forecast always starts
at the last target observation, and ``Forecast.meta`` records how many target
weeks were usable (``training_rows``), where the covariate ends
(``exog_last_observation``) and what was requested. A window that leaves too few
usable weeks raises instead of quietly fitting on almost nothing.

The defaults are not folklore: :func:`sweep` measures them, and
:data:`DEFAULT_SETTINGS` records the winner. The notebook re-runs that sweep and
the Streamlit page reads the same defaults.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from river import linear_model, preprocessing, time_series

from src.utils import magasin, norges_bank, weather

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"

WEEKS_PER_MONTH = 52 / 12
DEFAULT_AREA = "NO3"
DEFAULT_HORIZON_MONTHS = 6
MIN_HISTORY_WEEKS = 104
MIN_BACKTEST_WEEKS = 26

SOURCES: tuple[str, ...] = ("magasin", "weather", "rates")
MODELS: tuple[str, ...] = ("lag", "snarimax")

LAG_EPOCHS = 500
"""Ordered passes over the training rows for the ``"lag"`` fit.

River's ``LinearRegression`` optimiser is stochastic gradient descent, so a
single pass over ~100 rows stops far from the least-squares solution. Measured
at 40 origins, 26-week MAE falls 18.666 -> 18.334 -> 18.183 for 100 / 250 / 500
passes, so the fit is run to convergence. The passes are in time order with no
shuffle, which keeps the fit deterministic and reproduces the 2026-11-28
measurement (raw AR sum 0.876, companion radius 0.9974 — marginally stable, see
:func:`_lag_stability`).
"""

CLAMP_BOUNDS: tuple[float, float] = (0.0, 100.0)
"""The physically possible range of the target: percent of registered capacity."""

UNSTABLE_LIMIT_PCT = 1000.0
"""Raw predictions beyond this many percent of capacity are refused, not clamped.

Ten times the physical range and five times the worst mild overshoot measured on
the 1,664-week snapshot (203 %), so a legitimate path can never reach it while a
diverged recursion (NO2 / 1040 weeks / 52 lags reaches -1.8e202) always does.
Clamping such a path would draw 26 weeks of 0.0 %, a plausible-looking false
chart; :class:`UnstableForecastError` names the configuration instead.
"""


class UnstableForecastError(ValueError):
    """A forecast whose raw arithmetic diverged and must not be drawn.

    Raised instead of clamping when a raw prediction is non-finite or lies
    beyond ``UNSTABLE_LIMIT_PCT``: past that point the numbers are an artefact of
    an unstable fit, not a filling. The message names the area and settings so
    the caller can say what to change.
    """


@dataclass(frozen=True)
class ClampedPath:
    """A forecast path with the clamp it went through.

    ``values`` is the path the caller should draw and score. ``clamped_weeks``
    counts the steps the clamp actually moved, and ``raw_min_pct`` /
    ``raw_max_pct`` are the extremes *before* clamping, so a caption can say how
    far the raw model reached. It behaves enough like an array (``len``,
    indexing, iteration, ``np.asarray``) that callers which only need the values
    keep working.
    """

    values: np.ndarray
    clamped_weeks: int = 0
    raw_min_pct: float | None = None
    raw_max_pct: float | None = None

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        values = np.asarray(self.values, dtype=dtype)
        return values.copy() if copy else values

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, key: Any) -> Any:
        return self.values[key]

    def __iter__(self):
        return iter(self.values)


def _settings_text(context: dict[str, Any] | None) -> str:
    """``k=v`` list for an error message, empty when no context was given."""
    if not context:
        return "settings not supplied"
    return ", ".join(f"{key}={value}" for key, value in context.items())


def _reject_unstable(value: float, context: dict[str, Any] | None) -> None:
    """Raise :class:`UnstableForecastError` if ``value`` is not a filling."""
    if np.isfinite(value) and abs(value) <= UNSTABLE_LIMIT_PCT:
        return
    area = "unknown" if not context else context.get("area", "unknown")
    model = "unknown" if not context else context.get("model", "unknown")
    raise UnstableForecastError(
        f"Numerically unstable {model} forecast for area {area}: the raw "
        f"prediction of {value!r} % of capacity is outside "
        f"+/-{UNSTABLE_LIMIT_PCT:g} % ({_settings_text(context)}). Shorten "
        "history_weeks, use fewer or shorter lags, or choose another model."
    )


def _clamp_path(
    raw: Sequence[float], context: dict[str, Any] | None = None
) -> ClampedPath:
    """Clamp a whole raw path to :data:`CLAMP_BOUNDS`, refusing divergence."""
    values = np.asarray(raw, dtype=float)
    for value in values:
        _reject_unstable(float(value), context)
    clamped = np.clip(values, *CLAMP_BOUNDS)
    if values.size == 0:
        return ClampedPath(values=clamped)
    return ClampedPath(
        values=clamped,
        clamped_weeks=int(np.count_nonzero(clamped != values)),
        raw_min_pct=float(values.min()),
        raw_max_pct=float(values.max()),
    )


EXOGENOUS_BY_SOURCE: dict[str, tuple[str, ...]] = {
    "weather": ("temperature", "precipitation"),
    "rates": ("eur_nok",),
}
"""Covariate columns each source contributes.

A selection of sources is a selection of variables: ``exog=None`` takes every
variable of the selected sources, ``exog=()`` takes none, and an explicit list is
filtered to what those sources can supply. Without the mapping the ``rates``
source had no name to select it by, so choosing it changed nothing.
"""

DEFAULT_SETTINGS: dict[str, Any] = {
    "model": "snarimax",
    "history_weeks": 156,
    "horizon_months": 6,
    "lags": (1, 2, 3, 4, 6, 8, 13, 26, 52),
    "sources": ("magasin",),
    "exog": (),
    "snarimax_order": (1, 1, 0, 52, 1),
}
"""Measured on NO3 with a three-window rolling-origin backtest, 2026-11-26:

    model      order          history  sources           MAE
    snarimax   (1,1,0,52,1)   156      magasin           1.244  <- default
    snarimax   (1,1,0,52,1)   260      magasin           1.256
    snarimax   (1,1,0,52,1)   260      magasin+weather   1.292
    snarimax   (1,1,1,52,1)   156      magasin           1.250
    lag        52 lags        520      magasin+weather   2.276
    lag        52 lags        520      magasin           2.592

The seasonal AR term is what does the work: dropping it (`sp = 0`) costs
1.244 -> 1.262, and dropping the AR part (`p = 0`) costs 1.839. Weather does not
help once the seasonality is modelled properly, which is the opposite of what the
same test said before the `m`/`sp` fix; see ``docs/CA4/reference/forecast-model.md``
for both runs and why the first one was wrong.

Re-measured 2026-11-27, after the backtest was fixed (the scored week's own
covariates, an exact ``history_weeks`` window per origin), on the 1,664-week
snapshot, NO3, three 26-week folds for the one-step column and 14 rolling
origins for the 26-week column:

    history  sources          1-step MAE  26-step MAE
    156      magasin          1.208       12.513   <- default
    156      magasin+weather  1.054       20.990
    260      magasin          1.219       14.595
    260      magasin+weather  1.062       21.024
    520      magasin          1.236       16.698
    520      magasin+weather  1.081       21.217

Weather's apparent next-week gain is the scored week's own weather. Re-measured
2026-11-29 with the covariate a forecaster can actually hold — the previous
week's row — it is **1.2408** against **1.2085** for magasin alone, so the 1.054
above is a look-ahead of 0.186 points (15%) and not a covariate advantage.
The 2026-11-26 table was scoring every week with the *previous* week's
covariates, which made the weather block stale by construction; the 1.054 here
gives each scored week its own, which is not knowable when the forecast is made.
Either way the default stays 156 weeks of magasin, and weather is not the reason.
The default is still 156 weeks of magasin because the 26-week number is the
horizon the page ships and there weather costs 20 points —
``_snarimax_forecast`` holds a single weather row for all 26 future weeks, which
is wrong across seasons. Fixing that future path is deferred; until then the
one-step winner is not the deployable winner.

The page selects sources, not individual variables: it passes ``exog=None``,
meaning every variable of the selected sources, so a source selection cannot
leave its covariate unused. ``"exog": ()`` still means "no exogenous block"
and stays available to a caller that wants one.
"""

DEFAULT_HISTORY_WEEKS: int = int(DEFAULT_SETTINGS["history_weeks"])
"""The default training window, derived from :data:`DEFAULT_SETTINGS`.

Derived rather than repeated: the constant said 520 while the measured setting
said 156, so ``forecast_filling`` trained on three years the sweep never scored.
"""


@dataclass
class Forecast:
    """One forecast, with the history it was built from and its measured error."""

    index: pd.DatetimeIndex
    mean: np.ndarray
    history: pd.Series
    metrics: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    def to_frame(self) -> pd.DataFrame:
        """Prediction frame with one row per forecast week."""
        frame = pd.DataFrame({"date": self.index, "fill_pct": self.mean})
        if self.lower is not None and self.upper is not None:
            frame["lower"] = self.lower
            frame["upper"] = self.upper
        return frame


def load_filling(area: str = DEFAULT_AREA, area_type: str = "EL") -> pd.Series:
    """Weekly filling of one area, in percent of capacity, indexed by date.

    ``area`` is a Magasinstatistikk area number as a string (``"3"``) or a name
    with the ``NO`` prefix (``"NO3"``), which is the form the app and the notebook
    use. Percent is ``twh_fill / twh_cap * 100``; it is the same number as
    ``water_level * 100`` and does not depend on capacity changes over time.
    """
    number = int(str(area).upper().removeprefix("NO"))
    frame = magasin.load_all()
    subset = frame.loc[
        (frame["area_type"] == area_type) & (frame["area_number"] == number)
    ].copy()
    if subset.empty:
        raise ValueError(f"No {area_type} area {area!r} in Magasinstatistikk")
    subset["date"] = pd.to_datetime(subset["date"])
    subset = subset.set_index("date").sort_index()
    fill = subset["twh_fill"] / subset["twh_cap"] * 100
    fill.name = f"{area_type}{number}_fill_pct"
    return fill.dropna()


def _area_number(area: str) -> int:
    """``"NO3"``, ``"3"`` and ``3`` all mean electricity area 3."""
    return int(str(area).upper().removeprefix("NO"))


def _weather_hourly(area: str = DEFAULT_AREA) -> pd.DataFrame:
    """Every hourly weather row available for one area.

    Reads the shipped 2024 cache and any backfilled years present in
    ``data/cache``, so the series grows when a backfill lands without a code
    change. Concentrating the file choice here means the notebook's row counts and
    the model's covariates cannot disagree about which files count.
    """
    number = _area_number(area)
    pattern = f"weather_electricity_NO{number}_*_hourly.parquet"

    frames: list[pd.DataFrame] = []
    for folder in (weather.PRECOMPUTED_WEATHER, CACHE_DIR):
        for path in sorted(folder.glob(pattern)):
            if "_cds" in path.name:
                continue
            frame = pd.read_parquet(path)
            frame["timestamp"] = pd.to_datetime(frame["timestamp"])
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=["timestamp", "temperature_2m", "precipitation"])

    hourly = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset="timestamp", keep="last")
        .set_index("timestamp")
        .sort_index()
    )
    # Dropping the zone is deliberate: Magasinstatistikk carries naive dates, and
    # a tz-aware index would silently misalign every weekly join.
    if hourly.index.tz is not None:
        hourly.index = hourly.index.tz_convert("UTC").tz_localize(None)
    return hourly


def _weather_weekly(area: str = DEFAULT_AREA) -> pd.DataFrame:
    """Weekly temperature (mean) and precipitation (sum) for one area."""
    hourly = _weather_hourly(area)
    if hourly.empty:
        return pd.DataFrame(columns=["temperature", "precipitation"])
    weekly = pd.DataFrame(
        {
            "temperature": hourly["temperature_2m"].resample("W-SUN").mean(),
            "precipitation": hourly["precipitation"].resample("W-SUN").sum(),
        }
    )
    return weekly.dropna()


def weather_coverage(area: str = DEFAULT_AREA) -> dict[str, object]:
    """Row counts and span behind :func:`weekly_weather`, for reporting.

    The notebook prints these instead of typing them, so a row count in the prose
    cannot drift from the data the model actually reads.
    """
    hourly = _weather_hourly(area)
    weekly = _weather_weekly(area)
    return {
        "hourly_rows": int(len(hourly)),
        "weekly_rows": int(len(weekly)),
        "start": None if weekly.empty else str(weekly.index.min().date()),
        "end": None if weekly.empty else str(weekly.index.max().date()),
    }


def weekly_weather(area: str = DEFAULT_AREA) -> pd.DataFrame:
    """Public view of the weekly weather covariates for one area.

    Same data the model uses: temperature as a weekly mean and precipitation as
    a weekly sum, on week-ending-Sunday labels. The correlation page reads this
    so it plots exactly what the forecast could learn from.
    """
    return _weather_weekly(area)


def _rates_weekly() -> pd.Series:
    """Weekly mean EUR/NOK, the macro covariate from the CA4 exchange-rate module."""
    frame = norges_bank.load()
    eur = frame.loc[frame["currency"] == "EUR"].set_index("date")["nok_per_unit"]
    eur.index = pd.to_datetime(eur.index)
    return eur.resample("W-SUN").mean().rename("eur_nok")


def _exogenous(
    sources: Sequence[str], index: pd.DatetimeIndex, area: str = DEFAULT_AREA
) -> pd.DataFrame:
    """Build the exogenous block for ``sources`` and align it to ``index``.

    Only sources whose data actually covers a week contribute a value there; the
    coverage check in :func:`forecast_filling` is what stops a caller from
    silently training on a mostly-empty covariate.

    ``area`` picks the weather series. It used to be dropped here, so every area
    was trained on NO3 temperatures and precipitation whatever area (and weather
    point) the caller had selected.
    """
    unknown = set(sources) - set(SOURCES)
    if unknown:
        raise ValueError(f"Unknown sources {sorted(unknown)}; use {SOURCES}")
    blocks: list[pd.DataFrame] = []
    if "weather" in sources:
        blocks.append(_weather_weekly(area).reindex(index))
    if "rates" in sources:
        blocks.append(_rates_weekly().reindex(index).to_frame())
    if not blocks:
        return pd.DataFrame(index=index)
    return pd.concat(blocks, axis=1)


def _select_exog(
    frame: pd.DataFrame,
    sources: Sequence[str],
    exog: Sequence[str] | None,
) -> pd.DataFrame:
    """Keep the covariate columns the caller asked for.

    ``None`` means every variable of the selected sources, which is what makes
    the source control the only switch: picking ``rates`` cannot leave the rates
    series silently unused because nobody remembered its column name. ``()`` (or
    an empty list) means no covariates at all, and an explicit list is filtered
    to what those sources can supply, so a stale name survives a saved session
    as a no-op rather than as a phantom column.
    """
    permitted = [
        name for source in sources for name in EXOGENOUS_BY_SOURCE.get(source, ())
    ]
    wanted = set(permitted) if exog is None else set(exog) & set(permitted)
    keep = [column for column in frame.columns if column in wanted]
    if not keep:
        return frame.iloc[:, :0]
    return frame.loc[:, keep]


def _feature_row(
    history: pd.Series,
    stamp: pd.Timestamp,
    lags: Sequence[int],
    exog_row: pd.Series | None,
) -> dict[str, float]:
    """One feature vector: lags of the target, seasonality, and exog values."""
    row: dict[str, float] = {}
    for lag in lags:
        row[f"lag_{lag}"] = float(history.iloc[-lag])
    week = stamp.isocalendar().week
    row["sin_week"] = float(np.sin(2 * np.pi * week / 52))
    row["cos_week"] = float(np.cos(2 * np.pi * week / 52))
    if exog_row is not None:
        for name, value in exog_row.items():
            row[str(name)] = float(value)
    return row


def _training_rows(
    series: pd.Series,
    lags: Sequence[int],
    exog: pd.DataFrame,
) -> tuple[list[dict[str, float]], list[float], pd.DatetimeIndex]:
    """Supervised rows from a weekly series, skipping weeks with missing exog."""
    xs: list[dict[str, float]] = []
    ys: list[float] = []
    stamps: list[pd.Timestamp] = []
    start = max(lags)
    for position in range(start, len(series)):
        stamp = series.index[position]
        exog_row = exog.loc[stamp] if not exog.empty else None
        if exog_row is not None and exog_row.isna().any():
            continue
        xs.append(_feature_row(series.iloc[:position], stamp, lags, exog_row))
        ys.append(float(series.iloc[position]))
        stamps.append(stamp)
    return xs, ys, pd.DatetimeIndex(stamps)


def _fit_lag(
    series: pd.Series,
    lags: Sequence[int],
    exog: pd.DataFrame,
) -> tuple[preprocessing.StandardScaler, linear_model.LinearRegression]:
    """Fit the lagged linear model through River, run to convergence.

    The scaler is learned once over every training row, and the model then sees
    :data:`LAG_EPOCHS` ordered passes over those same rows (no shuffle). One
    behaviour, every caller: River's single-pass SGD stopped far from the
    least-squares solution, and on the default nine lags that fit had a raw AR
    sum of 2.283 and a companion radius of 1.0429 — a recursion with no fixed
    point. The converged fit reads 0.876 and 0.9974.

    The one-step diagnostic moves with it (lag, 156 weeks of magasin, three
    26-week folds: MAE 9.8048 -> about 1.555). That is intended: a hidden
    cheaper fit would make the diagnostic grade a model the app no longer ships,
    which is the mismatch this fix exists to remove. Its numbers are regenerated
    in the notebook and docs.
    """
    scaler = preprocessing.StandardScaler()
    model = linear_model.LinearRegression(l2=0.0)
    xs, ys, _ = _training_rows(series, lags, exog)
    for x in xs:
        scaler.learn_one(x)
    for _ in range(LAG_EPOCHS):
        for x, y in zip(xs, ys):
            model.learn_one(scaler.transform_one(x), y)
    return scaler, model


def _lag_stability(
    scaler: preprocessing.StandardScaler,
    model: linear_model.LinearRegression,
    lags: Sequence[int],
) -> dict[str, float]:
    """Raw-scale autoregressive sum and companion-matrix spectral radius.

    Both are read off the *fitted* objects: River stores standardised weights, so
    each weight is divided by the standard deviation the scaler learned for that
    column to recover the coefficient the recursion actually applies to a
    filling. The AR sum is their total — above 1.0 the recursion has no fixed
    point — and the spectral radius is the largest modulus eigenvalue of the
    companion matrix; below 1.0 the recursion decays.

    The coefficients sit at their real exponents: with lags ``(1, 2, 3, 4, 6, 8,
    13, 26, 52)`` the matrix is 52 x 52 and the gaps (5, 7, 9-12, 14-25, ...) are
    zero rows. Reading the nine coefficients as consecutive lags 1-9 would be a
    different, smaller polynomial and is not what the recursion does.

    The converged fit is only *marginally* stable: the default NO3 fit reads
    0.9974, and across the 14 scoring windows the radius spans 0.9751-1.0418
    with **7 of 14 above 1.0** — those windows' recursion grows. A radius near
    or above 1 is exactly why :data:`UNSTABLE_LIMIT_PCT` and the clamp to
    :data:`CLAMP_BOUNDS` exist rather than a bare recursive path.
    """
    std = {
        name: float(np.sqrt(var)) if var > 0 else 1.0
        for name, var in scaler.vars.items()
    }
    coefficients = [
        float(model.weights.get(f"lag_{lag}", 0.0)) / std.get(f"lag_{lag}", 1.0)
        for lag in lags
    ]
    ar_sum = float(sum(coefficients))

    order = max(lags) if lags else 0
    if order == 0:
        return {"ar_sum": ar_sum, "spectral_radius": 0.0}
    companion = np.zeros((order, order))
    for coefficient, lag in zip(coefficients, lags):
        companion[0, lag - 1] = coefficient
    for index in range(1, order):
        companion[index, index - 1] = 1.0
    radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
    return {"ar_sum": ar_sum, "spectral_radius": radius}


def _lag_context(
    area: str,
    history_weeks: int,
    horizon_weeks: int,
    lags: Sequence[int],
) -> dict[str, Any]:
    """The settings a divergence message has to name."""
    return {
        "area": area,
        "model": "lag",
        "history_weeks": int(history_weeks),
        "horizon_weeks": int(horizon_weeks),
        "lags": tuple(lags),
    }


def _lag_forecast(
    series: pd.Series,
    horizon: int,
    lags: Sequence[int],
    exog: pd.DataFrame,
    scaler: preprocessing.StandardScaler,
    model: linear_model.LinearRegression,
    *,
    context: dict[str, Any] | None = None,
) -> ClampedPath:
    """Recursive multi-step forecast: each prediction feeds the next feature row.

    Every raw prediction is clamped to :data:`CLAMP_BOUNDS` *before* it is
    appended to the history, so the state the recursion reads back is a filling
    and the path that is drawn is the path that was scored. A raw prediction
    that is non-finite or beyond ``UNSTABLE_LIMIT_PCT`` is refused with
    :class:`UnstableForecastError` rather than clamped: 26 weeks of 0.0 % would
    be a plausible-looking chart of a diverged fit.

    Exogenous values beyond the available history are held at their last
    observed level. That is a deliberate, stated assumption rather than an
    invented weather forecast, and it is why a weather-driven run is truncated to
    the weeks that data covers.
    """
    history = series.copy()
    last_exog = exog.dropna().iloc[-1] if not exog.dropna().empty else None
    raw_values: list[float] = []
    predictions: list[float] = []
    for _ in range(horizon):
        stamp = history.index[-1] + pd.Timedelta(weeks=1)
        row = _feature_row(history, stamp, lags, last_exog)
        raw = float(model.predict_one(scaler.transform_one(row)))
        _reject_unstable(raw, context)
        raw_values.append(raw)
        value = float(np.clip(raw, *CLAMP_BOUNDS))
        predictions.append(value)
        history.loc[stamp] = value
    raw = np.asarray(raw_values, dtype=float)
    clamped = np.asarray(predictions, dtype=float)
    return ClampedPath(
        values=clamped,
        clamped_weeks=int(np.count_nonzero(clamped != raw)),
        raw_min_pct=float(raw.min()) if raw.size else None,
        raw_max_pct=float(raw.max()) if raw.size else None,
    )


def _snarimax_forecast(
    series: pd.Series,
    horizon: int,
    order: tuple[int, int, int, int, int],
    exog: pd.DataFrame | None = None,
    future_exog: Sequence[Any] | None = None,
    *,
    context: dict[str, Any] | None = None,
    clamp: bool = True,
) -> ClampedPath:
    """Forecast with River's SNARIMAX, one call for the whole horizon.

    ``order`` is ``(p, d, q, m, sp)`` — autoregressive, differencing and moving
    average orders, the season length ``m`` in weeks, and the seasonal AR order
    ``sp``. Keeping ``m`` explicit matters: River multiplies ``m * sp`` to decide
    how many seasonal lags to add, so a call with ``m = 1`` and ``sp = 52`` is 52
    ordinary AR lags wearing a seasonal hat.

    SNARIMAX accepts exogenous features through ``learn_one(y, x)`` and
    ``forecast(horizon, xs)``, so the weather block goes in as a dictionary per
    week. A week whose covariate row is incomplete is learned **without**
    covariates rather than with zeros — a zero temperature is a lie — and is
    never dropped from the target stream: SNARIMAX differences consecutive
    ``learn_one`` calls, so skipping a week hands it a multi-week change labelled
    ``y-1``. On the committed snapshot a four-week hole turned a 2.97-point
    weekly change into a 16.47-point "weekly" one.

    ``future_exog`` supplies one covariate row per forecast week. The rolling
    backtest passes the scored week's own row, which is the whole point of a
    one-step score; without it the model was told week N-1's weather and scored
    against week N, so the test measured a stale covariate and a forecast that
    could not have been made. Production (:func:`forecast_filling`) leaves it
    ``None`` and holds the last observed row for every future week, the same
    stated assumption the recursive lag model makes, and the reason a weather run
    is reported with ``exog_last_observation`` in ``Forecast.meta``.

    The returned array is clamped once, at the end, to :data:`CLAMP_BOUNDS`, with
    the same non-finite / ``UNSTABLE_LIMIT_PCT`` refusal the lag model applies.
    ``clamp=False`` is the frozen one-step diagnostic
    :func:`backtest` uses: a single next-week value is not a path, and clamping
    it would censor the error rather than report it.
    """
    p, d, q, m, sp = order
    model = time_series.SNARIMAX(p=p, d=d, q=q, m=m, sp=sp)

    rows = None
    if exog is not None and not exog.empty:
        rows = exog.reindex(series.index)

    for stamp, value in series.items():
        if rows is None:
            model.learn_one(float(value))
            continue
        row = rows.loc[stamp]
        if row.isna().any():
            # The covariates are unknown for this week; the target is not, and a
            # differenced model must see every week. Dropping the row would make
            # the next value a multi-week difference read as a one-week one.
            model.learn_one(float(value))
        else:
            model.learn_one(float(value), x=row.to_dict())

    if future_exog is not None and rows is None:
        raise ValueError("future_exog needs an exog block that was fitted on")

    future = None
    if rows is not None:
        if future_exog is not None:
            future = [dict(row) for row in future_exog]
            if len(future) != horizon:
                raise ValueError(
                    f"future_exog has {len(future)} rows; the horizon is {horizon}"
                )
        else:
            observed = rows.dropna()
            if not observed.empty:
                future = [dict(observed.iloc[-1]) for _ in range(horizon)]

    values = []
    for item in model.forecast(horizon, xs=future):
        values.append(float(item[1]) if isinstance(item, tuple) else float(item))
    if not clamp:
        raw = np.asarray(values, dtype=float)
        return ClampedPath(
            values=raw,
            raw_min_pct=float(raw.min()) if raw.size else None,
            raw_max_pct=float(raw.max()) if raw.size else None,
        )
    return _clamp_path(values, context)


def forecast_filling(
    area: str = DEFAULT_AREA,
    *,
    area_type: str = "EL",
    as_of: str | pd.Timestamp | None = None,
    model: str = DEFAULT_SETTINGS["model"],
    history_weeks: int = DEFAULT_HISTORY_WEEKS,
    horizon_months: float = DEFAULT_HORIZON_MONTHS,
    lags: Sequence[int] = DEFAULT_SETTINGS["lags"],
    sources: Sequence[str] = DEFAULT_SETTINGS["sources"],
    exog: Sequence[str] | None = None,
    snarimax_order: tuple[int, int, int, int, int] = DEFAULT_SETTINGS["snarimax_order"],
    quantiles: Sequence[float] | None = None,
    with_metrics: bool = True,
    metric_folds: int = 3,
) -> Forecast:
    """Forecast the coming months' filling for one area.

    Parameters
    ----------
    area
        Magasinstatistikk area, e.g. ``"NO3"`` or ``"3"``. It also selects the
        weather series when ``"weather"`` is in ``sources``.
    as_of
        Score and forecast as the data stood on this date: the target is
        truncated to weeks on or before it, the training window ends there, and
        the metrics are recomputed on the truncated series. ``None`` uses every
        observation. Passing a week-ending date from the map's time slider is
        what makes the page show a forecast for that week rather than for today.
    model
        ``"lag"`` (lagged linear regression) or ``"snarimax"``.
    history_weeks
        Requested training window. Truncated to what the selected sources cover.
    horizon_months
        Forecast horizon; converted to weeks with ``52 / 12``.
    lags
        Target lags used by the ``"lag"`` model, in weeks.
    sources
        Any of ``"magasin"``, ``"weather"``, ``"rates"``. ``"magasin"`` is the
        target itself and is always effectively present.
    exog
        ``None`` (the default) uses every variable of the selected sources, taken
        from :data:`EXOGENOUS_BY_SOURCE`; ``()`` uses none; an explicit list is
        filtered to the variables those sources can supply.
    quantiles
        Optional quantile losses for an interval (``"lag"`` only). Not
        implemented yet; passing it raises.

    Raises
    ------
    ValueError
        Unknown model or source, an ``as_of`` date with no observation at or
        before it, a requested history shorter than ``MIN_HISTORY_WEEKS``, or
        (lag model) a window that leaves fewer than ``MIN_HISTORY_WEEKS``
        training rows after the lag warmup.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; use {MODELS}")
    if quantiles:
        raise NotImplementedError("Quantile intervals are not implemented yet")

    series = load_filling(area, area_type=area_type)
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        series = series.loc[series.index <= cutoff]
        if series.empty:
            raise ValueError(f"as_of {as_of!r} is before the first observation")
    horizon = max(1, int(round(horizon_months * WEEKS_PER_MONTH)))
    window = series.iloc[-int(history_weeks) :]

    exog_frame = (
        _exogenous(sources, window.index, area=area)
        if sources
        else pd.DataFrame(index=window.index)
    )
    exog_frame = _select_exog(exog_frame, sources, exog)

    # SNARIMAX learns every target week, with or without covariates, so its
    # usable count is the window itself. The lag model needs a full warmup and
    # complete covariates before a row exists; MIN_HISTORY_WEEKS counts those
    # training rows, not the requested history.
    if model == "lag":
        _, _, stamps = _training_rows(window, lags, exog_frame)
        minimum = max(MIN_HISTORY_WEEKS, max(lags) + 2)
        if len(stamps) < minimum:
            raise ValueError(
                f"Only {len(stamps)} training weeks from a {len(window)}-week "
                f"history with a {max(lags)}-week lag for sources {tuple(sources)}; "
                f"need {minimum}. Use at least {minimum + max(lags)} history weeks, "
                "shorten the lags, or drop the uncovered source."
            )
    else:
        stamps = window.index
        if len(stamps) < MIN_HISTORY_WEEKS:
            raise ValueError(
                f"Only {len(stamps)} usable weeks for sources {tuple(sources)}; "
                f"need {MIN_HISTORY_WEEKS}. Use a longer history or drop the "
                "uncovered source."
            )

    if model == "lag":
        scaler, fitted = _fit_lag(window, lags, exog_frame)
        path = _lag_forecast(
            window,
            horizon,
            lags,
            exog_frame,
            scaler,
            fitted,
            context=_lag_context(area, len(window), horizon, lags),
        )
    else:
        path = _snarimax_forecast(
            window,
            horizon,
            snarimax_order,
            exog_frame,
            context={
                "area": area,
                "model": "snarimax",
                "history_weeks": len(window),
                "horizon_weeks": horizon,
                "order": tuple(snarimax_order),
            },
        )
    mean = path.values

    last = window.index[-1]
    index = pd.DatetimeIndex(
        [last + pd.Timedelta(weeks=step) for step in range(1, horizon + 1)]
    )
    metrics = (
        backtest(
            series,
            area=area,
            area_type=area_type,
            model=model,
            lags=lags,
            sources=sources,
            exog=exog,
            history_weeks=len(window),
            horizon_months=horizon_months,
            snarimax_order=snarimax_order,
            folds=metric_folds,
        )
        if with_metrics
        else {}
    )
    meta = {
        "area": area,
        "area_type": area_type,
        "model": model,
        "sources": tuple(sources),
        "exog": tuple(exog_frame.columns),
        "exog_requested": None if exog is None else tuple(exog),
        "history_weeks_requested": int(history_weeks),
        "history_weeks_effective": int(len(window)),
        "training_rows": int(len(stamps)),
        "exog_last_observation": (
            str(exog_frame.dropna().index[-1].date()) if not exog_frame.dropna().empty else None
        ),
        "horizon_weeks": horizon,
        "as_of": None if as_of is None else str(pd.Timestamp(as_of).date()),
        "last_observation": str(last.date()),
        "lags": tuple(lags),
        "clamped_weeks": int(path.clamped_weeks),
        "raw_min_pct": path.raw_min_pct,
        "raw_max_pct": path.raw_max_pct,
    }
    return Forecast(index=index, mean=mean, history=window, metrics=metrics, meta=meta)


def backtest(
    series: pd.Series | None = None,
    *,
    area: str = DEFAULT_AREA,
    area_type: str = "EL",
    model: str = "lag",
    lags: Sequence[int] = DEFAULT_SETTINGS["lags"],
    sources: Sequence[str] = ("magasin",),
    exog: Sequence[str] | None = None,
    history_weeks: int = DEFAULT_HISTORY_WEEKS,
    horizon_months: float = 1.0,
    snarimax_order: tuple[int, int, int, int, int] = DEFAULT_SETTINGS["snarimax_order"],
    window_weeks: int = MIN_BACKTEST_WEEKS,
    folds: int = 1,
) -> dict[str, float]:
    """Rolling-origin error of the one-step-ahead forecast.

    The model is fitted on everything before each step, predicts the next week,
    then learns it. ``window_weeks`` sets the length of one scoring window and
    ``folds`` how many consecutive windows are scored, newest first: one window is
    a single autumn, three windows cover most of a year, which is the difference
    between a number and a number that means something.

    Two things make the score honest rather than merely plausible:

    * each origin trains on exactly the ``history_weeks`` weeks that precede it
      (``series.iloc[max(0, position - history_weeks):position]``). The old slice
      was widened by the earlier folds, so "156 weeks" meant 208 for the newest
      fold — the sweep was measuring a different model than the one it named;
    * the scored week is predicted with that week's own covariates, not the last
      week it can see. Week N's weather is known when week N's forecast is made,
      and holding week N-1's value instead both mis-measures the model and hides
      a covariate that helps.

    ``horizon_months`` sets how many weeks a window scores (one step at a time),
    so a 6-month horizon is six consecutive one-step forecasts.
    """
    series = load_filling(area, area_type=area_type) if series is None else series
    steps = max(1, int(round(horizon_months * WEEKS_PER_MONTH)))
    block = max(steps, window_weeks)
    history = int(history_weeks)
    lead = max(lags)
    exog_frame = (
        _exogenous(sources, series.index, area=area)
        if sources
        else pd.DataFrame(index=series.index)
    )
    exog_frame = _select_exog(exog_frame, sources, exog)

    errors: list[float] = []
    windows = 0
    for fold in range(max(1, folds)):
        end = len(series) - fold * block
        start = max(end - block, lead + 1)
        if start >= end:
            continue
        windows += 1
        for position in range(start, end):
            training_start = max(0, position - history)
            if position - training_start <= lead:
                continue
            exog_row = exog_frame.iloc[position] if not exog_frame.empty else None
            if exog_row is not None and exog_row.isna().any():
                continue  # no covariate for this week, so it cannot be scored
            train = series.iloc[training_start:position]
            train_exog = exog_frame.iloc[training_start:position]
            if model == "lag":
                scaler, fitted = _fit_lag(train, lags, train_exog)
                row = _feature_row(train, series.index[position], lags, exog_row)
                prediction = float(fitted.predict_one(scaler.transform_one(row)))
            else:
                prediction = float(
                    _snarimax_forecast(
                        train,
                        1,
                        snarimax_order,
                        train_exog,
                        future_exog=(
                            [exog_row.to_dict()] if exog_row is not None else None
                        ),
                        clamp=False,
                    )[0]
                )
            errors.append(prediction - float(series.iloc[position]))

    if windows == 0:
        raise ValueError("Not enough history to backtest this configuration")

    error = np.asarray(errors, dtype=float)
    if error.size == 0:
        raise ValueError(
            "No week could be scored: the scoring window has no complete "
            "covariate (fetch the missing years or drop the source), or "
            f"history_weeks={history} is too short for the {lead}-week lag."
        )
    scale = float(series.mean())
    return {
        "mae_pct_points": float(np.abs(error).mean()),
        "rmse_pct_points": float(np.sqrt((error**2).mean())),
        "bias_pct_points": float(error.mean()),
        "mae_relative_pct": float(np.abs(error).mean() / scale * 100),
        "scored_weeks": int(len(error)),
        "windows": int(windows),
    }


def multi_step_backtest(
    area: str = DEFAULT_AREA,
    *,
    area_type: str = "EL",
    model: str = "snarimax",
    history_weeks: int = DEFAULT_HISTORY_WEEKS,
    horizon_weeks: int = 26,
    sources: Sequence[str] = ("magasin",),
    exog: Sequence[str] | None = None,
    lags: Sequence[int] = DEFAULT_SETTINGS["lags"],
    snarimax_order: tuple[int, int, int, int, int] = DEFAULT_SETTINGS["snarimax_order"],
    window_weeks: int = 78,
    step_weeks: int = 4,
    as_of: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Score the forecast the app actually ships: a whole horizon from one fit.

    :func:`backtest` measures the *next* week. The deployed forecast is
    ``horizon_months`` out and is produced in one call, so a 1.2-point
    next-week MAE says nothing about it. This walks rolling origins across the
    most recent ``window_weeks`` weeks — one every ``step_weeks`` weeks, so the
    default 78/4 gives 14 origins, the newest one ``horizon_weeks`` before the
    last observation — fits once per origin, forecasts ``horizon_weeks`` weeks
    ahead and scores every one of them. Nothing is refitted between the origin
    and the end of the block: that is the difference between this and 26
    one-step scores stacked up.

    The future covariates are the ones production uses: ``forecast_filling``
    holds the last observed covariate row for the whole horizon. Scored with
    weather, this therefore measures the held-weather assumption as much as the
    model, which is exactly the behaviour a user of the page gets.

    ``as_of`` truncates the target to weeks on or before it, exactly as
    :func:`forecast_filling` does, so the origins are the last cutoffs ending
    ``horizon_weeks`` before that date — a forecast made on ``as_of`` has no
    actuals inside its own horizon and must not be scored on them.

    Every origin must have its full ``history_weeks`` before it; an origin that
    would have to train on a shorter window is skipped rather than silently
    scored with less training than the label claims.

    The path is scored as it is drawn: the clamped one (each recursive lag step
    is clamped in :func:`_lag_forecast`, the snarimax array once), so the error
    describes the number the page shows.

    Returns pooled ``mae_pct_points`` / ``rmse_pct_points`` /
    ``bias_pct_points`` over every scored week, the ``per_origin_mae`` in the
    same order as ``origins`` (ISO dates of the last observation each fit saw),
    ``origin_count``, ``scored_weeks`` and ``min_as_of`` (the earliest origin,
    i.e. the earliest date the score actually covers). Weeks whose covariate is
    missing are skipped, so ``scored_weeks`` can be smaller than
    ``origin_count * horizon_weeks``.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; use {MODELS}")
    series = load_filling(area, area_type=area_type)
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        series = series.loc[series.index <= cutoff]
        if series.empty:
            raise ValueError(f"as_of {as_of!r} is before the first observation")
    horizon = max(1, int(horizon_weeks))
    history = int(history_weeks)
    step = max(1, int(step_weeks))
    span = max(horizon, int(window_weeks))
    origin_count = (span - horizon) // step + 1
    first = len(series) - span
    if origin_count < 1 or first < max(lags) + 2:
        raise ValueError(
            f"{len(series)} weeks of history cannot hold {span}-week test window "
            f"with a {horizon}-week horizon and {history} weeks of training"
        )

    exog_frame = (
        _exogenous(sources, series.index, area=area)
        if sources
        else pd.DataFrame(index=series.index)
    )
    exog_frame = _select_exog(exog_frame, sources, exog)

    errors: list[float] = []
    origins: list[str] = []
    per_origin: list[float] = []
    short_history = 0
    for number in range(origin_count):
        position = first + number * step
        if position - history < 0:
            short_history += 1  # never train on less than the label promises
            continue
        training_start = position - history
        train = series.iloc[training_start:position]
        if len(train) <= max(lags):
            continue
        train_exog = exog_frame.iloc[training_start:position]
        if model == "lag":
            scaler, fitted = _fit_lag(train, lags, train_exog)
            predicted = _lag_forecast(
                train,
                horizon,
                lags,
                train_exog,
                scaler,
                fitted,
                context=_lag_context(area, len(train), horizon, lags),
            )
        else:
            predicted = _snarimax_forecast(
                train,
                horizon,
                snarimax_order,
                train_exog,
                context={
                    "area": area,
                    "model": "snarimax",
                    "history_weeks": len(train),
                    "horizon_weeks": horizon,
                    "order": tuple(snarimax_order),
                },
            )

        actual = series.iloc[position : position + horizon].to_numpy()
        block_error = predicted[: len(actual)] - actual
        if not exog_frame.empty:
            complete = ~exog_frame.iloc[position : position + horizon].isna().any(axis=1)
            block_error = block_error[complete.to_numpy()]
        if block_error.size == 0:
            continue
        errors.extend(float(value) for value in block_error)
        origins.append(str(series.index[position].date()))
        per_origin.append(float(np.mean(np.abs(block_error))))

    if not errors:
        hint = (
            f" {short_history} origin(s) had less than {history} weeks of history."
            if short_history
            else ""
        )
        raise ValueError(
            "No origin could be scored; shorten the horizon or drop the source." + hint
        )
    error = np.asarray(errors, dtype=float)
    return {
        "area": area,
        "model": model,
        "sources": tuple(sources),
        "exog": tuple(exog_frame.columns),
        "history_weeks": history,
        "horizon_weeks": horizon,
        "origins": tuple(origins),
        "origin_count": int(len(origins)),
        "min_as_of": min(origins),
        "scored_weeks": int(len(error)),
        "mae_pct_points": float(np.abs(error).mean()),
        "rmse_pct_points": float(np.sqrt((error**2).mean())),
        "bias_pct_points": float(error.mean()),
        "mae_relative_pct": float(np.abs(error).mean() / float(series.mean()) * 100),
        "per_origin_mae": tuple(per_origin),
    }


def sweep(
    area: str = DEFAULT_AREA,
    *,
    models: Sequence[str] = MODELS,
    histories: Sequence[int] = (156, 520),
    sources: Sequence[Sequence[str]] = (("magasin",), ("magasin", "weather")),
    horizon_months: float = 1.0,
    folds: int = 3,
    snarimax_order: tuple[int, int, int, int, int] = DEFAULT_SETTINGS["snarimax_order"],
) -> pd.DataFrame:
    """Measure a grid of settings and return one row per configuration.

    Sorted by ``mae_pct_points``; the first row is what
    :data:`DEFAULT_SETTINGS` should carry. One-step scoring is used for every
    setting so the comparison is like-for-like: it is a next-week diagnostic, and
    :func:`multi_step_backtest` is what measures the horizon the page ships.

    ``snarimax_order`` is part of the grid, not an ambient default: it was
    previously left to :func:`backtest`'s own default, so every ``"snarimax"``
    row measured the order that was already shipped and the sweep could not have
    found the order it recommends.
    """
    rows: list[dict[str, Any]] = []
    for model in models:
        for history in histories:
            for selection in sources:
                selection = tuple(selection)
                started = time.time()
                try:
                    metrics = backtest(
                        area=area,
                        model=model,
                        sources=selection,
                        exog=None,
                        history_weeks=history,
                        horizon_months=horizon_months,
                        folds=folds,
                        snarimax_order=snarimax_order,
                    )
                    error = ""
                except (ValueError, KeyError) as exc:
                    metrics = {"mae_pct_points": np.nan, "scored_weeks": 0}
                    error = str(exc)
                rows.append(
                    {
                        "model": model,
                        "history_weeks": history,
                        "sources": "+".join(selection),
                        "mae_pct_points": metrics.get("mae_pct_points", np.nan),
                        "rmse_pct_points": metrics.get("rmse_pct_points", np.nan),
                        "mae_relative_pct": metrics.get("mae_relative_pct", np.nan),
                        "scored_weeks": metrics.get("scored_weeks", 0),
                        "windows": metrics.get("windows", 0),
                        "seconds": round(time.time() - started, 2),
                        "error": error,
                    }
                )
    frame = pd.DataFrame(rows)
    return frame.sort_values("mae_pct_points", na_position="last").reset_index(drop=True)
