# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # IND320 Project P4 — Machine Learning
#
# Author: Robin Torjussen Egede  
# [Streamlit app](https://ind320-hush.streamlit.app) · [Repository](https://github.com/Kunii/IND320-hush/)
#
# Part 4 adds Norges Bank exchange rates to the sources used in parts 2 and 3.  
# Shared application code lives in `src/utils/`.  
#
# ### Structure
#
# 1. NB EUR and USD exchange rates, live and from the committed slice.
# 2. Timezone investigation: Magasinstatistikk, ENTSO-E, open-meteo, NB.
# 3. River forecasting: NO3 reservoir filling, settings sweep, deployed horizon.
# 4. Streamlit restructure: sketch and navigation.
# 5. Log.
# %% [markdown]
# ## AI usage
#
# Most of the code was written by an autonomous AI agent working under my direction.
#
# Each task followed the same loop:
# - I supplied the assignment or the question.
# - The agent investigated it with static reading and throw-away probes.
# - I read the report and decided what to build.
# - The agent wrote a frozen implementation spec.
# - I approved / denied it.
# - The agent implemented and verified it against spec.
# - A wrong spec sent the work back to the discussion rather than into a patch.
#
# The agent was gated on tests and on a grounding rule:
# A statement without a programmatic check or a cited measurement was not accepted.
# %%
# %matplotlib inline

# %%
from __future__ import annotations

import logging
import os
import sys
import time
import warnings
from pathlib import Path

# Timestamps are UTC everywhere in this project (same convention as P2 and P3).
os.environ.setdefault("TZ", "UTC")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

# Walk upwards to the repository root so the notebook runs from any directory.
REPO_ROOT = next(
    path for path in [Path.cwd(), *Path.cwd().parents] if (path / "pyproject.toml").exists()
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The src modules decorate their loaders with st.cache_data. Outside a Streamlit
# runtime each decoration logs a warning; the notebook does not need them.
import streamlit  # noqa: E402, F401

logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)
logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(
    logging.ERROR
)

from src.utils import magasin, norges_bank, weather  # noqa: E402

# A script run has no notebook frontend, so keep plotting headless.
if "ipykernel" not in sys.modules:
    import matplotlib

    matplotlib.use("Agg")

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 120)

print("pandas:", pd.__version__)

# %% [markdown]
# ## 1. Norges Bank exchange rates, EUR + USD
#
# The API machinery lives in `src/utils/norges_bank.py`.
#
# Three properties of the EXR service need explicit handling:
#
# 1. **Series key syntax.** The path is `/EXR/{FREQ}.{BASE_CUR}.{QUOTE_CUR}.{TENOR}`.
# An `&` in the key is read as another dimension value,
# this leads to HTTP 404, the same response it gives for an empty window.
# 2. **`UNIT_MULT`.** The service states a base-10 exponent per series.
# The raw number is not NOK per unit when the exponent is non-zero.
# The module factors it in and keeps the divisor in the frame.
# 3. **Ambiguous 404.** An unknown code and a weekend-only window are indistinguishable.
# The module validates codes against the published codelist before it sends a request.
#
# The cell below calls `fetch_rates` against the live API over a short window.
# It exercises the request and the SDMX decoding.
# The `except` branch keeps the notebook runnable when the network is unavailable.
# %%
LIVE_START, LIVE_END = "2026-11-10", "2026-11-20"

try:
    live = norges_bank.fetch_rates(["EUR", "USD"], start=LIVE_START, end=LIVE_END)
    live_error = None
except Exception as exc:  # noqa: BLE001 - the notebook must still run offline
    live = pd.DataFrame(columns=["date", "currency", "nok_per_unit", "unit_mult"])
    live_error = f"{type(exc).__name__}: {exc}"

if live_error:
    print("live request failed:", live_error)
elif live.empty:
    print("live request returned no rows")
else:
    print(f"live rows: {len(live)}  window: {LIVE_START} -> {LIVE_END}")
    print(live.pivot_table(index="date", columns="currency", values="nok_per_unit"))

# %% [markdown]
# The normal path is `load()`.
# It reads the committed EUR/USD slice in `data/precomputed/norges_bank/` before the gitignored snapshot or a live request,
# so the figures stay reproducible after the provider revises and appends its series.
# %%
rates = norges_bank.load()
wide = norges_bank.pivot(rates)

print("rows:", len(rates))
print("currencies:", sorted(rates["currency"].unique()))
print("date range:", wide.index.min().date(), "->", wide.index.max().date())
print()
print(wide.tail(5).round(4).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, currency in zip(axes, ("EUR", "USD")):
    series = wide[currency].dropna()
    ax.plot(series.index, series.to_numpy(), linewidth=1)
    ax.set_title(f"NOK per {currency}")
    ax.set_ylabel("NOK")
    ax.grid(alpha=0.3)

fig.autofmt_xdate()
fig.tight_layout()

# %% [markdown]
# **Plot scope and units.** Both series are business-day observations:
#
# weekends and Norwegian banking holidays are absent, not interpolated.
# `nok_per_unit` is already divided by `unit_mult`, so a value is NOK per currency unit.
# The cell below prints the multiplier each loaded series carries.
# %%
multipliers = rates.groupby("currency")["unit_mult"].agg(
    lambda values: sorted(values.unique().tolist())
)
print("unit_mult by currency:", multipliers.to_dict())

# %% [markdown]
# ## 2. Timezone investigation
#
# The four sources do not share a time convention.
# Each subsection states what the source returns and what the project does with it.
#
# §2.5 collects the join rules.
# %% [markdown]
# ### 2.1 Magasinstatistikk: weekly, date-only, Norwegian calendar
#
# Every date in the series is a Sunday and the spacing is uniformly seven days:
# the key is the week-ending date, with no time of day and no timezone.
# The only field that carries a clock time is `next_publication_date`, and it is timezone-naive.
# %%
reservoir = magasin.load_all()
reservoir_dates = pd.to_datetime(reservoir["date"]).drop_duplicates().sort_values()

print("dates:", len(reservoir_dates))
print("weekday counts:", reservoir_dates.dt.day_name().value_counts().to_dict())
print("distinct gaps (days):", reservoir_dates.diff().dt.days.dropna().unique())
print("first/last:", reservoir_dates.min().date(), reservoir_dates.max().date())
print("sample next_publication_date:", reservoir["next_publication_date"].dropna().iloc[0])

# %% [markdown]
# ### 2.2 ENTSO-E: UTC, hourly and 15-minute
#
# Cross-border flows come from the ENTSO-E Transparency Platform.
# Request timestamps are formatted as `YYYYMMDDHHmm` in UTC by the installed library (`entsoe/_http.py`),
# and responses are parsed as UTC-aware timestamps.
# The notebook sets `TZ=UTC` before pandas is imported, so no local-time conversion enters the pipeline.
# %%
from entsoe import _http

stamp = pd.Timestamp("2024-03-31 12:00", tz="Europe/Oslo")
print("Oslo 12:00 ->", _http._format_timestamp(stamp), "(YYYYMMDDHHmm, UTC)")

# %% [markdown]
# ### 2.3 Open-Meteo: explicit UTC (`utc_offset_seconds = 0`)
#
# The archive response carries `utc_offset_seconds`.
# The project requests `timezone=UTC`, so the offset is zero and the timestamps are plain UTC.
# The probe spans the spring DST transition,
# and the UTC series returns all 24 hours of every day in the range, including 31 March.
# %%
import requests  # noqa: E402

try:
    response = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": 69.65,
            "longitude": 18.96,
            "start_date": "2024-03-30",
            "end_date": "2024-03-31",
            "hourly": "temperature_2m",
            "models": "era5",
            "timezone": "UTC",
        },
        timeout=60,
    )
    response.raise_for_status()
    probe = response.json()
except Exception as exc:  # noqa: BLE001 - the notebook must still run offline
    probe = None
    print("open-meteo probe failed:", f"{type(exc).__name__}: {exc}")

if probe is not None:
    hours = pd.to_datetime(probe["hourly"]["time"])
    print("utc_offset_seconds:", probe["utc_offset_seconds"])
    print("timezone:", probe["timezone"])
    print("hours returned:", len(hours))
    print(
        "hours on 2024-03-31:",
        int((hours.date == pd.Timestamp("2024-03-31").date()).sum()),
    )

# %% [markdown]
# ### 2.4 Norges Bank: business-day dates, fixed at 14:15 CET
#
# EXR series are indexed by business-day date, not by instant:
# one row per business day, and the `B` observation rule is the ECB concertation fixed at 14:15 CET.
# The committed slice therefore ends on the last published business day.
# Dates follow the Norwegian and TARGET banking calendars, so Norwegian holidays appear as gaps.
#
# The cell prints the current Oslo time beside the last date in the slice.
# That is the distinction that matters for a join:
# the fixing has a clock time, the key does not.
# %%
today = pd.Timestamp.now(tz="Europe/Oslo")
print("now (Oslo):", today.strftime("%Y-%m-%d %H:%M %Z"))
print("last rate date in the committed slice:", wide.index.max().date())

# %% [markdown]
# ### 2.5 Findings and join conventions
#
# | Source | Index / key | Timezone | Resolution | Join rule |
# |---|---|---|---|---|
# | Magasinstatistikk | `date` (Sunday) | none (date-only) | weekly | join on the calendar `date` |
# | ENTSO-E | timestamp | UTC | hourly / 15-minute | resample in UTC before aggregating |
# | open-meteo (ERA5) | timestamp | UTC (`utc_offset_seconds = 0`) | hourly | resample in UTC before aggregating |
# | Norges Bank | `date` (business day) | none (date-only) | daily | join on the calendar `date`, expect holiday gaps |
#
# Two conventions follow. Weekly joins use the Sunday label: resampling hourly UTC
# weather with `resample("W-SUN")` produces Sunday labels that match
# Magasinstatistikk, with no week shift. Daily joins use calendar dates, not
# instants: the 14:15 CET fixing and its UTC equivalent fall on the same date, so
# the date is the stable key.
#
# A local-time mistake would shift a daily join by one day and a weekly join by one
# week. The cell below checks the weekly rule on the 2024 NO3 weather cache, the
# year `weather.weather_frame` loads by default.
# %%
hourly = weather.weather_frame("NO3 (EL 3)")
weekly = hourly.resample("W-SUN").mean(numeric_only=True)
print("hourly rows:", len(hourly), "weekly rows:", len(weekly))
print("first three labels:", [str(stamp.date()) for stamp in weekly.index[:3]])
print("all labels are Sundays:", bool((weekly.index.day_name() == "Sunday").all()))

# %% [markdown]
# ## 3. River forecasting of NO3 reservoir filling
#
# The target is weekly reservoir filling in NO3, as a percentage of capacity.
# NO3 is also the region used for the CA3 SPC and LOF analysis, so the parts describe the same area.
#
# Three choices set the shape of the forecast:
#
# - **Weekly resolution.**
# Magasinstatistikk is published weekly, so the target cannot be finer.
# Hourly weather is aggregated to Sunday week-ending labels (§2.5).
# - **Two models.**
#     - `"lag"` is a River `LinearRegression` on lagged fillings, week-of-year seasonality and optional covariates, recursed one step at a time.
#     - `"snarimax"` is River `SNARIMAX` — the SARIMAX model, a seasonal ARIMA with an annual period — which forecasts the whole horizon in one call.
# - **Coverage-checked sources.**
# `sources` accepts `"magasin"`, `"weather"` and `"rates"`.
# Weeks without a covariate are dropped from training, and the usable row count is reported in `Forecast.meta`.
# A window that leaves too few rows raises instead of training on a short history.
# %%
from src.utils import forecast

filling = forecast.load_filling("NO3")
print("weeks:", len(filling))
print("range:", filling.index.min().date(), "->", filling.index.max().date())
print("mean/max/min (%):", round(filling.mean(), 1), round(filling.max(), 1), round(filling.min(), 1))

fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(filling.index, filling.to_numpy(), linewidth=1)
ax.set_title("NO3 magazine filling, percent of capacity")
ax.set_ylabel("%")
ax.grid(alpha=0.3)
fig.tight_layout()

# %% [markdown]
# ### 3.1 Source coverage and effective window
#
# This cell tests a 500-week window; the sweep and 26-week backtest later use
# 520 weeks, the largest window in the notebook. It fits the model with and
# without weather and prints the rows used, the last covariate date, and the
# prep-and-fit time. Both selections fit; the training row count reflects the
# rows left after dropping weeks with missing covariates.
# %%
for selection, exog in ((("magasin",), ()), (("magasin", "weather"), ("temperature", "precipitation"))):
    started = time.perf_counter()
    result = forecast.forecast_filling(
        "NO3", sources=selection, exog=exog, history_weeks=500, horizon_months=6,
        with_metrics=False,
    )
    print(
        f"{'+'.join(selection):<18} requested={result.meta['history_weeks_requested']} "
        f"window={result.meta['history_weeks_effective']} "
        f"training_rows={result.meta['training_rows']} "
        f"exog_to={result.meta['exog_last_observation']} "
        f"horizon={result.meta['horizon_weeks']}w "
        f"prep+fit={time.perf_counter() - started:.2f}s"
    )

# %% [markdown]
# ### 3.2 What settings are worth trying
#
# Two model families, three history lengths, with and without weather: twelve
# configurations, each scored on the same three consecutive 26-week windows, one
# step at a time. Three windows matter because one season cannot separate two close
# scores. This table answers the next-week question only; §3.4 asks the question the
# page ships.
# %%
started = time.perf_counter()
sweep = forecast.sweep("NO3", histories=(156, 260, 520), horizon_months=1, folds=3)
sweep_seconds = time.perf_counter() - started
print(
    f"sweep of {len(sweep)} configurations over "
    f"{int(sweep['windows'].max())} windows in {sweep_seconds:.1f} s"
)
print(
    sweep[
        ["model", "history_weeks", "sources", "mae_pct_points",
         "rmse_pct_points", "windows", "seconds"]
    ].to_string(index=False)
)

# %% [markdown]
# The sweep's one-step winner is `snarimax` on 156 weeks with weather, but that
# result is a look-ahead: each scored week is predicted with its own covariates,
# which no forecaster has at that week's origin. Scored with the previous week's
# weather, the only row knowable then, the same comparison is worse than magasin
# (1.2408 against 1.2085). The sweep is a diagnostic of the covariate block,
# not evidence that weather helps.
#
# A next-week number is not what the page ships either. The Streamlit forecast
# runs 26 weeks from one fit, and §3.4 scores exactly that; there the ranking
# turns over for the same reason, because production holds a single weather row
# for the whole horizon. The default stays 156 weeks of magasin because 26 weeks
# is the deployed horizon.
# %% [markdown]
# ### 3.3 The ARIMA order, and the mistake that was in it
#
# River's signature is `SNARIMAX(p, d, q, m, sp)`: `m` is the season length in weeks
# and `sp` is the seasonal autoregressive order. River builds the seasonal lags from
# `range(m - 1, m * sp, m)`, so `m = 1, sp = 52` produces 52 consecutive
# autoregressive lags, not an annual term.
#
# The row marked `m=1` below is that configuration, kept because it is the mistake:
# a different model that happens to share a name with the default. The other rows
# are genuine seasonal terms.
# %%
orders = (
    (1, 1, 0, 52, 1),
    (1, 1, 1, 52, 1),
    (1, 1, 0, 52, 2),
    (1, 1, 0, 26, 1),
    (1, 1, 0, 52, 0),
    (0, 1, 0, 52, 1),
    (1, 1, 0, 1, 52),
)
order_rows = []
p0_mae = None
for order in orders:
    metrics = forecast.backtest(
        model="snarimax",
        sources=("magasin",),
        exog=(),
        history_weeks=156,
        horizon_months=1,
        folds=3,
        snarimax_order=order,
    )
    if order == (0, 1, 0, 52, 1):
        p0_mae = float(metrics["mae_pct_points"])
    order_rows.append(
        {
            "order (p,d,q,m,sp)": str(order),
            "MAE": round(metrics["mae_pct_points"], 3),
            "RMSE": round(metrics["rmse_pct_points"], 3),
        }
    )
order_table = pd.DataFrame(order_rows).sort_values("MAE").reset_index(drop=True)
print(order_table.to_string(index=False))

# %% [markdown]
# The two-seasonal-term row is marginally better than the default and `sp = 0` is
# marginally worse; neither difference is large enough to change the order.
# Dropping the autoregressive part (`p = 0`) gives the worst score in the table
# (1.780 at the bottom of the MAE-sorted output). The `m = 1` configuration is
# second worst, matching a model with 52 plain AR lags.
# %% [markdown]
# ### 3.4 The horizon the page ships
#
# `DEFAULT_SETTINGS["horizon_months"]` is 6, so the forecast page draws 26 weeks
# from one fit. Nothing is refitted between the origin and the end of the block, so
# error accumulates week by week, and a next-week MAE says nothing about it.
#
# `multi_step_backtest` walks 14 origins across the last 78 weeks, one every four
# weeks, fits each configuration once per origin, forecasts 26 weeks and scores
# every one of them. The future covariates are the ones production uses:
# `forecast_filling` holds the last observed weather row for all 26 future weeks.
# The weather rows below therefore measure the held-weather assumption as much as
# the model, which is exactly what a user of the page gets.
# %%
multi_rows = []
multi = {}
for model in ("snarimax", "lag"):
    for history in (156, 260, 520):
        for selection in (("magasin",), ("magasin", "weather")):
            label = "+".join(selection)
            metrics = forecast.multi_step_backtest(
                "NO3",
                model=model,
                history_weeks=history,
                horizon_weeks=26,
                sources=selection,
            )
            multi[(model, history, label)] = metrics
            multi_rows.append(
                {
                    "model": model,
                    "history_weeks": history,
                    "sources": label,
                    "MAE": round(metrics["mae_pct_points"], 3),
                    "RMSE": round(metrics["rmse_pct_points"], 3),
                    "bias": round(metrics["bias_pct_points"], 3),
                    "origins": metrics["origin_count"],
                    "weeks scored": metrics["scored_weeks"],
                }
            )
multi_table = pd.DataFrame(multi_rows)
print(multi_table.to_string(index=False))

# %% [markdown]
# The table has twelve rows, two models by three histories by weather on and off,
# and it does not rank like the one-step table. For `snarimax`, weather is worse at
# every history and a longer history is worse too. The fixed lag model does the
# opposite on a magasin-only history: its pooled error falls as the history grows,
# and weather helps it only at 156 weeks. The 260- and 520-week lag rows are close;
# their order is not a finding.
#
# The lag rows are usable only because the model was fixed. It is fitted to
# convergence (500 ordered passes, `l2=0`) instead of the single optimiser pass that
# left the recursion explosive. Each recursive step is clamped to [0, 100] before
# it becomes the next input, and the number of clamped weeks plus the raw extremes
# are reported in `Forecast.meta` and in the page's caption. A raw path that is
# non-finite or beyond ±1000 % of capacity is refused with `UnstableForecastError`
# naming the configuration. The table scores the clamped path, so its error
# describes the figure the page shows.
#
# The default stays `snarimax` on 156 weeks of magasin. In a forecast investigation,
# `lag` 260/magasin fails the pre-registered origin-level Wilcoxon guard,
# the single-area guard (NO4), and the 4-week horizon guard,
# and neither model beats the seasonal mean baseline on every area: both lose to
# it on NO1 and NO5.
# %% [markdown]
# ### 3.5 Findings, measured
#
# The table below is built by the cell that computes every value in it. The notebook
# does not type result numbers into markdown: a hand-typed number drifts from the
# run, and the reader cannot tell which value is current.
#
# The 2016-2026 weather span is reproducible from a fresh clone: the backfill is
# committed under `data/precomputed/weather`, not only in the gitignored cache.
# %% {"tags": ["findings-table"]}
from handin.findings import Run

run = Run(part="CA4", source="notebooks/CA4/Proj-P4.py")

p0 = run.record(
    "ca4.order.p0",
    p0_mae,
    unit="pct points",
    precision=3,
    source=(
        "forecast.backtest(model='snarimax', history_weeks=156, folds=3, "
        "snarimax_order=(0,1,0,52,1))"
    ),
    cell="findings-table",
)

coverage = forecast.weather_coverage("NO3")
weather_hourly_rows = run.record(
    "ca4.weather.hourly_rows",
    coverage["hourly_rows"],
    unit="rows",
    source="forecast.weather_coverage('NO3')",
    superseded=["104,232"],
    cell="findings-table",
)
weather_weekly_rows = run.record(
    "ca4.weather.weekly_rows",
    coverage["weekly_rows"],
    unit="weeks",
    source="forecast.weather_coverage('NO3')",
    cell="findings-table",
)
start = run.record(
    "ca4.weather.start",
    coverage["start"],
    source="forecast.weather_coverage('NO3')",
    cell="findings-table",
)
end = run.record(
    "ca4.weather.end",
    coverage["end"],
    source="forecast.weather_coverage('NO3')",
    cell="findings-table",
)
magasin_weeks = run.record(
    "ca4.magasin.weekly_rows",
    len(filling),
    unit="weeks",
    source="len(forecast.load_filling('NO3'))",
)
scope = run.record(
    "ca4.weather.data_scope",
    "tracked",
    source="data/precomputed/weather/weather_electricity_NO3_2016-2026_c100_land3035_hourly.parquet",
)

started = time.perf_counter()
_ = forecast.weekly_weather("NO3")  # timed only; the frame is not used here
weather_seconds = time.perf_counter() - started

started = time.perf_counter()
chosen = forecast.forecast_filling("NO3", with_metrics=True)
forecast_seconds = time.perf_counter() - started

collapse = run.record(
    "ca4.weather.collapse_seconds",
    weather_seconds,
    unit="s",
    precision=2,
    stability="volatile",
    source="forecast.weekly_weather('NO3')",
    cell="findings-table",
)
forecast_s = run.record(
    "ca4.forecast.seconds",
    forecast_seconds,
    unit="s",
    precision=2,
    stability="volatile",
    source="forecast.forecast_filling('NO3', with_metrics=True)",
    cell="findings-table",
)

# sweep() returns rows sorted by MAE, so the first non-null row is the winner.
best = sweep.dropna(subset=["mae_pct_points"]).iloc[0]
history_rows = sweep.loc[
    (sweep["model"] == "snarimax") & (sweep["sources"] == "magasin")
].sort_values("history_weeks")
weather_rows = sweep.loc[
    (sweep["model"] == "snarimax") & (sweep["sources"] == "magasin+weather")
].sort_values("history_weeks")

# Two different "best" rows, kept apart on purpose. `best` is the one-step sweep
# winner; `default_row` is the settings the page actually runs. The notebook
# reports the default's error, because the page ships 26 weeks and the sweep
# scores one step — §3.4 has the deployed horizon, and that is what chose it.
default_row = history_rows.loc[
    history_rows["history_weeks"] == forecast.DEFAULT_SETTINGS["history_weeks"]
]
if default_row.empty:
    raise ValueError(
        "DEFAULT_SETTINGS history_weeks="
        f"{forecast.DEFAULT_SETTINGS['history_weeks']} is not in the sweep histories"
    )
default_row = default_row.iloc[0]
default_model = str(default_row["model"])
default_history = int(default_row["history_weeks"])
default_sources = str(default_row["sources"])

deployed = multi[(default_model, default_history, default_sources)]
held_weather = multi[(default_model, default_history, "magasin+weather")]

mae = run.record(
    "ca4.forecast.mae_pct_points",
    float(default_row["mae_pct_points"]),
    unit="pct points",
    precision=2,
    source=(
        "forecast.sweep('NO3', histories=(156, 260, 520), folds=3) "
        f"row {default_model} / {default_history} / {default_sources}"
    ),
    cell="findings-table",
)
relative = run.record(
    "ca4.forecast.mae_relative_pct",
    float(default_row["mae_relative_pct"]),
    unit="%",
    precision=2,
    source=(
        "forecast.sweep('NO3', histories=(156, 260, 520), folds=3) "
        f"row {default_model} / {default_history} / {default_sources}"
    ),
    cell="findings-table",
)
best_mae = run.record(
    "ca4.sweep.best_mae_pct_points",
    float(best["mae_pct_points"]),
    unit="pct points",
    precision=3,
    source="forecast.sweep('NO3', histories=(156, 260, 520), folds=3)",
    cell="findings-table",
)
mae_26 = run.record(
    "ca4.forecast.mae_26step_pct_points",
    float(deployed["mae_pct_points"]),
    unit="pct points",
    precision=2,
    source=(
        f"forecast.multi_step_backtest('NO3', model='{default_model}', "
        f"history_weeks={default_history}, horizon_weeks=26, "
        "sources=('magasin',))"
    ),
    cell="findings-table",
)
weather_26 = run.record(
    "ca4.weather.mae_26step_pct_points",
    float(held_weather["mae_pct_points"]),
    unit="pct points",
    precision=2,
    source=(
        f"forecast.multi_step_backtest('NO3', model='{default_model}', "
        f"history_weeks={default_history}, horizon_weeks=26, "
        "sources=('magasin', 'weather'))"
    ),
    cell="findings-table",
)
origins_26 = run.record(
    "ca4.forecast.mae_26step_origins",
    int(deployed["origin_count"]),
    unit="origins",
    source=(
        f"forecast.multi_step_backtest('NO3', model='{default_model}', "
        f"history_weeks={default_history}, horizon_weeks=26)['origin_count']"
    ),
    cell="findings-table",
)
windows = run.record(
    "ca4.forecast.windows",
    int(sweep["windows"].max()),
    unit="windows",
    source="forecast.sweep('NO3', histories=(156, 260, 520), folds=3)",
    cell="findings-table",
)
configs = run.record(
    "ca4.sweep.configs",
    len(sweep),
    unit="configurations",
    source="forecast.sweep('NO3', histories=(156, 260, 520), folds=3)",
    cell="findings-table",
)
sweep_s = run.record(
    "ca4.sweep.seconds",
    sweep_seconds,
    unit="s",
    precision=1,
    stability="volatile",
    source="forecast.sweep('NO3', histories=(156, 260, 520), folds=3)",
    cell="findings-table",
)

measurements = [
    (
        "Weekly vs hourly input",
        f"{weather_hourly_rows} hourly rows collapse to "
        f"{weather_weekly_rows} weekly rows in {collapse} s ({start} to {end})",
    ),
    (
        "Cost of one forecast",
        f"{forecast_s} s for {chosen.meta['horizon_weeks']} weeks ahead",
    ),
    (
        "Cost of the sweep",
        f"{configs} configurations over {windows} windows in {sweep_s} s",
    ),
    (
        "One-step sweep (look-ahead)",
        f"{best['model']} on {int(best['history_weeks'])} weeks, "
        f"{best['sources']}: MAE {best_mae} pct points; each week scored with "
        "its own covariates, so this is not a forecaster's comparison",
    ),
    (
        "Deployed default (one step)",
        f"{default_model} on {default_history} weeks, "
        f"{default_sources}: MAE {mae} pct points "
        f"({relative} % of mean filling) — the reported default MAE",
    ),
    (
        "Deployed horizon (26 weeks)",
        f"{origins_26} origins, {deployed['scored_weeks']} scored weeks: "
        f"{default_history} {default_sources} {mae_26} pct points "
        f"(bias {deployed['bias_pct_points']:+.2f}), "
        f"{default_history} magasin+weather {weather_26} — the horizon the page ships, "
        "not the one-step table, is "
        "what the default must be judged on",
    ),
    (
        "History length (magasin only)",
        " · ".join(
            f"{int(row.history_weeks)} wk: {row.mae_pct_points:.2f}"
            for row in history_rows.itertuples()
        ),
    ),
    (
        "Weather as a covariate",
        " · ".join(
            f"{int(row.history_weeks)} wk: {row.mae_pct_points:.2f}"
            for row in weather_rows.itertuples()
        )
        + " — lower only under the look-ahead one-step score (each week uses "
        "its own covariates); higher across the shipped 26 weeks, where the "
        "covariate is held constant",
    ),
    (
        "AR term removed",
        f"p=0: {p0} pct points MAE, the worst order tested; the m=1 mistake of "
        f"52 plain AR lags is second worst at {order_table['MAE'].iloc[-2]:.3f}",
    ),
]
# Show every measurement in full; pandas truncates cells at 50 characters by default.
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame(measurements, columns=["Question", "Measurement"]))

written = run.write("docs/CA4/findings.json")
print("wrote", written.relative_to(REPO_ROOT))

# %% [markdown]
# Two caveats belong with that table. The one-step numbers come from three windows
# in 2025-2026 and the ARIMA order was chosen on the same windows it is scored on,
# so the absolute error is optimistic; the ranking is the part that survives. The
# 26-week numbers carry the opposite bias: 14 origins cover the recent window, but
# the weather rows there score a covariate held constant for half a year, so they
# measure the shipped assumption rather than the value of weather.
# %% [markdown]
# ### 3.6 The chosen default, and what it produces
#
# The call below unpacks `DEFAULT_SETTINGS`, so the notebook shows the settings the
# app uses rather than a copy that can drift.
# %%
settings = dict(forecast.DEFAULT_SETTINGS)
result = forecast.forecast_filling("NO3", **settings)
print(
    "meta:",
    {
        key: result.meta[key]
        for key in (
            "model",
            "sources",
            "history_weeks_effective",
            "horizon_weeks",
            "clamped_weeks",
            "last_observation",
        )
    },
)
print("backtest:", {key: round(value, 3) for key, value in result.metrics.items()})
preview = result.to_frame().head(3)
preview["date"] = preview["date"].dt.strftime("%Y-%m-%d")
preview["fill_pct"] = preview["fill_pct"].round(2)
print(preview.to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(12, 4))
recent = result.history
ax.plot(
    recent.index,
    recent.to_numpy(),
    label=f"observed ({len(recent)} weeks)",
    linewidth=1.2,
)
ax.plot(result.index, result.mean, label="forecast", linewidth=2)
ax.axvline(result.index[0], color="grey", linestyle="--", linewidth=1)
ax.set_title(
    f"NO3 filling: {result.meta['horizon_weeks']}-week forecast, {result.meta['model']} model"
)
ax.set_ylabel("% of capacity")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()

# %% [markdown]
# ## 4. The Streamlit sketch
#
# The navigation below is what the app implements: one home page pointing at three
# groups, each group holding its pages, with the reservoir selection held in
# `st.session_state` so the map, the analyses and the forecast describe the same
# area. `streamlit_app.py` is the source of the structure.
# %% {"tags": ["figure:sketch"]}
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(11, 6))
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.9)
ax.axis("off")


def box(x, y, w, h, label, colour, size=9):
    """Draw a rounded box with a centred label."""
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                       linewidth=1.4, edgecolor=colour, facecolor=colour + "22")
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size)


def arrow(x1, y1, x2, y2):
    """Draw an arrow between two points."""
    ax.add_patch(
        FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                        linewidth=1, color="#555555")
    )


box(4.2, 4.85, 2.6, 0.75, "Home\n(links + current selection)", "#1f77b4")

groups = {
    "Reservoir": (0.35, ["Overview (chart + table)", "Analysis (STL / Spectrogram)", "Forecast"], "#2ca02c"),
    "Weather": (3.95, ["Quality (SPC / LOF)", "Map (GeoJSON)", "Weather vs filling"], "#ff7f0e"),
    "Market": (7.55, ["Cross-border flows", "Exchange rates"], "#9467bd"),
}
for title, (x, pages, colour) in groups.items():
    box(x, 3.55, 3.1, 0.65, title, colour, size=10)
    arrow(5.5, 4.85, x + 1.55, 4.2)
    for index, page in enumerate(pages):
        page_y = 2.7 - index * 0.8
        box(x, page_y, 3.1, 0.55, page, colour)
        # Each connector spans only the gap above its own box.
        source_y = 3.55 if index == 0 else page_y + 0.8
        arrow(x + 1.55, source_y, x + 1.55, page_y + 0.55)

# The selection strip sits below the lowest page row (1.10) with a clear gap.
box(0.35, 0.15, 10.3, 0.55,
    "session_state: selected area (e.g. NO3)  ·  weather source (open-meteo / CDS)  ·  timeframe",
    "#333333")
fig.tight_layout()

# %% [markdown]
# Two of the sketch's labels are the task's own vocabulary. The **SATV**, the
# seasonally adjusted temperature variations, is the high-pass signal behind the SPC
# limits on the quality page, with temperature as the default and precipitation
# selectable. **Weather vs filling** is the **SWC**, the sliding window correlation:
# a meteorological property against magazine filling, with the window length and the
# lag both selectable.

# %% [markdown]
# ## 5. Log
#
# The Norges Bank download was built as a module because three failure modes are easy to miss:
# an `&` in the key returns an empty 404, `UNIT_MULT` is a power of ten, and an unknown code
# is indistinguishable from a weekend. The notebook shows a live call and the
# committed EUR/USD slice, so the figures can be reproduced.
#
# The timezone section was quite useful. Magasinstatistikk is date-only with
# Sunday labels; ENTSO-E is UTC end to end; open-meteo returns `utc_offset_seconds=0`
# and keeps all 24 hours on the spring DST Sunday; Norges Bank is a business-day date
# fixed at 14:15 CET. That gave two join rules, weekly on the Sunday label and
# daily on the date, and the notebook checks the first on the 2024 weather cache.
#
# The forecast needed the most work. The first seasonal setting was wrong:
# `SNARIMAX` builds seasonal lags from `range(m - 1, m * sp, m)`, so `m = 1, sp = 52`
# produced 52 ordinary AR lags, not an annual term. The order table keeps that row
# because the mistake is the lesson.
#
# Fixing the backtest changed the weather answer twice. The sweep now scores each
# week with its own covariates, which is a look-ahead: with the previous week's
# weather, the only row a forecaster knows, it is worse than magasin. At the
# deployed 26 weeks both models hold a single weather row for the whole horizon,
# which also costs the default points. The sweep is a diagnostic, not evidence
# that weather helps; the 26-week table is what chose the default.
#
# The lag model needed its own fix: one optimiser pass left the recursion explosive,
# so the 26-week path left the physical range. Refitting to convergence, clamping each
# step and refusing a divergent path make the comparison usable.
#
# One backtest window became three because one 26-week window cannot separate two
# close scores, and the history window had to be pinned per origin because "156
# weeks" had silently widened for the newest fold.
#
# The pages were grouped into Reservoir, Weather and Market (§4), the table page
# became a tab in the overview, and every Matplotlib figure became Plotly under one
# theme. The map, the forecast animation, the sliding-window correlation page and
# exchange rates were added, and the area selector follows the map through
# `st.session_state`.
#
# For bonus tasks **waiting time** was chosen: `st.cache_data` sits on every data
# loader, and the slow ones show a named spinner. Error handling is present as well,
# but it was not specifically targeted.
#
# A long correlation window leaves temperature and filling only weakly correlated at
# zero lag, and near zero in the latest window, but strongly correlated at the
# longest leads in both directions, with opposite signs. That is the shared annual
# cycle, not a usable lead. Short windows flip the sign with the season, which is
# consistent with weather helping one step but not the deployed horizon.
