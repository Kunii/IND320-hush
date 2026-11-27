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
# Part 4 builds on the three earlier parts: the same Magasinstatistikk and
# weather plumbing, plus the Norges Bank exchange-rate series added for this
# round. The code that the Streamlit app also uses lives in `src/utils/`; this
# notebook is the executed hand-in and the place where the choices are argued.
#
# ### Structure
#
# 1. Norges Bank EUR and USD exchange rates — the download function, shown working.
# 2. Timezone investigation across Magasinstatistikk, ENTSO-E, open-meteo and Norges Bank.
# 3. A River-based forecast of NO3 magazine filling, with a settings sweep.
# 4. The Streamlit sketch and the navigation it implies.
# 5. Findings log and AI usage.

# %% [markdown]
# ## AI usage
#
# This notebook was drafted with an AI coding agent under my direction: I chose the scope, the region, the target and the
# defaults, reviewed every function, and ran the tests. The agent wrote the code
# and the prose drafts. No content in this hand-in was produced without being
# executed and checked in the cells below.

# %%
# %matplotlib inline

# %%
from __future__ import annotations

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

from src.utils import magasin, norges_bank, weather  # noqa: E402

# A script run has no notebook frontend, so keep plotting headless.
if "ipykernel" not in sys.modules:
    import matplotlib

    matplotlib.use("Agg")

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 120)

print("repository:", REPO_ROOT)
print("pandas:", pd.__version__)

# %% [markdown]
# ## 1. Norges Bank exchange rates — EUR and USD
#
# The download lives in `src/utils/norges_bank.py` rather than in a notebook cell,
# because three details of the EXR service fail silently if they are handled
# locally:
#
# 1. **The key.** `/EXR/{FREQ}.{BASE_CUR}.{QUOTE_CUR}.{TENOR}` — an `&` in the
#    wrong place is absorbed as a dimension value and the service answers *404 no
#    data*, the same status it uses for a genuinely empty window.
# 2. **`UNIT_MULT`.** The service publishes an exponent of ten *per series*:
#    USD carries `0`, while CHF and JPY carry `2`. Reading the raw number as NOK
#    per unit is a 100× error for 24 of the 39 live currencies.
# 3. **A 404 means "no rows".** An unknown code and a request covering only a
#    weekend are indistinguishable, so the module validates codes against the
#    published codelist before sending anything.
#
# The function below is `fetch_rates`, called live for a short window so the
# hand-in shows the service answering, not only a pinned file.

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
else:
    print(f"live rows: {len(live)}  window: {LIVE_START} -> {LIVE_END}")
    print(live.pivot_table(index="date", columns="currency", values="nok_per_unit"))

# %% [markdown]
# The figures in the rest of this notebook use `load()`, which reads the
# committed slice `data/precomputed/norges_bank/eur_usd_2015.parquet` (EUR and
# USD from 2015, 2,993 business days each) before it considers the live service.
# That is what makes the counts quoted below reproducible on the day of the
# defence: the provider appends a business day at a time, so a live fetch would
# return a longer series than the one the text was written against.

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
# **What the plot shows and what it does not.** Both series are daily business-day
# rates, so weekends and Norwegian holidays are absent rather than interpolated —
# 2026 has 225 shared business days with the ECB series, with the Norwegian
# holidays (Maundy Thursday, Ascension Day, Whit Monday) missing from Norges
# Bank's side. `nok_per_unit` is already normalised: the `unit_mult` column records
# the multiplier that was applied — `1` for a per-unit series such as USD, `100`
# for a per-hundred one such as CHF or JPY — so a CHF row with `unit_mult = 100`
# holds 11.62, not 1162.09.

# %%
print(rates.loc[rates["currency"] == "USD", "unit_mult"].value_counts().to_dict())

# %% [markdown]
# ## 2. Timezone differences between the four sources
#
# The four sources disagree about *what a timestamp means* before they disagree
# about values, so the investigation is a matter of measuring each one rather
# than reading documentation. The table below is what the cells establish.

# %% [markdown]
# ### 2.1 Magasinstatistikk — weekly, date-only, Norwegian calendar
#
# The series carries 1,664 dates from 1995-01-08 to 2026-11-22. Every one is a
# **Sunday** and every gap is exactly 7 days, so the key is the ISO week's end
# date with no time of day and no timezone: the value is a week's state, not an
# instant. `next_publication_date` is the only field with a clock time, and it is
# local (the sample below reads 13:00), which is consistent with NVE publishing
# during the Norwegian working day.

# %%
reservoir = magasin.load_all()
reservoir_dates = pd.to_datetime(reservoir["date"]).drop_duplicates().sort_values()

print("dates:", len(reservoir_dates))
print("weekday counts:", reservoir_dates.dt.day_name().value_counts().to_dict())
print("distinct gaps (days):", reservoir_dates.diff().dt.days.dropna().unique())
print("first/last:", reservoir_dates.min().date(), reservoir_dates.max().date())
print("sample next_publication_date:", reservoir["next_publication_date"].dropna().iloc[0])

# %% [markdown]
# ### 2.2 ENTSO-E — UTC, hourly
#
# The cross-border flows come from the ENTSO-E Transparency Platform through the
# `entsoe` package. Two lines in the installed library fix the interpretation:
# requests are formatted as `YYYYMMDDHHmm` **in UTC**
# (`.venv/lib/python3.12/site-packages/entsoe/_http.py`), and responses are
# parsed as "tz-aware UTC datetime" (`entsoe/_xml.py`). The P2 notebook sets
# `TZ=UTC` before pandas is imported for the same reason. There is therefore no
# local-time step anywhere in that path, and the app's flow chart labels its axis
# accordingly.

# %%
from entsoe import _http

stamp = pd.Timestamp("2024-03-31 12:00", tz="Europe/Oslo")
print("Oslo 12:00 ->", _http._format_timestamp(stamp), "(YYYYMMDDHHmm, UTC)")

# %% [markdown]
# ### 2.3 open-meteo — UTC when asked, and it says so
#
# The ERA5 archive returns a `utc_offset_seconds` field with every response. The
# project requests `timezone=UTC`, so the offset is 0 and the timestamps are
# plain UTC hours. The check below uses the spring DST weekend: a local-time
# series would be missing 02:00 on 31 March, a UTC series is not.

# %%
import requests  # noqa: E402

probe = requests.get(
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
).json()

hours = pd.to_datetime(probe["hourly"]["time"])
print("utc_offset_seconds:", probe["utc_offset_seconds"])
print("timezone:", probe["timezone"])
print("hours returned:", len(hours))
print("hours on 2024-03-31:", int((hours.date == pd.Timestamp("2024-03-31").date()).sum()))

# %% [markdown]
# ### 2.4 Norges Bank — business-day dates, 14:15 CET fixing
#
# The EXR series publishes calendar dates, not instants: one row per business day,
# with the observation rule `C` = *ECB concertation time 14:15 CET*. A request
# made before about 14:15 CET on a working day returns the previous business day,
# and a window containing only today returns 404 — which is why the module treats
# 404 as "no rows". The date is a Norwegian/TARGET banking day, so a NOK series
# and an ECB series differ by exactly the Norwegian holidays.

# %%
today = pd.Timestamp.now(tz="Europe/Oslo")
print("now (Oslo):", today.strftime("%Y-%m-%d %H:%M %Z"))
print("last rate date in the committed slice:", wide.index.max().date())

# %% [markdown]
# ### 2.5 Findings, and what the joins do about it
#
# | Source | Key | Timezone | Resolution | Consequence |
# |---|---|---|---|---|
# | Magasinstatistikk | date (Sunday) | none, date-only | weekly | join on the date; never on a timestamp |
# | ENTSO-E | timestamp | UTC | hourly / 15-min | can be resampled to anything above UTC |
# | open-meteo (ERA5) | timestamp | UTC (`utc_offset_seconds = 0`) | hourly | same |
# | Norges Bank | date | none, business days | daily | join on the date; expect holiday gaps |
#
# No conversion is needed, but two conventions are:
#
# - **Weekly joins use the Sunday date.** Resampling hourly UTC weather with
#   `resample("W-SUN")` produces exactly those labels, so weather and filling
#   align without a shift.
# - **Daily joins use the date, not the instant.** A rate published 14:15 CET
#   belongs to that calendar day in both Oslo and UTC, so no date changes hands.
#
# A local-time mistake would show up as a one-day offset on daily joins and a
# one-week offset on the weekly ones; the checks above are what rule both out.
#
# The row count printed next uses the shipped 2024 cache only — the smallest
# file that shows the Sunday labels. §3.5 measures everything the forecast can
# read, including the 2016–2026 backfill, so its count is larger and its span
# starts in 2016. Both are correct for their scope.

# %%
hourly = weather.weather_frame("NO3 (EL 3)")
weekly = hourly.resample("W-SUN").mean(numeric_only=True)
print("hourly rows:", len(hourly), "weekly rows:", len(weekly))
print("first three labels:", [str(stamp.date()) for stamp in weekly.index[:3]])
print("all labels are Sundays:", bool((weekly.index.day_name() == "Sunday").all()))

# %% [markdown]
# ## 3. Forecasting NO3 magazine filling with River
#
# The target is the weekly filling of NO3 as a percentage of capacity. NO3
# continues the CA3 narrative — the SPC and LOF pages already analyse that area,
# so the forecast and the anomaly pages talk about the same reservoir system.
#
# Three choices define the shape of the function:
#
# - **Resolution: weekly.** Magasinstatistikk is published weekly, so it is the
#   finest resolution at which the target exists. Daily or hourly inputs would
#   have to be interpolated from the weekly series, which invents the motion the
#   model is supposed to predict. The hourly weather is aggregated to the same
#   week-ending-Sunday labels (§2.5), and the cost of that aggregation is
#   measured below rather than assumed.
# - **Two models.** `"lag"` is a River `LinearRegression` on lagged fillings,
#   week-of-year seasonality and optional covariates, forecast recursively.
#   `"snarimax"` is River's `SNARIMAX` (seasonal ARIMA, period 52), which
#   forecasts the whole horizon in one call.
# - **Coverage-checked sources.** `sources` selects `"magasin"`, `"weather"`
#   and/or `"rates"`. A request for ten years of history *and* a weather
#   covariate cannot be honoured when the weather only covers some years, so the
#   function truncates to the overlap and reports the effective window in
#   `Forecast.meta` instead of silently training on missing rows.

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
# ### 3.1 What the sources actually cover
#
# The two runs below ask for the same 500 weeks of history, once with the
# covariate and once without. The effective window is the answer to "can this
# source be used at all?", and it is printed rather than hidden.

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
# step at a time. The window count matters — one window is a single autumn, and a
# single autumn cannot tell 1.2 from 1.4. This table answers the next-week
# question only; §3.4 asks the one the page actually ships.

# %%
import time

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
# The one-step winner is `snarimax` on 156 weeks **with** weather, at 1.054 against
# 1.208 for the same model without it: once every scored week is predicted with
# its own covariates, temperature and precipitation are worth about 0.15 points
# next week, and they are ahead at all three history lengths. That reverses what
# this notebook first reported — the old run scored week N with week N-1's
# covariates, which made the weather block stale by construction.
#
# A next-week number is not what the page ships. The Streamlit forecast runs 26
# weeks from one fit, and §3.4 scores exactly that; there the ranking turns over,
# because the model holds a single weather row for the whole horizon. The default
# stays 156 weeks of magasin because 26 weeks is the deployed horizon — not
# because this table prefers it.

# %% [markdown]
# ### 3.3 The ARIMA order, and the mistake that was in it
#
# River's signature is `SNARIMAX(p, d, q, m, sp)`: `m` is the season length in
# weeks and `sp` is the seasonal autoregressive order. River builds the seasonal
# lags from `range(m - 1, m * sp, m)`, so with `m = 1` the "seasonal" terms are
# plain consecutive AR lags — 52 of them, in the version this notebook first ran.
# A model with 52 consecutive AR lags is not a seasonal model, and it was scored
# as one.
#
# The row marked `m=1` below is that mistake, kept visible. Everything else is a
# genuine seasonal term at an annual period.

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
# Reading it: the two-seasonal-term row edges the default by about 0.02 points,
# which is inside the noise of 78 scored weeks, and `sp = 0` — no seasonal term —
# costs about 0.03. The expensive omission is the autoregressive part: `p = 0`
# costs about 0.6 points and is the worst row in the table. The `m = 1` mistake of
# 52 plain AR lags under a seasonal name is second worst — a different model that
# happens to share a name, not the default with a setting changed. The whole table
# also moved when the backtest was fixed, so these are not the numbers an earlier
# draft quoted.

# %% [markdown]
# ### 3.4 The horizon the page ships
#
# `DEFAULT_SETTINGS["horizon_months"]` is 6, so the forecast page draws 26 weeks
# produced by one fit. Nothing is refitted between the origin and the end of the
# block, so error accumulates month by month, and a next-week MAE says nothing
# about it.
#
# `multi_step_backtest` walks 14 origins across the last 78 weeks, one every four
# weeks, fits each configuration once per origin, forecasts 26 weeks and scores
# every one of them. The future covariates are the ones production uses:
# `forecast_filling` holds the last observed weather row for all 26 future weeks.
# The weather rows below therefore measure the held-weather assumption as much as
# the model — which is exactly what a user of the page gets.

# %%
multi_rows = []
multi = {}
for history in (156, 260, 520):
    for selection in (("magasin",), ("magasin", "weather")):
        label = "+".join(selection)
        metrics = forecast.multi_step_backtest(
            "NO3",
            model="snarimax",
            history_weeks=history,
            horizon_weeks=26,
            sources=selection,
        )
        multi[(history, label)] = metrics
        multi_rows.append(
            {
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
# The ranking reverses. At 26 weeks the magasin-only models are 12.5–16.8 points
# out and the weather models 30.8–32.3: weather costs about 20 points, the
# opposite of its one-step gain. The cause is the shipped future path, not the
# covariate — `_snarimax_forecast` repeats the last observed weather row for all
# 26 weeks, so a mild October keeps being mild into February. A held covariate is
# a stated assumption; here it is a wrong one, and replacing it with a climatology
# or a weather forecast is deferred.
#
# The default is still the best of the six at this horizon: 156 weeks, magasin
# only, MAE 12.513 over 364 scored weeks, bias +4.95, RMSE 16.78, 14 origins.
# Longer histories are worse at every source setting, and the bias flips sign
# between samples, so 12.5 is not a precise number — but it is the honest error of
# the figure the page prints, and 26 weeks is the horizon the page ships. That is
# why the default is chosen here and not on §3.2's table, which measures the
# next-week update of the same forecast.

# %% [markdown]
# ### 3.5 Findings, measured
#
# Every figure below is computed in the cell that prints it. Nothing in this
# section is typed by hand, because the hand-typed version of this table drifted
# from the run — row counts double-counted the shipped 2024 file, and a timing was
# quoted from a run that no longer existed.
#
# The 2016–2026 span is reproducible from a fresh clone: the backfill is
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
hourly = run.record(
    "ca4.weather.hourly_rows",
    coverage["hourly_rows"],
    unit="rows",
    source="forecast.weather_coverage('NO3')",
    superseded=["104,232"],
    cell="findings-table",
)
weekly = run.record(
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
weekly_weather = forecast.weekly_weather("NO3")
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
].iloc[0]
deployed = multi[(int(default_row["history_weeks"]), str(default_row["sources"]))]
held_weather = multi[(int(default_row["history_weeks"]), "magasin+weather")]

mae = run.record(
    "ca4.forecast.mae_pct_points",
    float(default_row["mae_pct_points"]),
    unit="pct points",
    precision=2,
    source=(
        "forecast.sweep('NO3', histories=(156, 260, 520), folds=3) "
        "row snarimax / 156 / magasin"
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
        "row snarimax / 156 / magasin"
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
        "forecast.multi_step_backtest('NO3', model='snarimax', "
        "history_weeks=156, horizon_weeks=26, sources=('magasin',))"
    ),
    cell="findings-table",
)
weather_26 = run.record(
    "ca4.weather.mae_26step_pct_points",
    float(held_weather["mae_pct_points"]),
    unit="pct points",
    precision=2,
    source=(
        "forecast.multi_step_backtest('NO3', model='snarimax', "
        "history_weeks=156, horizon_weeks=26, sources=('magasin', 'weather'))"
    ),
    cell="findings-table",
)
origins_26 = run.record(
    "ca4.forecast.mae_26step_origins",
    int(deployed["origin_count"]),
    unit="origins",
    source="forecast.multi_step_backtest('NO3', horizon_weeks=26)['origin_count']",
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
        f"{hourly} hourly rows collapse to {weekly} weekly rows in "
        f"{collapse} s ({start} to {end})",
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
        "Best configuration (one step)",
        f"{best['model']} on {int(best['history_weeks'])} weeks, "
        f"{best['sources']}: MAE {best_mae} pct points",
    ),
    (
        "Deployed default (one step)",
        f"{default_row['model']} on {int(default_row['history_weeks'])} weeks, "
        f"{default_row['sources']}: MAE {mae} pct points "
        f"({relative} % of mean filling) — the reported default MAE",
    ),
    (
        "Deployed horizon (26 weeks)",
        f"{origins_26} origins, {deployed['scored_weeks']} scored weeks: "
        f"156 magasin {mae_26} pct points "
        f"(bias {deployed['bias_pct_points']:+.2f}), 156 magasin+weather "
        f"{weather_26} — the default is chosen here, not on the one-step table",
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
        + " — below magasin at every length one step ahead; about 20 points "
        "above it across the shipped 26 weeks",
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

run.write("docs/CA4/findings.json")

# %% [markdown]
# Two caveats belong with that table. The one-step numbers come from three windows
# in 2025–2026 and the ARIMA order was chosen on the same windows it is scored on,
# so the absolute error is optimistic; the *ranking* is the part that survives.
# The 26-week numbers carry the opposite bias: 14 origins is a fair sample, but the
# weather rows there score a covariate held constant for half a year, so they
# measure the shipped assumption rather than the value of weather.

# %% [markdown]
# ### 3.6 The chosen default, and what it produces

# %%
settings = dict(forecast.DEFAULT_SETTINGS)
result = forecast.forecast_filling(
    "NO3",
    model=settings["model"],
    history_weeks=settings["history_weeks"],
    horizon_months=settings["horizon_months"],
    lags=settings["lags"],
    sources=settings["sources"],
    exog=settings["exog"],
    snarimax_order=settings["snarimax_order"],
)
print(
    "meta:",
    {
        key: result.meta[key]
        for key in (
            "model",
            "sources",
            "history_weeks_effective",
            "horizon_weeks",
            "last_observation",
        )
    },
)
print("backtest:", {key: round(value, 3) for key, value in result.metrics.items()})
print(result.to_frame().head(3).round(2).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(12, 4))
recent = result.history.iloc[-156:]
ax.plot(recent.index, recent.to_numpy(), label="observed (3 years)", linewidth=1.2)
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
# The navigation below is what the app implements: one home page pointing at
# three groups, each group holding its pages, with the reservoir selection held
# in `st.session_state` so the map, the analyses and the forecast all talk about
# the same area.

# %% {"tags": ["figure:sketch"]}
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(11, 6))
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.9)
ax.axis("off")


def box(x, y, w, h, label, colour, size=9):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                       linewidth=1.4, edgecolor=colour, facecolor=colour + "22")
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size)


def arrow(x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                        linewidth=1, color="#555555")
    )


box(4.2, 4.85, 2.6, 0.75, "Home\n(links + current selection)", "#1f77b4")

groups = {
    "Reservoir": (0.35, ["Overview (chart + table)", "Analysis (STL / SPC / LOF)", "Forecast"], "#2ca02c"),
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
# ## 5. Log
#
# I started by converting the assignment to `docs/CA4/task.md` and turning every
# bullet into a checklist; in the earlier rounds the failure mode was answering a
# question the text did not ask.
#
# The Norges Bank download was already built for CA4, so the notebook's job there
# was to show it working: a live request for a two-week window, then the committed
# EUR/USD slice for every figure, with the `UNIT_MULT` trap and the business-day
# gaps explained rather than hidden.
#
# The timezone section was the most useful hour. The four sources disagree in
# three different ways: Magasinstatistikk is 1,664 Sunday dates with no clock at
# all; ENTSO-E is UTC end to end, because the installed library formats requests in
# UTC and parses responses as UTC; open-meteo returns `utc_offset_seconds = 0` and
# does not skip the 02:00 hour on the spring DST Sunday; Norges Bank is a
# business-day date fixed at 14:15 CET. That produced two rules — join weekly
# series on the Sunday label, join daily series on the date — and section 2 ends by
# checking the first one.
#
# The forecast took the most iteration, and the last iteration mattered most. My
# first seasonal setting was wrong: River's `SNARIMAX` takes `(p, d, q, m, sp)` and
# builds seasonal lags from `range(m - 1, m * sp, m)`, so my `m = 1, sp = 52`
# produced 52 ordinary AR lags rather than an annual term. The order table keeps
# that row, because the mistake is the lesson.
#
# Fixing the backtest changed the weather answer twice. Each scored week now uses
# its own covariates and each origin trains on exactly the history it names, and
# with that weather improves the next-week score at every length — 1.054 against
# 1.208 at 156 weeks — the opposite of what this notebook first reported. But the
# page ships 26 weeks from one fit, and there the model holds a single weather row
# for the whole horizon: that path costs about 20 points, 32.3 against 12.5. The
# default stays 156 weeks of magasin, chosen on the deployed horizon, not on the
# one-step table. Both numbers are here because either alone misleads.
#
# One backtest window became three for the same reason — a single autumn cannot
# separate 1.2 from 1.4 — and every number moved again when the history window
# stopped widening: "156 weeks" had meant 208 for the newest fold.
#
# On the Streamlit side I grouped the pages into Reservoir, Weather and Market,
# merged the old table page into a Reservoir overview with tabs, replaced every
# Matplotlib figure with Plotly, and added the map, the forecast page with its
# animation, the correlation page and exchange rates. The old area selector now
# follows the map selection.
#
# The least glamorous change would have broken the hand-in: the map read its
# geometry from `data/cache`, which is gitignored, so the deployed app would have
# had no polygons. The shapefiles were tracked all along;
# `scripts/build_geojson.py` converts them into `data/precomputed/geojson` and the
# page reads there.
