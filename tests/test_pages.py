"""Tests for the CA4 Streamlit pages: default renders and the pure helpers.

``AppTest`` drives the real page scripts against the shipped caches, so a page
that raises on load or forgets to publish its session state fails here. Plotly
point selections cannot be produced by ``AppTest``, so the click path is covered
by the browser probe instead; the label-matching helpers are unit-tested.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from shapely.geometry import shape
from streamlit.testing.v1 import AppTest

from src.streamlit.pages import map_page
from src.utils import forecast, magasin

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGES = REPO_ROOT / "src" / "streamlit" / "pages"

PRICE = map_page.MODE_PRICE
WATER = map_page.MODE_WATER


def page(name: str, timeout: int = 300) -> AppTest:
    return AppTest.from_file(str(PAGES / name), default_timeout=timeout)


# --- Map: default render and the time control --------------------------------


def test_map_page_renders_the_latest_week_without_a_selection():
    at = page("map_page.py")
    at.run()
    assert not at.exception
    assert at.radio[0].value == PRICE

    latest = map_page.week_options()[-1]
    assert at.select_slider[0].label == "Week ending"
    assert at.select_slider[0].value == latest
    assert at.session_state["selected_week"] == latest.strftime("%Y-%m-%d")
    assert "No area selected yet" in at.caption[0].value


def test_map_radio_offers_the_country_family():
    at = page("map_page.py")
    at.run()
    assert not at.exception
    assert map_page.MODE_COUNTRY in at.radio[0].options


def test_map_country_mode_renders_without_error():
    at = page("map_page.py")
    at.run()
    at.radio[0].set_value(map_page.MODE_COUNTRY).run()
    assert not at.exception
    assert at.radio[0].value == map_page.MODE_COUNTRY


def test_map_week_slider_publishes_an_iso_date():
    at = page("map_page.py")
    at.run()
    earlier = map_page.week_options()[10]
    at.select_slider[0].set_value(earlier).run()
    assert not at.exception
    assert at.session_state["selected_week"] == earlier.strftime("%Y-%m-%d")
    assert at.caption[0].value.startswith("No area selected")


# --- Map: label matching -----------------------------------------------------


@pytest.mark.parametrize(
    ("label", "mode", "expected"),
    [
        ("NO 4", PRICE, "NO4"),
        (" NO4 ", PRICE, "NO4"),
        ("East", WATER, "East"),
        ("North", WATER, "North"),
    ],
)
def test_normalise_matches_the_session_form(label, mode, expected):
    assert map_page._normalise(label, mode) == expected


def test_outline_matches_a_raw_geojson_key():
    """The GeoJSON says ``NO 4``; session state says ``NO4``."""
    feature = {"properties": {"budomr": "NO 4"}}
    assert map_page._key(feature, PRICE) == "NO 4", "locations need the raw key"
    assert map_page._is_selected(feature, PRICE, "NO4")
    assert not map_page._is_selected(feature, PRICE, "NO5")
    assert not map_page._is_selected(feature, PRICE, None)


def test_outline_matches_a_water_group():
    feature = {"properties": {"group": "West", "vass": 2}}
    assert map_page._key(feature, WATER) == "West"
    assert map_page._is_selected(feature, WATER, "West")
    assert not map_page._is_selected(feature, WATER, "East")


def test_country_geojson_is_one_dissolved_no_feature():
    collection = map_page.country_geojson()
    assert len(collection["features"]) == 1

    feature = collection["features"][0]
    assert feature["properties"]["budomr"] == "NO 0"

    geometry = shape(feature["geometry"])
    assert geometry.geom_type in {"Polygon", "MultiPolygon"}
    assert not geometry.is_empty
    assert geometry.is_valid


def test_country_feature_matches_no0():
    feature = map_page.country_geojson()["features"][0]
    assert map_page._is_selected(feature, map_page.MODE_COUNTRY, "NO0")
    assert not map_page._is_selected(feature, map_page.MODE_COUNTRY, "NO1")


# --- Map: filling at a chosen week -------------------------------------------


def test_filling_values_stop_at_the_selected_week():
    options = map_page.week_options()
    week = options[len(options) // 2]
    frame = map_page.filling_values(week.strftime("%Y-%m-%d"))

    assert not frame.empty
    assert bool((frame["date"] <= week).all())
    assert not bool(frame.duplicated(["area_type", "area_number"]).any())
    assert {"EL", "NO", "VASS"} <= set(frame["area_type"])

    # The row kept per area is the last observation at or before that week, not
    # simply the latest observation in the file.
    raw = magasin.load_all()
    raw = raw.loc[raw["date"] <= week].sort_values("date")
    expected = raw.groupby(["area_type", "area_number"])["date"].max()
    kept = frame.set_index(["area_type", "area_number"])["date"]
    assert kept.eq(expected).all()

    assert map_page.filling_values()["date"].max() > week


def test_filling_values_include_the_national_aggregate():
    frame = map_page.filling_values()
    national = frame.loc[frame["area_type"] == "NO"]
    assert len(national) == 1

    row = national.iloc[0]
    assert row["area_number"] == 0
    assert math.isfinite(row["fill_pct"])
    assert row["date"] <= map_page.week_options()[-1]


# --- Forecast page -----------------------------------------------------------


def test_forecast_page_renders_the_default_forecast():
    at = page("forecast_page.py", timeout=600)
    at.run()
    assert not at.exception
    assert at.selectbox[0].value == forecast.DEFAULT_AREA
    assert at.radio[0].value == forecast.DEFAULT_SETTINGS["model"]
    assert [metric.label for metric in at.metric] == [
        "26-week MAE",
        "26-week RMSE",
        "Bias",
        "Scored weeks",
    ]
    assert all("Exogenous" not in widget.label for widget in at.multiselect), (
        "a source uses all its variables; there is no separate exog control"
    )


def test_forecast_page_tiles_show_the_26_week_score():
    """The default 6-month horizon scores a whole 26-week path, not one step."""
    at = page("forecast_page.py", timeout=600)
    at.run()
    assert not at.exception

    mae, rmse, bias, scored = at.metric
    for metric in (mae, rmse, bias):
        assert metric.value.endswith("pct")
        assert math.isfinite(float(metric.value.split()[0])), metric.value
    assert "nan" not in bias.value.lower()
    assert int(scored.value) >= 26, "a 26-week horizon scores at least one block"


def test_forecast_page_shows_the_divergence_error(monkeypatch):
    """A divergent raw path renders its message instead of a chart or tiles."""

    def unstable(*args, **kwargs):
        raise forecast.UnstableForecastError(
            "Numerically unstable lag forecast for area NO2: raw prediction "
            "is outside +/-1000 % (area=NO2, model=lag). Shorten history_weeks."
        )

    monkeypatch.setattr(forecast, "multi_step_backtest", unstable)
    at = page("forecast_page.py", timeout=600)
    # A unique as_of keeps this run out of the page's cached default result.
    at.session_state["selected_week"] = "2025-03-02"
    at.run()

    assert not at.exception
    assert at.error, "the error state must say what to change"
    assert "Numerically unstable lag forecast for area NO2" in at.error[0].value
    assert not at.metric, "no tile may be drawn for a refused path"
    assert not at.get("plotly_chart"), "no chart may be drawn for a refused path"
    assert at.selectbox[0].value == forecast.DEFAULT_AREA, "the controls stay usable"


def test_forecast_lag_model_exposes_the_lag_selection():
    at = page("forecast_page.py", timeout=600)
    at.run()
    at.radio[0].set_value("lag").run()
    assert not at.exception

    lags = next(widget for widget in at.multiselect if widget.label == "Target lags [weeks]")
    assert list(lags.value) == list(forecast.DEFAULT_SETTINGS["lags"])


def test_forecast_uses_the_map_week_as_as_of():
    at = page("forecast_page.py", timeout=600)
    at.session_state["selected_week"] = "2025-01-05"
    at.run()
    assert not at.exception

    meta = json.loads(at.json[0].value)
    assert meta["as_of"] == "2025-01-05"
    assert pd.Timestamp(meta["last_observation"]) <= pd.Timestamp("2025-01-05")


# --- Analysis page: the water selection maps to VASS -------------------------


def test_analysis_maps_a_water_selection_to_vass():
    at = page("reservoir_analysis.py", timeout=600)
    at.session_state["selected_area"] = "East"
    at.run()
    assert not at.exception
    assert at.radio(key="ca3_analysis_area_type").value == "VASS"
    assert at.selectbox(key="ca3_analysis_area_number_VASS").value == 1
    assert any("VASS 1" in caption.value for caption in at.caption)


def test_analysis_maps_a_country_selection_to_no():
    at = page("reservoir_analysis.py", timeout=600)
    at.session_state["selected_area"] = "NO0"
    at.run()
    assert not at.exception
    assert at.radio(key="ca3_analysis_area_type").value == "NO"
    assert at.selectbox(key="ca3_analysis_area_number_NO").value == 0
