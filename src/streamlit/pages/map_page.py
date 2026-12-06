"""Map page: Magasinstatistikk areas as GeoJSON, coloured by value.

Two geometry families are shipped as GeoJSON in EPSG:4326, converted once from
the NVE shapefiles; the whole country is dissolved from the price polygons at
runtime, so all three Magasinstatistikk families are selectable:

* **Price areas** — ``data/precomputed/geojson/electricity_areas.geojson`` (the
  Budområder layer, ``NO 1``–``NO 5``).
* **Country (NO)** — those five polygons dissolved into the single ``NO 0``
  region Magasinstatistikk reports.
* **Water areas** — the five NVE regions dissolved into the three
  Magasinstatistikk VASS groups the app already uses (East = RS + RØ, West = RV,
  North = RM + RN).

The fourth colour mode is a weather property on the price polygons. Color comes
from a value the page computes for the chosen time: filling in percent at the
selected week-ending date (price/country/water areas) or an aggregated weather
property (mean temperature or total precipitation over the chosen month).
Clicking an area's marker selects it: the outline thickens, and the same
``selected_area`` session-state entry is read by the reservoir and forecast
pages.

Streamlit surfaces *point* selections from a Plotly chart, not polygon clicks, so
each polygon carries one invisible marker at its representative point and that is
what the click hits. The alternative — ``plotly_click`` from Dash — is not
available inside Streamlit.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import plotly.graph_objects as go
from shapely.geometry import shape as shapely_shape
import streamlit as st

from src.utils import plot_theme  # noqa: F401  (sets the Plotly default template)

from src.utils import magasin, weather

REPO_ROOT = Path(__file__).resolve().parents[3]
# Committed geometry: ``data/cache`` is gitignored, so the map would have no
# polygons on a fresh clone or on Streamlit Cloud. ``scripts/build_geojson.py``
# regenerates these from the tracked shapefiles.
GEOJSON_DIR = REPO_ROOT / "data" / "precomputed" / "geojson"

# Magasinstatistikk VASS groups, matching the weather caches and the CA3 app.
PRECIPITATION_GROUPS = {
    "East": ("RS", "RØ"),
    "West": ("RV",),
    "North": ("RM", "RN"),
}
VASS_NUMBERS = {"East": 1, "West": 2, "North": 3}

MODE_PRICE = "Price area"
MODE_COUNTRY = "Country (NO)"
MODE_WATER = "Water area"
MODE_WEATHER = "Weather property"


@st.cache_data(show_spinner="Loading data...")
def _geojson(name: str) -> dict:
    """Read one shipped GeoJSON file."""
    return json.loads((GEOJSON_DIR / name).read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Loading data...")
def water_areas_geojson() -> dict:
    """Dissolve the five NVE regions into the three VASS groups."""
    regions = gpd.read_file(GEOJSON_DIR / "precipitation_areas.geojson")
    features = []
    for group, codes in PRECIPITATION_GROUPS.items():
        subset = regions.loc[regions["REGION"].isin(codes)]
        if subset.empty:
            continue
        geometry = subset.geometry.union_all()
        features.append(
            {
                "type": "Feature",
                "properties": {"group": group, "vass": VASS_NUMBERS[group]},
                "geometry": geometry.__geo_interface__,
            }
        )
    return {"type": "FeatureCollection", "features": features}


@st.cache_data(show_spinner="Loading data...")
def country_geojson() -> dict:
    """Dissolve the five price areas into the single ``NO 0`` feature."""
    areas = gpd.read_file(GEOJSON_DIR / "electricity_areas.geojson")
    geometry = areas.geometry.union_all()
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                # ``_key`` and ``_normalise`` already map "NO 0" to "NO0", so
                # the existing click/selection path works unchanged.
                "properties": {"budomr": "NO 0"},
                "geometry": geometry.__geo_interface__,
            }
        ],
    }


@st.cache_data(show_spinner="Loading data...")
def filling_values(week: str | None = None) -> pd.DataFrame:
    """Weekly filling in percent for every EL, NO and VASS area at ``week``.

    ``week`` is an ISO date string; rows after it are dropped before the last
    observation per area is taken, so a past week shows that week's filling
    rather than today's.
    """
    frame = magasin.load_all()
    frame = frame.sort_values("date")
    if week:
        frame = frame.loc[frame["date"] <= pd.Timestamp(week)]
    last = frame.groupby(["area_type", "area_number"]).tail(1).copy()
    last["fill_pct"] = (last["water_level"] * 100).round(1)
    return last.loc[:, ["area_type", "area_number", "date", "fill_pct"]]


@st.cache_data(show_spinner="Loading data...")
def week_options() -> list:
    """Every week-ending date in Magasinstatistikk, oldest first."""
    dates = pd.to_datetime(magasin.load_all()["date"]).dropna().unique()
    return list(pd.DatetimeIndex(dates).sort_values())


@st.cache_data(show_spinner="Loading data...")
def weather_month(label: str, month: str, source: str) -> dict[str, float]:
    """Mean temperature and total precipitation for one month, per area."""
    frame = weather.weather_frame(label, source=source)
    # The caches are tz-aware UTC; month labels are calendar months, so the zone
    # is converted to UTC and then dropped before grouping (see the timezone
    # section of Proj-P4). Dropping the zone without converting would keep the
    # local wall-clock time and shift observations into the wrong month.
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("UTC").tz_localize(None)
    month_frame = frame.loc[frame.index.to_period("M").astype(str) == month]
    if month_frame.empty:
        return {}
    return {
        "temperature": float(month_frame["temperature_2m"].mean()),
        "precipitation": float(month_frame["precipitation"].sum()),
    }

#@st.cache_data()
def _centroids(collection: dict) -> list[tuple[float, float, str]]:
    """Representative lon/lat and a label for every feature.

    GeoJSON is already EPSG:4326, so no reprojection is involved: the point is
    taken inside the polygon (``representative_point``), which matters for the
    long, thin water areas where a centroid can fall outside the shape.
    """
    points = []
    for feature in collection["features"]:
        geometry = shapely_shape(feature["geometry"])
        point = geometry.representative_point()
        label = (
            feature["properties"].get("budomr")
            or feature["properties"].get("group")
            or "Norway"
        )
        points.append((point.x, point.y, str(label)))
    return points

@st.cache_data()
def _values_for(
    mode: str, month: str, source: str, prop: str, week: str | None = None
) -> tuple[dict, str, str]:
    """Return feature key → value, the GeoJSON, and the colour-bar title."""
    if mode == MODE_PRICE:
        collection = _geojson("electricity_areas.geojson")
        latest = filling_values(week)
        el = latest.loc[latest["area_type"] == "EL"].set_index("area_number")
        values = {
            feature["properties"]["budomr"]: float(
                el.loc[int(str(feature["properties"]["budomr"]).split()[-1]), "fill_pct"]
            )
            for feature in collection["features"]
        }
        return values, "fill_pct", "Filling (% of capacity)"

    if mode == MODE_WATER:
        collection = water_areas_geojson()
        latest = filling_values(week)
        vass = latest.loc[latest["area_type"] == "VASS"].set_index("area_number")
        values = {
            feature["properties"]["group"]: float(vass.loc[feature["properties"]["vass"], "fill_pct"])
            for feature in collection["features"]
        }
        return values, "fill_pct", "Filling (% of capacity)"

    if mode == MODE_COUNTRY:
        latest = filling_values(week)
        no = latest.loc[latest["area_type"] == "NO"].set_index("area_number")
        values = {"NO 0": float(no.loc[0, "fill_pct"])} if 0 in no.index else {}
        return values, "fill_pct", "Filling (% of capacity)"

    collection = _geojson("electricity_areas.geojson")
    values = {}
    for feature in collection["features"]:
        label = f"{feature['properties']['budomr'].replace(' ', '')} (EL {int(feature['properties']['budomr'].split()[-1])})"
        month_values = weather_month(label, month, source)
        if month_values:
            values[feature["properties"]["budomr"]] = month_values.get(prop)
    unit = "°C" if prop == "temperature" else "mm"
    return values, prop, f"{prop.title()} ({unit})"


def _key(feature: dict, mode: str) -> str:
    """The value key a feature is looked up by (raw GeoJSON label)."""
    if mode == MODE_WATER:
        return feature["properties"]["group"]
    return feature["properties"]["budomr"]


def _normalise(label: str, mode: str) -> str:
    """Map a marker label back to the key other pages use (``NO3``, ``East``)."""
    if mode == MODE_WATER:
        return str(label)
    return str(label).replace(" ", "").upper()


def _is_selected(feature: dict, mode: str, selected: str | None) -> bool:
    """Whether a feature is the selected area.

    The GeoJSON spells price areas ``"NO 4"`` while session state uses
    ``"NO4"``, so both sides are normalised before comparing; ``_key`` stays
    raw because ``locations``/``featureidkey`` must match the file.
    """
    if not selected:
        return False
    return _normalise(_key(feature, mode), mode) == _normalise(selected, mode)


def main() -> None:
    """Render the map with its selectors and the click-to-select behaviour."""
    st.title("Map")
    st.write(
        "The three Magasinstatistikk area families as GeoJSON. Colour the areas "
        "by filling or by a weather property, then click a dot to select an "
        "area for the other pages."
    )

    mode = st.radio(
        "Colour by",
        options=[MODE_PRICE, MODE_COUNTRY, MODE_WATER, MODE_WEATHER],
        horizontal=True,
    )

    month = ""
    prop = "temperature"
    source = "open-meteo"
    week: str | None = None
    if mode == MODE_WEATHER:
        prop = st.selectbox(
            "Property",
            options=["temperature", "precipitation"],
            format_func=lambda value: value.title(),
        )
        sources = weather.available_weather_sources("NO3 (EL 3)")
        if not sources:
            st.warning("No precomputed weather caches are available.")
            st.stop()
        source = st.selectbox(
            "Source",
            options=list(sources),
            format_func=lambda value: weather.SOURCE_LABELS.get(value, value),
        )
        frame = weather.weather_frame("NO3 (EL 3)", source=source)
        if frame.index.tz is not None:
            frame.index = frame.index.tz_localize(None)
        months = sorted(frame.index.to_period("M").astype(str).unique())
        if month not in months:
            month = months[-1]
        month = st.select_slider(
            "Month",
            options=months,
            value=month,
            format_func=lambda value: pd.Period(value).strftime("%B %Y"),
        )
    else:
        # Price and water filling are weekly, so the colouring is pinned to one
        # week-ending date. The same ISO string is what the forecast page passes
        # as ``as_of``.
        options = week_options()
        stored = st.session_state.get("selected_week")
        default = pd.Timestamp(stored) if stored else options[-1]
        if default not in options:
            default = options[-1]
        chosen = st.select_slider(
            "Week ending",
            options=options,
            value=default,
            format_func=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"),
            key="map_week_slider",
            help="Colour every area by its filling in this week.",
        )
        week = chosen.strftime("%Y-%m-%d")
        st.session_state["selected_week"] = week

    try:
        values, _, colour_title = _values_for(mode, month, source, prop, week)
        if mode == MODE_WEATHER:
            collection = _geojson("electricity_areas.geojson")
        elif mode == MODE_COUNTRY:
            collection = country_geojson()
        elif mode == MODE_WATER:
            collection = water_areas_geojson()
        else:
            collection = _geojson("electricity_areas.geojson")
    except (FileNotFoundError, KeyError, ValueError) as error:
        st.error(f"The map could not be drawn: {error}")
        st.stop()

    selected = st.session_state.get("selected_area")
    z_values = [values.get(_key(feature, mode)) for feature in collection["features"]]

    figure = go.Figure(
        go.Choroplethmap(
            geojson=collection,
            locations=[_key(feature, mode) for feature in collection["features"]],
            featureidkey="properties.budomr" if mode != MODE_WATER else "properties.group",
            z=z_values,
            colorscale=list(plot_theme.fill_scale()),
            marker_opacity=0.72,
            marker_line_width=[
                3.5 if _is_selected(feature, mode, selected) else 1.2
                for feature in collection["features"]
            ],
            marker_line_color=[
                plot_theme.SELECTED
                if _is_selected(feature, mode, selected)
                else "#ffffff"
                for feature in collection["features"]
            ],
            colorbar={"title": colour_title, "thickness": 14},
            hovertemplate="%{location}<br>%{z:.1f}<extra></extra>",
        )
    )

    # One marker per area: Streamlit reports point selections, not polygon clicks.
    for x, y, label in _centroids(collection):
        is_selected = selected is not None and _normalise(label, mode) == _normalise(
            selected, mode
        )
        figure.add_trace(
            go.Scattermap(
                lon=[x],
                lat=[y],
                mode="markers",
                marker={
                    "size": 16 if is_selected else 12,
                    "color": plot_theme.SELECTED if is_selected else plot_theme.ACCENT,
                    "opacity": 0.95,
                },
                text=[label],
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            )
        )

    figure.update_layout(
        map_style="carto-darkmatter" if plot_theme.is_dark() else "carto-positron",
        map_zoom=3.2,
        map_center={"lat": 64.5, "lon": 12.0},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=620,
    )

    event = st.plotly_chart(
        figure,
        width="stretch",
        key="area_map",
        on_select="rerun",
        selection_mode="points",
        config={"displayModeBar": False},
    )

    points = getattr(getattr(event, "selection", None), "points", None)
    if points:
        clicked = points[0].get("text") or points[0].get("location")
        if clicked:
            clicked_area = _normalise(clicked, mode)
            # ``on_select="rerun"`` already reran the script, and the widget
            # keeps its selection across reruns. Rerunning unconditionally
            # therefore loops forever (16 handler runs in 2 s); only a *changed*
            # selection is rerun, which redraws the thickened outline.
            if clicked_area != st.session_state.get("selected_area"):
                st.session_state["selected_area"] = clicked_area
                st.rerun()

    selected = st.session_state.get("selected_area")
    if selected:
        st.caption(f"Selected: **{selected}**. Other pages read this selection.")
    else:
        st.caption("No area selected yet — click a dot on the map.")
    st.caption(
        "Each dot is a click target at the area's representative point; "
        "selecting one thickens its outline."
    )


if __name__ == "__main__":
    main()
