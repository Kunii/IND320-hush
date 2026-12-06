"""Data access for the ERA5 weather series.

The analysis path reads ``data/precomputed/weather``; the live panel can fetch
one month from the open-meteo archive API on request. Two sources ship for the
same eight areas and the same 100 land-clipped cells: the open-meteo archive API
and Copernicus CDS in parity mode, which agree to 0.017 K with identical
precipitation.

No coordinate work happens here: the shapes were projected and sampled once by
``notebooks/CA3/precompute_weather.py`` (EPSG:3035), and what reaches the app is
an area-keyed time series. ``docs/CA3/crs.md`` has the CRS map.
"""

from __future__ import annotations

import calendar
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
PRECOMPUTED_WEATHER = REPO_ROOT / "data" / "precomputed" / "weather"
WEATHER_YEAR = 2024

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
"""The live panel's endpoint; the same one the shipped caches were built from."""

LIVE_VARIABLES: tuple[str, ...] = ("temperature_2m", "precipitation")
"""The two variables every weather cache and the live panel carry."""

LIVE_ATTEMPTS = 3
LIVE_BACKOFF_SECONDS = 5.0

WEATHER_SOURCES: dict[str, str] = {"open-meteo": "", "cds": "_cds"}
"""Source key → file-name suffix. The ``_cds`` suffix keeps a CDS file out of
the open-meteo glob."""

SOURCE_LABELS: dict[str, str] = {"open-meteo": "Open-Meteo", "cds": "Copernicus CDS"}
"""Display names for the page's source control."""

# Selector labels are the Magasinstatistikk names; values are the NVE layer kind
# and area name the precompute script writes.
WEATHER_AREAS: dict[str, tuple[str, str]] = {
    "NO1 (EL 1)": ("electricity", "NO1"),
    "NO2 (EL 2)": ("electricity", "NO2"),
    "NO3 (EL 3)": ("electricity", "NO3"),
    "NO4 (EL 4)": ("electricity", "NO4"),
    "NO5 (EL 5)": ("electricity", "NO5"),
    "East (VASS 1)": ("precipitation", "East"),
    "West (VASS 2)": ("precipitation", "West"),
    "North (VASS 3)": ("precipitation", "North"),
}


@st.cache_data(ttl=7 * 24 * 3600, show_spinner="Loading weather...")
def weather_frame(
    area_label: str,
    year: int = WEATHER_YEAR,
    source: str = "open-meteo",
) -> pd.DataFrame:
    """Load the precomputed hourly ERA5 area mean for one selector label.

    ``source`` is ``"open-meteo"`` (archive API) or ``"cds"`` (Copernicus CDS,
    parity mode). Both hold the same 100 cells and schema, so the analysis does
    not depend on which one is read.
    """
    if area_label not in WEATHER_AREAS:
        raise KeyError(f"Unknown weather area {area_label!r}")
    if source not in WEATHER_SOURCES:
        raise ValueError(f"Unknown weather source {source!r}; use {list(WEATHER_SOURCES)}")
    kind, name = WEATHER_AREAS[area_label]

    pattern = (
        f"weather_{kind}_{name}_{year}-01-01_{year}-12-31_*_hourly"
        f"{WEATHER_SOURCES[source]}.parquet"
    )
    matches = sorted(PRECOMPUTED_WEATHER.glob(pattern))
    if not matches:
        available = available_weather_sources(area_label, year)
        raise FileNotFoundError(
            f"No {source} precomputed weather cache for {area_label} ({year}). "
            f"Available sources: {', '.join(available) or 'none'}. "
            "Run notebooks/CA3/precompute_weather.py for open-meteo, or "
            "build_area_cache(..., parity=True, output_dir=PRECOMPUTED_WEATHER) "
            "for CDS."
        )

    frame = pd.read_parquet(matches[0])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame.set_index("timestamp").sort_index()


def area_points(area_label: str) -> pd.DataFrame:
    """The sampled cells for one area, shipped beside the caches.

    Needed by the app's bring-your-own-key path: the precomputed parquet holds
    an area mean with no coordinates, so a fresh CDS request needs the same
    cells the cache was built from.
    """
    if area_label not in WEATHER_AREAS:
        raise KeyError(f"Unknown weather area {area_label!r}")
    kind, name = WEATHER_AREAS[area_label]
    path = PRECOMPUTED_WEATHER / f"points_{kind}_{name}_c100_land3035.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing sampled cells for {area_label}: {path.name}")
    return pd.read_parquet(path)

@st.cache_data()
def available_weather_sources(area_label: str, year: int = WEATHER_YEAR) -> tuple[str, ...]:
    """Sources that actually have a cache for this area and year."""
    if area_label not in WEATHER_AREAS:
        raise KeyError(f"Unknown weather area {area_label!r}")
    kind, name = WEATHER_AREAS[area_label]
    found = []
    for source, suffix in WEATHER_SOURCES.items():
        pattern = f"weather_{kind}_{name}_{year}-01-01_{year}-12-31_*_hourly{suffix}.parquet"
        if any(PRECOMPUTED_WEATHER.glob(pattern)):
            found.append(source)
    return tuple(found)


class WeatherDownloadError(RuntimeError):
    """A live download failed in a way the page can show to the reader."""


class LiveSession(Protocol):
    """The single method :func:`fetch_area_month` needs; tests pass a stub."""

    def get(self, url: str, **kwargs: Any) -> Any: ...


def _month_window(year: int, month: int) -> tuple[str, str, int]:
    """ISO dates for a calendar month and its hourly count (24 × days)."""
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1–12, got {month!r}")
    days = calendar.monthrange(int(year), int(month))[1]
    start = f"{int(year):04d}-{int(month):02d}-01"
    end = f"{int(year):04d}-{int(month):02d}-{days:02d}"
    return start, end, 24 * days


def _retry_after_seconds(response: Any) -> float | None:
    """Seconds from a ``Retry-After`` header, if it carries a number."""
    headers = getattr(response, "headers", None) or {}
    value = next(
        (value for key, value in headers.items() if str(key).lower() == "retry-after"),
        None,
    )
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        # An HTTP-date form is legal but rare here; fall back to the backoff.
        return None


def _response_reason(response: Any) -> str:
    """A short, human-readable reason from a failed response."""
    reason = ""
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 - a failed body must not mask the status
        body = None
    if isinstance(body, dict):
        reason = str(body.get("reason") or body.get("error") or "")
    if not reason:
        reason = str(getattr(response, "text", "") or "").strip()
    return reason[:200]


def _get_with_retry(session: LiveSession, params: dict[str, str], timeout: float) -> Any:
    """GET the archive endpoint, retrying 429/5xx up to ``LIVE_ATTEMPTS``.

    A ``Retry-After`` header is honoured when it is numeric; otherwise the
    backoff grows linearly. Any other 4xx is final: repeating it cannot help.
    """
    last_reason = ""
    for attempt in range(1, LIVE_ATTEMPTS + 1):
        try:
            response = session.get(OPEN_METEO_ARCHIVE, params=params, timeout=timeout)
        except requests.RequestException as error:
            last_reason = f"{type(error).__name__}: {error}"
            if attempt == LIVE_ATTEMPTS:
                break
            time.sleep(LIVE_BACKOFF_SECONDS * attempt)
            continue

        status = int(getattr(response, "status_code", 0) or 0)
        if status == 200:
            return response

        last_reason = f"HTTP {status}"
        detail = _response_reason(response)
        if detail:
            last_reason = f"{last_reason}: {detail}"
        if status != 429 and not 500 <= status < 600:
            raise WeatherDownloadError(f"Open-Meteo rejected the request ({last_reason}).")
        if attempt == LIVE_ATTEMPTS:
            break
        delay = _retry_after_seconds(response)
        time.sleep(LIVE_BACKOFF_SECONDS * attempt if delay is None else delay)

    reason = last_reason or "no response"
    raise WeatherDownloadError(
        f"Open-Meteo did not answer after {LIVE_ATTEMPTS} attempts ({reason})."
    )


def _payload_locations(payload: Any) -> list[dict[str, Any]]:
    """The per-location objects of a payload, for one or many coordinates."""
    if isinstance(payload, dict):
        if payload.get("error"):
            raise WeatherDownloadError(f"Open-Meteo returned an error: {payload['error']}")
        return [payload]
    if isinstance(payload, list) and payload:
        locations: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                raise WeatherDownloadError("Open-Meteo returned an unexpected payload shape.")
            if item.get("error"):
                raise WeatherDownloadError(f"Open-Meteo returned an error: {item['error']}")
            locations.append(item)
        return locations
    raise WeatherDownloadError("Open-Meteo returned an empty payload.")


def _location_hourly(location: dict[str, Any], expected_hours: int) -> dict[str, Any]:
    """Validate one location's ``hourly`` block and return it."""
    hourly = location.get("hourly")
    if not isinstance(hourly, dict):
        raise WeatherDownloadError("Open-Meteo returned a location with no hourly block.")
    missing = [name for name in ("time", *LIVE_VARIABLES) if name not in hourly]
    if missing:
        raise WeatherDownloadError(
            f"Open-Meteo returned a partial response: missing {', '.join(missing)}."
        )
    lengths = {name: len(hourly[name]) for name in ("time", *LIVE_VARIABLES)}
    if len(set(lengths.values())) != 1:
        raise WeatherDownloadError(
            f"Open-Meteo returned arrays of different lengths: {lengths}."
        )
    if lengths["time"] != expected_hours:
        raise WeatherDownloadError(
            f"Open-Meteo returned {lengths['time']:,} hours, expected {expected_hours:,}."
        )
    return hourly


def fetch_area_month(
    area_label: str,
    year: int,
    month: int,
    *,
    timeout: float = 240,
    session: LiveSession | None = None,
) -> pd.DataFrame:
    """Download one calendar month of ERA5 area means from open-meteo.

    The request carries the same ≤100 land-clipped cells as :func:`area_points`,
    in one call, and averages them per timestamp — the operation the shipped
    cache was built with. The frame has exactly ``timestamp``,
    ``temperature_2m``, ``precipitation`` and ``point_count``.

    ``session`` is any object with ``get(url, params=..., timeout=...)``; tests
    pass a stub so the suite never touches the network.
    """
    # Validation happens before any I/O: a bad month must not become a request.
    start, end, expected_hours = _month_window(year, month)
    if area_label not in WEATHER_AREAS:
        raise KeyError(f"Unknown weather area {area_label!r}")

    points = area_points(area_label)
    latitudes = [f"{float(value):.5f}" for value in points["lat"]]
    longitudes = [f"{float(value):.5f}" for value in points["lon"]]
    params = {
        "latitude": ",".join(latitudes),
        "longitude": ",".join(longitudes),
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(LIVE_VARIABLES),
        "models": "era5",
        "timezone": "UTC",
    }

    client = session if session is not None else requests.Session()
    response = _get_with_retry(client, params, timeout)
    try:
        payload = response.json()
    except Exception as error:  # noqa: BLE001 - any decode failure is a download failure
        raise WeatherDownloadError(f"Open-Meteo returned unreadable JSON: {error}") from error

    locations = _payload_locations(payload)
    if len(locations) != len(points):
        raise WeatherDownloadError(
            f"Open-Meteo returned {len(locations)} locations for {len(points)} requested cells."
        )

    hourly = [_location_hourly(location, expected_hours) for location in locations]
    timestamps = pd.to_datetime(hourly[0]["time"], utc=True)
    for block in hourly[1:]:
        if not pd.to_datetime(block["time"], utc=True).equals(timestamps):
            raise WeatherDownloadError("Open-Meteo locations disagree on the hourly timestamps.")

    def stacked(variable: str) -> np.ndarray:
        values = np.vstack(
            [np.asarray(block[variable], dtype=float) for block in hourly]
        )
        if not np.isfinite(values).all():
            raise WeatherDownloadError(
                f"Open-Meteo returned missing {variable} values for this month."
            )
        return values.mean(axis=0)

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature_2m": stacked("temperature_2m"),
            "precipitation": stacked("precipitation"),
            "point_count": len(locations),
        }
    )
    return frame.sort_values("timestamp").reset_index(drop=True)


def cached_month(
    area_label: str,
    year: int,
    month: int,
    source: str = "open-meteo",
) -> pd.DataFrame | None:
    """The shipped slice for one month, or ``None`` when no cache covers it.

    Only the year-scoped caches :func:`weather_frame` reads are considered, and
    the slice must hold every expected hour (24 × days) with no gap or
    duplicate; a partially covered month returns ``None``. This function never
    fetches: the live path is :func:`fetch_area_month`.
    """
    start, end, expected_hours = _month_window(year, month)
    try:
        frame = weather_frame(area_label, year, source)
    except FileNotFoundError:
        return None

    window = frame.loc[start:end]
    expected = pd.date_range(f"{start} 00:00", periods=expected_hours, freq="h", tz="UTC")
    if len(window) != expected_hours or not window.index.equals(expected):
        return None
    return window.reset_index()[["timestamp", *LIVE_VARIABLES, "point_count"]]
