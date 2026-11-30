"""Data access for the precomputed ERA5 weather series.

The series are read from ``data/precomputed/weather``, so the deployed app makes
no API calls at runtime. Two sources ship for the same eight areas and the same
100 land-clipped cells: the open-meteo archive API and Copernicus CDS in parity
mode, which agree to 0.017 K with identical precipitation.

No coordinate work happens here: the shapes were projected and sampled once by
``notebooks/CA3/precompute_weather.py`` (EPSG:3035), and what reaches the app is
an area-keyed time series. ``docs/CA3/crs.md`` has the CRS map.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
PRECOMPUTED_WEATHER = REPO_ROOT / "data" / "precomputed" / "weather"
WEATHER_YEAR = 2024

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


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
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
