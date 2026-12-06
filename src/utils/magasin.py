"""Data access for the NVE Magasinstatistikk API.

The Streamlit pages read this module instead of ``reservoirs.csv``. The NVE
endpoint has no date-range parameters, so the full response is cached once and
the pages materialise only the interval selected in the UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd
import requests
import streamlit as st

MAGASIN_API = (
    "https://biapi.nve.no/magasinstatistikk/api/"
    "Magasinstatistikk/HentOffentligData"
)

# EL/VASS have several area numbers; NO has one (0).
AREA_TYPES = ("EL", "NO", "VASS")

MEASUREMENT_COLUMNS = (
    "water_level",
    "twh_cap",
    "twh_fill",
    "water_level_prev_week",
    "water_level_change",
)

COLUMN_MAP = {
    "dato_Id": "date",
    "omrType": "area_type",
    "omrnr": "area_number",
    "iso_aar": "iso_year",
    "iso_uke": "iso_week",
    "fyllingsgrad": "water_level",
    "kapasitet_TWh": "twh_cap",
    "fylling_TWh": "twh_fill",
    "neste_Publiseringsdato": "next_publication_date",
    "fyllingsgrad_forrige_uke": "water_level_prev_week",
    "endring_fyllingsgrad": "water_level_change",
}

REQUIRED_COLUMNS = (
    "date",
    "area_type",
    "area_number",
    "iso_year",
    "iso_week",
    "next_publication_date",
    *MEASUREMENT_COLUMNS,
)

# Local parquet cache written by the notebook. Stale by nature, and only read
# when the committed snapshot is absent.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET_CACHE = REPO_ROOT / "data" / "cache" / "magasinstatistikk.parquet"

# Committed full-history snapshot: readable offline, so a fresh clone and the
# test run need no network.
SNAPSHOT_PATH = (
    REPO_ROOT
    / "data"
    / "precomputed"
    / "magasin"
    / "magasinstatistikk_1995-2026.parquet"
)


def _coerce_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate, type-cast and sort a Magasinstatistikk DataFrame."""
    
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    
    if missing:
        raise ValueError(
            "Magasinstatistikk data are missing columns: " + ", ".join(missing)
        )

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["area_type"] = frame["area_type"].astype(str)
    frame["area_number"] = frame["area_number"].astype(int)
    frame["iso_year"] = frame["iso_year"].astype(int)
    frame["iso_week"] = frame["iso_week"].astype(int)

    for column in MEASUREMENT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    # NVE uses 0001-01-01 as a "not published yet" sentinel.
    frame["next_publication_date"] = frame["next_publication_date"].replace(
        "0001-01-01T00:00:00", pd.NA
    )
    frame["next_publication_date"] = pd.to_datetime(
        frame["next_publication_date"],
        format="%Y-%m-%dT%H:%M:%S",
        errors="coerce",
    )

    return frame.sort_values("date").reset_index(drop=True)


def _process_payload(payload: list[dict[str, Any]]) -> pd.DataFrame:
    """Rename and type-cast the NVE JSON response."""
    frame = pd.DataFrame(payload).rename(columns=COLUMN_MAP)
    return _coerce_types(frame)


def fetch_magasinstatistikk() -> pd.DataFrame:
    """Download the complete NVE history without using the Streamlit cache."""
    response = requests.get(MAGASIN_API, timeout=120)
    response.raise_for_status()
    return _process_payload(response.json())


def _load_all() -> pd.DataFrame:
    """
    Load the complete Magasinstatistikk history, without the Streamlit cache.

    Precedence: the committed snapshot (full history, works offline), then the
    notebook's local parquet cache, then the live API. Every source goes
    through the same type coercion so the pages cannot tell them apart.
    """
    for path in (SNAPSHOT_PATH, PARQUET_CACHE):
        if path.exists():
            return _coerce_types(pd.read_parquet(path))

    return fetch_magasinstatistikk()


@st.cache_data(ttl=7 * 24 * 3600, show_spinner="Loading reservoir data...")
def load_all() -> pd.DataFrame:
    """Return the complete Magasinstatistikk history (cached for the session)."""
    return _load_all()


class MagasinRefreshError(RuntimeError):
    """A readable failure while comparing the live NVE history with the snapshot."""


@dataclass(frozen=True)
class Freshness:
    """What the live NVE history adds to the dates the pages analyse."""

    snapshot_max: pd.Timestamp
    live_max: pd.Timestamp
    new_weeks: tuple[pd.Timestamp, ...]

    @property
    def count(self) -> int:
        """Number of weeks present at NVE but not in the snapshot."""
        return len(self.new_weeks)


def freshness() -> Freshness:
    """Compare the live Magasinstatistikk history with the committed snapshot.

    The NVE endpoint accepts no date parameters, so the full history is
    downloaded and only the dates after the snapshot's latest week are kept.
    This is a read-only check: it writes no cache, does not clear (or otherwise
    touch) the Streamlit caches, and leaves ``load_all`` — and therefore every
    page's analysis — on the pinned snapshot.

    Network, HTTP, JSON and schema problems surface as :class:`MagasinRefreshError`.
    """
    try:
        snapshot = load_all()
    except Exception as exc:  # A missing snapshot and a failed fetch both land here.
        reason = str(exc) or type(exc).__name__
        raise MagasinRefreshError(
            "Could not read the committed Magasinstatistikk data: " + reason
        ) from exc

    if snapshot.empty:
        raise MagasinRefreshError("The committed Magasinstatistikk snapshot is empty.")

    try:
        live = fetch_magasinstatistikk()
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
        raise MagasinRefreshError(
            "Could not download the Magasinstatistikk history from NVE: " + reason
        ) from exc

    if live.empty:
        raise MagasinRefreshError("NVE returned an empty Magasinstatistikk history.")

    snapshot_dates = pd.DatetimeIndex(snapshot["date"].dropna())
    live_dates = pd.DatetimeIndex(live["date"].dropna())
    if snapshot_dates.empty or live_dates.empty:
        raise MagasinRefreshError(
            "The Magasinstatistikk data have no usable dates to compare."
        )

    snapshot_max = cast(pd.Timestamp, snapshot_dates.max())
    live_max = cast(pd.Timestamp, live_dates.max())
    new_weeks = tuple(sorted(set(live_dates[live_dates > snapshot_max])))
    return Freshness(snapshot_max=snapshot_max, live_max=live_max, new_weeks=new_weeks)


def filter_by_months(df: pd.DataFrame, months: int) -> pd.DataFrame:
    """Keep the first ``months`` months of data, end month included."""
    if months < 1:
        raise ValueError("months must be at least 1")
    if "date" not in df.columns:
        raise ValueError("DataFrame must contain a 'date' column")

    start = df["date"].min().to_period("M").to_timestamp()
    end = start + pd.DateOffset(months=months)
    return df.loc[(df["date"] >= start) & (df["date"] <= end)].copy()


@st.cache_data(ttl=7 * 24 * 3600, show_spinner="Loading reservoir data...")
def load_interval(months: int) -> pd.DataFrame:
    """Return only the selected download interval."""
    return filter_by_months(load_all(), months)

@st.cache_data(show_spinner=False)
def area_numbers_for(df: pd.DataFrame, area_type: str) -> list[int]:
    """Return the area numbers associated with one area type."""
    values = df.loc[df["area_type"] == area_type, "area_number"].unique()
    return sorted(int(value) for value in values)


@st.cache_data(ttl=7 * 24 * 3600, show_spinner="Loading reservoir data...")
def filling_series(area_type: str, area_number: int) -> pd.Series:
    """Return the weekly filling series for one Magasinstatistikk area.

    The index is made regular (``asfreq('7D')`` plus interpolation) because STL
    and the spectrogram need evenly spaced weeks.
    """
    frame = load_all()
    subset = frame.loc[
        (frame["area_type"] == area_type)
        & (frame["area_number"] == int(area_number))
    ]
    if subset.empty:
        raise ValueError(f"No filling data for {area_type} {area_number}")

    series = subset.set_index("date")["water_level"].sort_index()
    series = series.asfreq("7D").interpolate()
    series.name = f"{area_type} {area_number}"
    return series
