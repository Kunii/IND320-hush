"""Tests for the committed Magasinstatistikk snapshot and its precedence."""

from __future__ import annotations

import pandas as pd

from src.utils import magasin
from scripts.build_magasin_snapshot import snapshot_issues

REQUIRED = {
    "date",
    "area_type",
    "area_number",
    "iso_year",
    "iso_week",
    "next_publication_date",
    "water_level",
    "twh_cap",
    "twh_fill",
    "water_level_prev_week",
    "water_level_change",
}


def _frame(date: str, area_number: int = 3) -> pd.DataFrame:
    """One valid Magasinstatistikk row, enough for ``_coerce_types``."""
    stamp = pd.Timestamp(date)
    return pd.DataFrame(
        {
            "date": [stamp],
            "area_type": ["EL"],
            "area_number": [area_number],
            "iso_year": [stamp.isocalendar().year],
            "iso_week": [stamp.isocalendar().week],
            "next_publication_date": ["2026-11-01T13:00:00"],
            "water_level": [0.72],
            "twh_cap": [10.0],
            "twh_fill": [7.2],
            "water_level_prev_week": [0.71],
            "water_level_change": [0.01],
        }
    )


def test_snapshot_has_the_required_schema() -> None:
    assert magasin.SNAPSHOT_PATH.exists(), "run scripts/build_magasin_snapshot.py"
    frame = pd.read_parquet(magasin.SNAPSHOT_PATH)
    assert REQUIRED <= set(frame.columns)
    assert frame["date"].max() >= pd.Timestamp("2026-11-01")
    assert frame.loc[frame["area_type"] == "EL", "area_number"].nunique() == 5
    assert frame["date"].nunique() >= 1_600


def test_snapshot_wins_over_the_local_cache(tmp_path, monkeypatch) -> None:
    snapshot = tmp_path / "snapshot.parquet"
    cache = tmp_path / "cache.parquet"
    _frame("2026-11-22").to_parquet(snapshot, index=False)
    _frame("2020-01-05").to_parquet(cache, index=False)
    monkeypatch.setattr(magasin, "SNAPSHOT_PATH", snapshot)
    monkeypatch.setattr(magasin, "PARQUET_CACHE", cache)

    loaded = magasin._load_all()
    assert loaded["date"].max() == pd.Timestamp("2026-11-22")


def test_cache_is_the_fallback_when_the_snapshot_is_missing(tmp_path, monkeypatch) -> None:
    cache = tmp_path / "cache.parquet"
    _frame("2024-06-02").to_parquet(cache, index=False)
    monkeypatch.setattr(magasin, "SNAPSHOT_PATH", tmp_path / "missing.parquet")
    monkeypatch.setattr(magasin, "PARQUET_CACHE", cache)

    loaded = magasin._load_all()
    assert loaded["date"].max() == pd.Timestamp("2024-06-02")


def test_api_is_the_last_resort(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(magasin, "SNAPSHOT_PATH", tmp_path / "missing.parquet")
    monkeypatch.setattr(magasin, "PARQUET_CACHE", tmp_path / "missing.parquet")

    def fake_fetch() -> pd.DataFrame:
        return magasin._coerce_types(_frame("2025-03-02"))

    monkeypatch.setattr(magasin, "fetch_magasinstatistikk", fake_fetch)
    loaded = magasin._load_all()
    assert loaded["date"].max() == pd.Timestamp("2025-03-02")


def test_growth_is_accepted() -> None:
    previous = _frame("2026-11-22")
    new = pd.concat([_frame("2026-11-22"), _frame("2026-11-29")], ignore_index=True)
    errors, warnings = snapshot_issues(new, previous)
    assert errors == []
    assert warnings == []


def test_an_older_max_date_is_refused() -> None:
    errors, warnings = snapshot_issues(_frame("2026-11-15"), _frame("2026-11-22"))
    assert any("go backwards" in error for error in errors)
    assert warnings == []


def test_a_shrinking_row_count_only_warns() -> None:
    previous = pd.concat(
        [_frame("2026-11-15"), _frame("2026-11-22")], ignore_index=True
    )
    errors, warnings = snapshot_issues(_frame("2026-11-22"), previous)
    assert errors == []
    assert any("shrinks" in warning for warning in warnings)


def test_a_missing_column_is_refused() -> None:
    errors, _ = snapshot_issues(_frame("2026-11-22").drop(columns=["twh_fill"]), None)
    assert any("missing columns" in error for error in errors)


def test_duplicated_rows_are_refused() -> None:
    frame = _frame("2026-11-22")
    errors, _ = snapshot_issues(pd.concat([frame, frame], ignore_index=True), None)
    assert any("duplicated" in error for error in errors)
