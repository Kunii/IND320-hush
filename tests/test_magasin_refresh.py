"""Tests for the NVE Magasinstatistikk freshness check.

The check is read-only: it downloads the live history, compares it with the
committed snapshot and reports the new weeks. These tests stub the fetch, so
they never touch the network.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from src.utils import magasin

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGES = REPO_ROOT / "src" / "streamlit" / "pages"


def _rows(dates, area_number: int = 3) -> pd.DataFrame:
    """Valid Magasinstatistikk rows, one per date."""
    rows = []
    for date in dates:
        stamp = pd.Timestamp(date)
        rows.append(
            {
                "date": stamp,
                "area_type": "EL",
                "area_number": area_number,
                "iso_year": stamp.isocalendar().year,
                "iso_week": stamp.isocalendar().week,
                "next_publication_date": "2026-12-02T13:00:00",
                "water_level": 0.72,
                "twh_cap": 10.0,
                "twh_fill": 7.2,
                "water_level_prev_week": 0.71,
                "water_level_change": 0.01,
            }
        )
    return pd.DataFrame(rows)


def _valid(dates, area_number: int = 3) -> pd.DataFrame:
    """The synthetic frame in the shape ``_coerce_types`` accepts."""
    return magasin._coerce_types(_rows(dates, area_number))


def _patch(monkeypatch, snapshot: pd.DataFrame, fetch) -> None:
    monkeypatch.setattr(magasin, "load_all", lambda: snapshot)
    monkeypatch.setattr(magasin, "fetch_magasinstatistikk", fetch)


def test_newer_history_counts_the_new_weeks(monkeypatch) -> None:
    _patch(
        monkeypatch,
        _valid(["2026-11-15", "2026-11-22"]),
        lambda: _valid(["2026-11-22", "2026-11-29", "2026-12-06"]),
    )

    result = magasin.freshness()

    assert result.snapshot_max == pd.Timestamp("2026-11-22")
    assert result.live_max == pd.Timestamp("2026-12-06")
    assert result.count == 2
    assert list(result.new_weeks) == [
        pd.Timestamp("2026-11-29"),
        pd.Timestamp("2026-12-06"),
    ]


def test_one_new_week_is_counted(monkeypatch) -> None:
    _patch(
        monkeypatch,
        _valid(["2026-11-22"]),
        lambda: _valid(["2026-11-22", "2026-11-29"]),
    )

    result = magasin.freshness()

    assert result.count == 1
    assert list(result.new_weeks) == [pd.Timestamp("2026-11-29")]


def test_new_weeks_are_counted_once_across_areas(monkeypatch) -> None:
    live = pd.concat(
        [_valid(["2026-11-29"], area_number=1), _valid(["2026-11-29"], area_number=2)],
        ignore_index=True,
    )
    _patch(monkeypatch, _valid(["2026-11-22"]), lambda: live)

    result = magasin.freshness()

    assert result.count == 1, "one week, two areas, still one new week"


def test_an_unchanged_history_reports_zero(monkeypatch) -> None:
    _patch(
        monkeypatch,
        _valid(["2026-11-15", "2026-11-22"]),
        lambda: _valid(["2026-11-15", "2026-11-22"]),
    )

    result = magasin.freshness()

    assert result.count == 0
    assert result.live_max == result.snapshot_max == pd.Timestamp("2026-11-22")


def test_an_older_history_reports_zero(monkeypatch) -> None:
    _patch(
        monkeypatch,
        _valid(["2026-11-22"]),
        lambda: _valid(["2026-11-15"]),
    )

    result = magasin.freshness()

    assert result.count == 0
    assert result.live_max == pd.Timestamp("2026-11-15")


def test_a_failed_fetch_is_a_readable_error(monkeypatch) -> None:
    def boom() -> pd.DataFrame:
        raise requests.ConnectionError("connection refused")

    _patch(monkeypatch, _valid(["2026-11-22"]), boom)

    with pytest.raises(magasin.MagasinRefreshError) as caught:
        magasin.freshness()

    message = str(caught.value)
    assert "NVE" in message
    assert "connection refused" in message
    assert isinstance(caught.value.__cause__, requests.ConnectionError)


def test_an_empty_response_is_refused(monkeypatch) -> None:
    _patch(
        monkeypatch,
        _valid(["2026-11-22"]),
        lambda: _valid(["2026-11-22"]).iloc[0:0],
    )

    with pytest.raises(magasin.MagasinRefreshError, match="empty"):
        magasin.freshness()


def test_the_check_reads_live_once_and_does_not_touch_the_snapshot(monkeypatch) -> None:
    snapshot = _valid(["2026-11-22"])
    before = snapshot.copy(deep=True)
    calls: list[int] = []

    def fetch() -> pd.DataFrame:
        calls.append(1)
        return _valid(["2026-11-22", "2026-11-29"])

    _patch(monkeypatch, snapshot, fetch)
    magasin.freshness()

    assert calls == [1]
    pd.testing.assert_frame_equal(snapshot, before)


def test_reservoir_overview_offers_the_button_without_a_click() -> None:
    """The control renders on the default path; nothing is fetched unclicked."""
    at = AppTest.from_file(str(PAGES / "reservoir_overview.py"), default_timeout=300)
    at.run()

    assert not at.exception
    assert "Refresh from NVE" in [button.label for button in at.button]
    assert not at.error, "the default page must not try to reach NVE"
