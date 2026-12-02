"""Tests for the live Open-Meteo month and the page's third tab.

Run with::

    env -u PYTHONPATH .venv/bin/python -m pytest tests/test_weather_live.py -q

No network: every request goes through a stub session, ``weather.time.sleep``
is monkeypatched, and the page is only rendered unclicked.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.streamlit.pages import weather_quality
from src.utils import weather

JANUARY_HOURS = 24 * 31
PAGE = Path(weather_quality.__file__)


class FakeResponse:
    """The parts of ``requests.Response`` the fetcher reads."""

    def __init__(self, payload, status_code: int = 200, headers: dict | None = None):
        self._payload = payload
        self.status_code = status_code
        self.headers = dict(headers or {})
        self.text = ""

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Replay queued responses and record every call; no socket is opened."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url: str, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if not self.responses:
            raise AssertionError("unexpected extra HTTP request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def two_points(monkeypatch):
    """Pin the area to two cells so a two-location payload is complete."""
    points = pd.DataFrame({"lon": [5.0, 6.0], "lat": [60.0, 61.0]})
    monkeypatch.setattr(weather, "area_points", lambda area_label: points)
    return points


@pytest.fixture
def no_sleep(monkeypatch):
    """Record backoff delays without waiting."""
    delays: list[float] = []
    monkeypatch.setattr(weather.time, "sleep", delays.append)
    return delays


def january_times() -> list[str]:
    return (
        pd.date_range("2024-01-01", periods=JANUARY_HOURS, freq="h", tz="UTC")
        .strftime("%Y-%m-%dT%H:%M")
        .tolist()
    )


def location(times: list[str], temperature: float, precipitation: float) -> dict:
    return {
        "hourly": {
            "time": list(times),
            "temperature_2m": [temperature] * len(times),
            "precipitation": [precipitation] * len(times),
        }
    }


def test_two_locations_are_averaged_per_hour(two_points, no_sleep):
    times = january_times()
    session = FakeSession(
        FakeResponse([location(times, 0.0, 0.0), location(times, 2.0, 0.2)])
    )

    frame = weather.fetch_area_month("NO3 (EL 3)", 2024, 1, session=session)

    assert list(frame.columns) == [
        "timestamp",
        "temperature_2m",
        "precipitation",
        "point_count",
    ]
    assert len(frame) == JANUARY_HOURS
    assert str(frame["timestamp"].dt.tz) == "UTC"
    assert frame["temperature_2m"].iloc[0] == pytest.approx(1.0)
    assert frame["precipitation"].iloc[0] == pytest.approx(0.1)
    assert frame["point_count"].unique().tolist() == [2]
    assert no_sleep == []

    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "https://archive-api.open-meteo.com/v1/archive"
    assert call["timeout"] == 240
    params = call["params"]
    assert params["start_date"] == "2024-01-01"
    assert params["end_date"] == "2024-01-31"
    assert params["hourly"] == "temperature_2m,precipitation"
    assert params["models"] == "era5"
    assert params["timezone"] == "UTC"
    assert params["latitude"] == "60.00000,61.00000"
    assert params["longitude"] == "5.00000,6.00000"


def test_429_is_retried_after_the_retry_after_delay(two_points, no_sleep):
    times = january_times()
    session = FakeSession(
        FakeResponse({}, status_code=429, headers={"Retry-After": "7"}),
        FakeResponse([location(times, -1.0, 0.0), location(times, 1.0, 0.0)]),
    )

    frame = weather.fetch_area_month("NO3 (EL 3)", 2024, 1, session=session)

    assert len(session.calls) == 2
    assert no_sleep == [7.0]
    assert frame["temperature_2m"].iloc[0] == pytest.approx(0.0)


def test_a_persistent_5xx_stops_after_three_attempts(two_points, no_sleep):
    session = FakeSession(*[FakeResponse({}, status_code=503)] * 3)
    with pytest.raises(weather.WeatherDownloadError, match="3 attempts"):
        weather.fetch_area_month("NO3 (EL 3)", 2024, 1, session=session)
    assert len(session.calls) == 3
    assert len(no_sleep) == 2


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([{}, {}], "no hourly block"),
        ([], "empty payload"),
        (
            [
                {"hourly": {"time": ["2024-01-01T00:00"], "temperature_2m": [1.0]}},
                location(["2024-01-01T00:00"], 1.0, 0.0),
            ],
            "partial",
        ),
        (
            [
                location(["2024-01-01T00:00"], 1.0, 0.0),
                location(["2024-01-01T00:00"], 1.0, 0.0),
            ],
            "expected 744",
        ),
        (ValueError("not json"), "unreadable JSON"),
    ],
)
def test_an_empty_or_partial_payload_raises(two_points, no_sleep, payload, message):
    session = FakeSession(FakeResponse(payload))
    with pytest.raises(weather.WeatherDownloadError, match=message):
        weather.fetch_area_month("NO3 (EL 3)", 2024, 1, session=session)


def test_a_missing_location_is_treated_as_partial(two_points, no_sleep):
    session = FakeSession(FakeResponse([location(january_times(), 1.0, 0.0)]))
    with pytest.raises(weather.WeatherDownloadError, match="1 locations for 2"):
        weather.fetch_area_month("NO3 (EL 3)", 2024, 1, session=session)


def test_a_non_retryable_status_fails_without_a_second_call(two_points, no_sleep):
    session = FakeSession(FakeResponse({"reason": "bad coordinates"}, status_code=400))
    with pytest.raises(weather.WeatherDownloadError, match="HTTP 400: bad coordinates"):
        weather.fetch_area_month("NO3 (EL 3)", 2024, 1, session=session)
    assert len(session.calls) == 1
    assert no_sleep == []


def test_an_invalid_month_raises_before_any_request():
    class ExplodingSession:
        def get(self, *args, **kwargs):  # pragma: no cover - must not be reached
            raise AssertionError("a bad month must not reach the network")

    for month in (0, 13, -1):
        with pytest.raises(ValueError, match="month must be"):
            weather.fetch_area_month("NO3 (EL 3)", 2024, month, session=ExplodingSession())


def test_cached_month_returns_the_shipped_slice_without_fetching(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(
        weather, "fetch_area_month", lambda *args, **kwargs: calls.append(args)
    )

    frame = weather.cached_month("NO3 (EL 3)", 2024, 1)

    assert frame is not None
    assert list(frame.columns) == [
        "timestamp",
        "temperature_2m",
        "precipitation",
        "point_count",
    ]
    assert len(frame) == 744
    shipped = weather.weather_frame("NO3 (EL 3)").loc["2024-01-01":"2024-01-31"]
    assert frame["temperature_2m"].to_numpy() == pytest.approx(
        shipped["temperature_2m"].to_numpy()
    )
    assert calls == []


def test_cached_month_is_none_when_no_cache_covers_the_month(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(
        weather, "fetch_area_month", lambda *args, **kwargs: calls.append(args)
    )

    assert weather.cached_month("NO2 (EL 2)", 2026, 10) is None
    with pytest.raises(ValueError, match="month must be"):
        weather.cached_month("NO2 (EL 2)", 2024, 13)
    february = weather.cached_month("NO2 (EL 2)", 2024, 2)
    assert february is not None and len(february) == 696
    assert calls == []


def test_live_tab_renders_unclicked_without_a_download():
    at = AppTest.from_file(str(PAGE), default_timeout=300).run()

    assert not at.exception
    assert [tab.label for tab in at.tabs] == [
        "Outliers (SPC)",
        "Anomalies (LOF)",
        "Live download",
    ]

    sources = [radio for radio in at.radio if radio.label == "Source"]
    assert len(sources) == 1
    assert sources[0].value == "Open-Meteo"

    year, month = weather_quality.last_complete_month()
    cached = weather.cached_month("NO3 (EL 3)", year, month)
    expected = "Load from cache" if cached is not None else "Download from Open-Meteo"
    buttons = [button for button in at.button if button.key == "ca4_live_fetch"]
    assert len(buttons) == 1
    assert buttons[0].label == expected

    # Nothing was downloaded: the tab holds no result for the default selection.
    result_key = f"ca4_live_result_NO3 (EL 3)_{year}_{month}"
    assert result_key not in at.session_state
