"""Tests for :mod:`src.utils.norges_bank`.

Run with::

    env -u PYTHONPATH .venv/bin/python -m pytest tests -q

No network. The decoder is exercised against ``tests/fixtures/nb_exr_multi.json``,
a real response captured 2026-11-23 for ``B.USD+JPY+CHF.NOK.SP`` — deliberately
a mix of ``UNIT_MULT`` 0 and 2, which is the failure this module exists to
prevent. The request layer is exercised with a stub session, so the error
contract is tested without depending on Norges Bank being up.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.utils import norges_bank
from src.utils.norges_bank import (
    DATAFLOW,
    INDEX_CODES,
    NorgesBankError,
    NorgesBankNoData,
    NorgesBankRequestError,
    build_url,
    decode,
    fetch_key,
    fetch_rates,
    load,
    load_latest,
    pivot,
    to_frame,
)

FIXTURES = Path(__file__).parent / "fixtures"
MULTI = FIXTURES / "nb_exr_multi.json"

NOT_FOUND_JSON = {
    "errors": [
        {
            "code": 404,
            "message": "No data for data query against the dataflow: "
            "urn:sdmx:org.sdmx.infomodel.datastructure.Dataflow=NB:EXR(1.0)",
        }
    ]
}

BAD_FORMAT_XML = (
    "<?xml version='1.0' encoding='UTF-8'?>"
    '<message:Error xmlns:message="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message">'
    '<message:ErrorMessage code="406"><com:Text>Unsupported format: xml</com:Text>'
    "</message:ErrorMessage></message:Error>"
)


class StubResponse:
    """The three attributes :func:`fetch_key` reads off a response."""

    def __init__(self, status_code: int, body: str):
        self.status_code = status_code
        self.text = body
        self._body = body

    def json(self):
        return json.loads(self._body)


class StubSession:
    """Records the URL it was asked for and replays one canned response."""

    def __init__(self, response: StubResponse):
        self.response = response
        self.url: str | None = None

    def get(self, url, **_kwargs):
        self.url = url
        return self.response


@pytest.fixture
def payload() -> dict:
    """A fresh copy per test: one test mutates the attribute lists on purpose."""
    return json.loads(MULTI.read_text())


# --- URL composition -------------------------------------------------------


def test_url_carries_the_dataflow_and_exactly_one_query_marker():
    """The path is /api/data/EXR/<key>; a missing dataflow reads as a bad key."""
    url = build_url("B.USD.NOK.SP", start="2026-11-20", end="2026-11-23")
    assert url.startswith("https://data.norges-bank.no/api/data/EXR/B.USD.NOK.SP?")
    assert url.count("?") == 1
    assert "startPeriod=2026-11-20" in url
    assert "endPeriod=2026-11-23" in url
    assert "format=sdmx-json" in url


def test_url_rejects_a_query_string_smuggled_into_the_key():
    """This is the malformed URL from the brief: `&startPeriod=` before the `?`.

    The service absorbs the `&` into the key and answers 404 *no data*, so the
    mistake has to be caught locally.
    """
    with pytest.raises(ValueError, match="contains '&'"):
        build_url("B.USD.NOK.SP&startPeriod=2026-11-20", end="2026-11-23")


def test_url_rejects_a_key_that_already_has_a_dataflow():
    with pytest.raises(ValueError, match="contains '/'"):
        build_url("EXR/B.USD.NOK.SP")


def test_url_requires_four_segments():
    with pytest.raises(ValueError, match="segments"):
        build_url("B.USD.NOK")


def test_url_rejects_an_unpopulated_frequency():
    with pytest.raises(ValueError, match="populated frequencies"):
        build_url("Q.USD.NOK.SP")


def test_url_allows_the_empty_wildcard_segment():
    assert "/EXR/B..NOK.SP?" in build_url("B..NOK.SP")


def test_url_periods_are_encoded_not_interpolated():
    """A period is a value: it must never be able to add a parameter."""
    url = build_url("B.USD.NOK.SP", start="2026-11-20&lastNObservations=1")
    assert url.count("?") == 1
    assert url.count("&") == 2  # format, locale, startPeriod -> two separators
    assert "startPeriod=2026-11-20%26lastNObservations%3D1" in url


# --- Decoding --------------------------------------------------------------


def test_decode_returns_one_series_per_key(payload):
    """Order follows the provider's dimension order, which is not our argument order."""
    assert sorted(item.key for item in decode(payload)) == [
        "B.CHF.NOK.SP",
        "B.JPY.NOK.SP",
        "B.USD.NOK.SP",
    ]


def test_decode_divides_by_unit_mult(payload):
    """USD is quoted per unit, JPY and CHF per hundred. The difference is 100x."""
    by_currency = {item.currency: item for item in decode(payload)}

    assert by_currency["USD"].unit_mult == 1
    assert by_currency["USD"].observations["2026-11-20"] == pytest.approx(9.7525)

    assert by_currency["JPY"].unit_mult == 100
    assert by_currency["JPY"].observations["2026-11-20"] == pytest.approx(0.061474)

    assert by_currency["CHF"].unit_mult == 100
    assert by_currency["CHF"].observations["2026-11-20"] == pytest.approx(11.6209)


def test_decode_keeps_dimensions_and_provider_metadata(payload):
    series = {item.currency: item for item in decode(payload)}["USD"]
    assert series.dimensions == {
        "FREQ": "B",
        "BASE_CUR": "USD",
        "QUOTE_CUR": "NOK",
        "TENOR": "SP",
    }
    assert series.collection == "C"
    assert series.decimals == 4
    assert sorted(series.observations) == [
        "2026-11-16",
        "2026-11-17",
        "2026-11-18",
        "2026-11-19",
        "2026-11-20",
    ]


def test_decode_rejects_an_unknown_multiplier(payload):
    payload["data"]["structure"]["attributes"]["series"][2]["values"].append({"id": "5"})
    payload["data"]["dataSets"][0]["series"]["0:0:0:0"]["attributes"][2] = 2
    with pytest.raises(NorgesBankError, match="unknown UNIT_MULT"):
        decode(payload)


def test_decode_handles_an_empty_dataset():
    assert decode({"data": {"dataSets": [{}], "structure": {}}}) == []


# --- Frame shaping ---------------------------------------------------------


def test_to_frame_is_long_and_normalised(payload):
    frame = to_frame(decode(payload))
    assert list(frame.columns) == ["date", "currency", "nok_per_unit", "unit_mult"]
    assert len(frame) == 15  # 3 series x 5 business days
    assert pd.api.types.is_datetime64_any_dtype(frame["date"])
    assert frame["unit_mult"].dtype.kind == "i"

    jpy = frame.loc[frame["currency"] == "JPY", "nok_per_unit"]
    assert jpy.max() < 1.0, "JPY must be per yen, not per hundred"


def test_to_frame_drops_indices_unless_asked(payload):
    series = decode(payload)
    index_series = norges_bank.Series(
        key="B.TWI.NOK.SP",
        dimensions={"FREQ": "B", "BASE_CUR": "TWI", "QUOTE_CUR": "NOK", "TENOR": "SP"},
        observations={"2026-11-20": 122.26},
    )

    assert "TWI" not in set(to_frame([*series, index_series])["currency"])
    assert "TWI" in set(to_frame([*series, index_series], include_indices=True)["currency"])


def test_pivot_is_one_column_per_currency(payload):
    wide = pivot(to_frame(decode(payload)))
    assert list(wide.columns) == ["CHF", "JPY", "USD"]
    assert wide.index.name == "date"
    assert wide.loc["2026-11-20", "USD"] == pytest.approx(9.7525)


# --- Currency selection ----------------------------------------------------


def test_unknown_code_fails_before_the_request(monkeypatch):
    """A typo must not become the same 404 an empty window produces."""

    def explode(*_args, **_kwargs):
        raise AssertionError("no request should be made for an unknown code")

    monkeypatch.setattr(norges_bank.requests, "get", explode)
    with pytest.raises(ValueError, match="XYZ"):
        fetch_rates(["USD", "XYZ"])


def test_index_codes_need_the_opt_in():
    with pytest.raises(ValueError, match="krone index"):
        fetch_rates(["TWI"])
    for code in INDEX_CODES:
        assert code not in norges_bank.CURRENCY_CODES


def test_no_selection_asks_for_every_currency(monkeypatch):
    session = StubSession(StubResponse(200, json.dumps({"data": {"dataSets": [{}], "structure": {}}})))
    fetch_rates(session=session)
    assert session.url is not None
    assert "/EXR/B..NOK.SP?" in session.url


# --- Error contract --------------------------------------------------------


def test_missing_data_is_a_typed_error():
    session = StubSession(StubResponse(404, json.dumps(NOT_FOUND_JSON)))
    with pytest.raises(NorgesBankNoData, match="No data for data query"):
        fetch_key("B.USD.NOK.SP", session=session)


def test_an_xml_rejection_is_not_mistaken_for_no_data():
    """400/406 answer in XML even when `format=sdmx-json` was requested."""
    session = StubSession(StubResponse(406, BAD_FORMAT_XML))
    with pytest.raises(NorgesBankRequestError, match="406"):
        fetch_key("B.USD.NOK.SP", session=session)


def test_no_data_and_request_errors_are_distinct_types():
    assert issubclass(NorgesBankNoData, NorgesBankError)
    assert issubclass(NorgesBankRequestError, NorgesBankError)
    assert not issubclass(NorgesBankNoData, NorgesBankRequestError)


# --- Snapshot --------------------------------------------------------------


def test_load_prefers_the_snapshot(payload, monkeypatch, tmp_path):
    """The parquet is the pinned artifact; load() must not go to the network."""
    snapshot = tmp_path / "norges_bank_exr.parquet"
    to_frame(decode(payload)).to_parquet(snapshot, index=False)
    monkeypatch.setattr(norges_bank, "CACHE_PATH", snapshot)
    # The committed slice outranks the snapshot, so point it at a missing file
    # to exercise the snapshot branch.
    monkeypatch.setattr(norges_bank, "SLICE_PATH", tmp_path / "absent.parquet")

    def explode(*_args, **_kwargs):
        raise AssertionError("load() must not fetch when the snapshot exists")

    monkeypatch.setattr(norges_bank, "fetch_rates", explode)
    load.clear()
    try:
        frame = load()
    finally:
        load.clear()

    assert len(frame) == 15
    assert pd.api.types.is_datetime64_any_dtype(frame["date"])


def test_load_prefers_the_committed_slice(payload, monkeypatch, tmp_path):
    """The committed EUR/USD slice outranks both the snapshot and the network."""
    committed = tmp_path / "eur_usd_2015.parquet"
    to_frame(decode(payload)).to_parquet(committed, index=False)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("load() must not read the snapshot or the network")

    monkeypatch.setattr(norges_bank, "SLICE_PATH", committed)
    # A missing snapshot path proves the slice was read, not the cache.
    monkeypatch.setattr(norges_bank, "CACHE_PATH", tmp_path / "snapshot.parquet")
    monkeypatch.setattr(norges_bank, "fetch_rates", forbidden)
    load.clear()
    try:
        frame = load()
    finally:
        load.clear()

    assert len(frame) == 15
    assert pd.api.types.is_datetime64_any_dtype(frame["date"])
    # Same rows as the committed file, i.e. the slice was the source.
    written = pd.read_parquet(committed)
    assert frame["currency"].tolist() == written["currency"].tolist()


def test_snapshot_path_is_gitignored_generated_data():
    path = norges_bank.CACHE_PATH
    assert path.parent.name == "cache" and path.parent.parent.name == "data"


def test_module_name_matches_the_dataflow():
    assert DATAFLOW == "EXR"


# --- Currency selection ------------------------------------------------------


def long_frame(currencies: tuple[str, ...], periods: int = 2) -> pd.DataFrame:
    """A synthetic long frame with one row per code and business day."""
    dates = pd.date_range("2026-01-05", periods=periods, freq="B")
    return pd.DataFrame(
        {
            "date": list(dates) * len(currencies),
            "currency": [code for code in currencies for _ in dates],
            "nok_per_unit": [1.0] * (len(dates) * len(currencies)),
            "unit_mult": [1] * (len(dates) * len(currencies)),
        }
    )


def test_load_with_codes_reads_and_filters_the_snapshot(monkeypatch, tmp_path):
    """A selection bypasses the two-currency slice and filters the snapshot."""
    snapshot = tmp_path / "snapshot.parquet"
    long_frame(("EUR", "USD", "JPY")).to_parquet(snapshot, index=False)
    committed = tmp_path / "slice.parquet"
    long_frame(("EUR",)).assign(nok_per_unit=999.0).to_parquet(committed, index=False)
    monkeypatch.setattr(norges_bank, "CACHE_PATH", snapshot)
    monkeypatch.setattr(norges_bank, "SLICE_PATH", committed)
    monkeypatch.setattr(
        norges_bank,
        "fetch_rates",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no network")),
    )

    load.clear()
    try:
        frame = load("JPY")
    finally:
        load.clear()

    assert frame["currency"].unique().tolist() == ["JPY"]
    assert len(frame) == 2
    assert set(frame["nok_per_unit"]) == {1.0}, "the slice must not be the source"


def test_load_with_codes_names_the_available_ones(monkeypatch, tmp_path):
    """A code the snapshot does not hold is an error, not a short frame."""
    snapshot = tmp_path / "snapshot.parquet"
    long_frame(("EUR", "USD", "JPY")).to_parquet(snapshot, index=False)
    monkeypatch.setattr(norges_bank, "CACHE_PATH", snapshot)

    load.clear()
    try:
        with pytest.raises(KeyError, match="JPY"):
            load(("XXX",))
    finally:
        load.clear()


def test_load_with_codes_falls_back_to_the_service(monkeypatch, tmp_path):
    """With no snapshot, a selection is fetched for exactly those codes."""
    monkeypatch.setattr(norges_bank, "CACHE_PATH", tmp_path / "absent.parquet")
    seen: list[object] = []

    def fake_fetch(codes=None):
        seen.append(codes)
        return long_frame(("USD",))

    monkeypatch.setattr(norges_bank, "fetch_rates", fake_fetch)

    load.clear()
    try:
        frame = load(["usd"])
    finally:
        load.clear()

    assert seen == [["USD"]]
    assert frame["currency"].unique().tolist() == ["USD"]


# --- Latest window: the tail after the committed slice ---------------------
#
# The tail is the app's one live path, so these tests must never touch the
# network: the pinned base is written to tmp_path, ``fetch_rates`` is replaced
# by a stub, and "today" is pinned so nothing depends on the wall clock.


def pinned_frame(*, end: str = "2026-11-20") -> pd.DataFrame:
    """A two-currency pinned frame: two business days, ending on ``end``."""
    dates = pd.bdate_range(end=end, periods=2)
    return pd.DataFrame(
        {
            "date": list(dates) * 2,
            "currency": ["EUR"] * len(dates) + ["USD"] * len(dates),
            "nok_per_unit": [11.0, 11.1, 9.0, 9.1],
            "unit_mult": [1] * (2 * len(dates)),
        }
    )


def tail_frame(*, start: str = "2026-11-23", periods: int = 6) -> pd.DataFrame:
    """Live rows for both currencies, one per business day from ``start``.

    ``bdate_range`` gives 23-27 and 30 November 2026 — the measured answer from
    the probe, produced here rather than hard-coded in the module.
    """
    dates = pd.bdate_range(start=start, periods=periods)
    return pd.DataFrame(
        {
            "date": list(dates) * 2,
            "currency": ["EUR"] * len(dates) + ["USD"] * len(dates),
            "nok_per_unit": [100.0] * (2 * len(dates)),
            "unit_mult": [1] * (2 * len(dates)),
        }
    )


def empty_frame() -> pd.DataFrame:
    """What ``fetch_rates`` returns for a window with no observations."""
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            "currency": pd.Series(dtype="object"),
            "nok_per_unit": pd.Series(dtype="float64"),
            "unit_mult": pd.Series(dtype="int64"),
        }
    )


@pytest.fixture
def pinned(monkeypatch, tmp_path):
    """A pinned slice ending 2026-11-20, with the network and today stubbed."""
    slice_path = tmp_path / "eur_usd_2015.parquet"
    pinned_frame().to_parquet(slice_path, index=False)
    monkeypatch.setattr(norges_bank, "SLICE_PATH", slice_path)
    monkeypatch.setattr(norges_bank, "CACHE_PATH", tmp_path / "absent.parquet")
    monkeypatch.setattr(norges_bank, "_today", lambda: pd.Timestamp("2026-11-30"))
    return slice_path


def test_latest_tail_requests_only_the_days_after_the_slice(pinned, monkeypatch):
    """The request starts the day after the slice ends: no history re-download."""
    calls: list[tuple[object, dict]] = []

    def fake_fetch(codes, **kwargs):
        calls.append((codes, kwargs))
        return tail_frame()

    monkeypatch.setattr(norges_bank, "fetch_rates", fake_fetch)

    frame, new_days, last_live = norges_bank.latest_tail()

    assert len(calls) == 1, "one request per call"
    codes, kwargs = calls[0]
    assert codes == ["EUR", "USD"]
    assert kwargs["start"] == "2026-11-21", "slice max + 1 day"
    assert kwargs["end"] == "2026-11-30", "today"
    assert kwargs["timeout"] == 60

    assert new_days == 6
    assert last_live == pd.Timestamp("2026-11-30")
    assert frame["date"].max() == pd.Timestamp("2026-11-30")
    assert len(frame) == 4 + 12  # two pinned rows per currency plus the tail


def test_latest_tail_combined_frame_has_no_duplicate_keys(pinned, monkeypatch):
    """A revised day replaces the slice's value instead of duplicating the key."""
    revision = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-11-20")],
            "currency": ["USD"],
            "nok_per_unit": [99.0],
            "unit_mult": [1],
        }
    )
    live = pd.concat([tail_frame(periods=1), revision], ignore_index=True)
    monkeypatch.setattr(norges_bank, "fetch_rates", lambda *args, **kwargs: live)

    frame, new_days, last_live = norges_bank.latest_tail()

    assert not frame.duplicated(subset=["date", "currency"]).any()
    assert len(frame) == 4 + 2, "the revised day replaced a row, it did not add one"
    revised = frame.loc[
        (frame["date"] == pd.Timestamp("2026-11-20")) & (frame["currency"] == "USD"),
        "nok_per_unit",
    ]
    assert revised.tolist() == [99.0], "the live row wins"
    assert new_days == 1, "a revision of an existing day is not a new business day"
    assert last_live == pd.Timestamp("2026-11-23")
    for _, group in frame.groupby("currency"):
        assert group["date"].is_monotonic_increasing
    assert list(frame.columns) == ["date", "currency", "nok_per_unit", "unit_mult"]
    assert frame["unit_mult"].dtype.kind == "i"


def test_latest_tail_zero_new_days_returns_the_slice(pinned, monkeypatch):
    """An empty window is zero new days, not an error and not a short frame."""
    monkeypatch.setattr(norges_bank, "fetch_rates", lambda *args, **kwargs: empty_frame())

    frame, new_days, last_live = norges_bank.latest_tail()

    assert new_days == 0
    assert last_live is None
    assert len(frame) == 4
    assert frame["date"].max() == pd.Timestamp("2026-11-20")


def test_latest_tail_treats_no_data_as_zero_new_days(pinned, monkeypatch):
    """A 404 is how the service says "nothing in this window" (e.g. a weekend)."""

    def no_data(*_args, **_kwargs):
        raise NorgesBankNoData("no data for B.EUR+USD.NOK.SP")

    monkeypatch.setattr(norges_bank, "fetch_rates", no_data)

    frame, new_days, last_live = norges_bank.latest_tail()

    assert (new_days, last_live) == (0, None)
    assert len(frame) == 4
    assert frame["unit_mult"].tolist() == [1, 1, 1, 1]


def test_latest_tail_does_not_swallow_a_request_error(pinned, monkeypatch):
    """A 5xx is not "already current": the page needs to see it and say so."""

    def broken(*_args, **_kwargs):
        raise NorgesBankRequestError("HTTP 503 for B.EUR+USD.NOK.SP")

    monkeypatch.setattr(norges_bank, "fetch_rates", broken)

    with pytest.raises(NorgesBankRequestError, match="503"):
        norges_bank.latest_tail()


def test_latest_tail_falls_back_to_the_snapshot(monkeypatch, tmp_path):
    """With no committed slice the tail appends to the snapshot, not to load()."""
    snapshot = tmp_path / "snapshot.parquet"
    pinned_frame(end="2026-11-19").to_parquet(snapshot, index=False)
    monkeypatch.setattr(norges_bank, "SLICE_PATH", tmp_path / "absent.parquet")
    monkeypatch.setattr(norges_bank, "CACHE_PATH", snapshot)
    monkeypatch.setattr(norges_bank, "_today", lambda: pd.Timestamp("2026-11-30"))

    seen: dict[str, str] = {}

    def fake_fetch(_codes, **kwargs):
        seen.update(kwargs)
        return tail_frame(start="2026-11-20", periods=2)

    monkeypatch.setattr(norges_bank, "fetch_rates", fake_fetch)

    frame, new_days, _ = norges_bank.latest_tail()

    assert seen["start"] == "2026-11-20", "the snapshot's last day + 1"
    assert new_days == 2
    assert frame["date"].max() == pd.Timestamp("2026-11-23")


def test_latest_tail_makes_no_request_when_the_slice_reaches_today(pinned, monkeypatch):
    """No valid window (start after today) means no call, not a 404 to explain."""
    monkeypatch.setattr(norges_bank, "_today", lambda: pd.Timestamp("2026-11-20"))

    def explode(*_args, **_kwargs):
        raise AssertionError("no request should be made")

    monkeypatch.setattr(norges_bank, "fetch_rates", explode)

    frame, new_days, last_live = norges_bank.latest_tail()

    assert (new_days, last_live) == (0, None)
    assert len(frame) == 4


def test_load_latest_is_cached_and_exposes_clear(monkeypatch):
    """The page calls the cached wrapper; a repeat render must not re-request."""
    assert hasattr(load_latest, "clear"), "tests need .clear(), like load"

    calls: list[object] = []

    def fake_latest(currencies=("EUR", "USD")):
        calls.append(currencies)
        return pinned_frame(), 0, None

    monkeypatch.setattr(norges_bank, "latest_tail", fake_latest)

    load_latest.clear()
    try:
        load_latest()
        load_latest()
    finally:
        load_latest.clear()

    assert len(calls) == 1, "the second call is served from the 12 h cache"


def test_latest_window_keeps_the_pinned_default():
    """Adding Latest must not move the default off the 5-year window."""
    from src.streamlit.pages import exchange_rates

    assert exchange_rates.LATEST in exchange_rates.WINDOWS
    assert list(exchange_rates.WINDOWS)[2] == "5 years"
    assert exchange_rates.WINDOWS["5 years"] == 5
    assert exchange_rates.LATEST_BUSINESS_DAYS == 30
