"""Norges Bank exchange rates (EXR dataflow) for CA4.

Norges Bank publishes its official NOK exchange rates through an SDMX 2.1 REST
service. This module is the only place in the project that talks to it: it
builds the query URL, decodes the SDMX-JSON 1.0 message, normalises the unit
multiplier, and hands back an analysis-ready frame.

Three things about the API are easy to get wrong and silent when you do, so they
are handled once, here, with tests:

1. **The key and the query string.** The path is
   ``/EXR/{FREQ}.{BASE_CUR}.{QUOTE_CUR}.{TENOR}`` and the parameters follow a
   ``?``. An ``&`` in the wrong place is absorbed into the key as a dimension
   value, and the service answers *404 no data* rather than a syntax error —
   the same status it uses for a genuine empty window. :func:`build_url`
   assembles the URL with ``urlencode`` and rejects a key containing ``?``,
   ``&``, ``#`` or whitespace.
2. **``UNIT_MULT`` is an exponent of ten, per series.** It is not "per one
   unit" for every currency: USD carries ``0`` (``9.7525`` = 9.7525 NOK/USD)
   while JPY and CHF carry ``2`` (``6.1474`` = 0.0615 NOK/JPY, ``1162.09`` =
   11.6209 NOK/CHF). Reading the raw number as NOK-per-unit is a 100x error for
   24 of the 39 live currencies. :func:`decode` divides by it and records what
   it divided by.
3. **A 404 means "no rows", not "bad URL".** An unknown currency code and a
   request covering only a weekend produce the same status and message, so
   :func:`_key_for` validates codes against :data:`CURRENCY_CODES` before the
   request and raises a :class:`ValueError` that names the offending code.

For the ``B`` (business day) frequency these are the ECB reference rates with NOK
as quote, republished after the 14:15 CET concertation. Measured over 225 shared
business days in 2026: identical values every day, and Norges Bank additionally
omits the days Norway is closed but TARGET is open. ``M``/``A`` are the
arithmetic mean of the ``B`` observations, so a monthly figure is not independent
evidence of a daily one.

``FREQ`` declares ``A``, ``M``, ``B``, ``Q`` and ``D``, but only the first three
carry data. ``TENOR`` declares twenty values; only ``SP`` (spot) is populated.
``QUOTE_CUR`` is always ``NOK``, so cross rates have to be computed by division.
``TWI`` and ``I44`` sit in the currency dimension but are index numbers, not
rates, so they are excluded by default.

**Caching.** :func:`load` reads, in order: the committed EUR/USD slice
(``data/precomputed/norges_bank/eur_usd_2015.parquet``), the parquet snapshot
written by :func:`refresh_cache` (``data/cache/norges_bank_exr.parquet``,
gitignored), and finally a live request. The pinned artifacts are what make a
graded notebook reproducible: the provider revises and appends daily, so a live
fetch on the day of the defence would not reproduce the numbers in the written
text.

:func:`latest_tail` reads the same pinned base and requests only the business
days *after* its last date, so the app can show what has been published since
without re-downloading the history; :func:`load_latest` caches that for the
page. Neither changes :func:`load`'s precedence.

Reference: ``docs/CA4/reference/norges-bank-exr.md``. There is no API key and no
registration.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence, cast
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

BASE_URL = "https://data.norges-bank.no/api/data"
"""Data endpoint. Metadata lives under ``/api/dataflow`` and ``/api/datastructure``."""

DATAFLOW = "EXR"
"""SDMX dataflow id. Its structure is ``DSD_EXR``, not ``EXR``."""

DEFAULT_FREQUENCY = "B"
"""Business-day observations: the only frequency that is continuous to today."""

TENOR = "SP"
"""Spot. The codelist offers ON/1M/3M/6M/9M/12M/SD/RR/OL/2Y..10Y, all empty."""

FREQUENCIES: dict[str, str] = {"A": "Annual", "M": "Monthly", "B": "Business day"}
"""Populated frequencies. ``Q`` and ``D`` are declared by ``CL_FREQ`` but empty."""

UNIT_MULT: dict[str, int] = {
    "0": 1,
    "1": 10,
    "2": 100,
    "3": 1_000,
    "4": 10_000,
    "6": 1_000_000,
    "9": 1_000_000_000,
}
"""``NB:CL_UNIT_MULT``: the code is the power of ten the value is quoted in."""

CURRENCY_CODES: frozenset[str] = frozenset(
    """
    AUD BDT BGN BRL BYN BYR CAD CHF CNY CZK DKK EUR GBP HKD HRK HUF IDR ILS
    INR ISK JPY KRW LTL MMK MXN MYR NOK NZD PHP PKR PLN RON RUB SEK SGD THB
    TRY TWD USD VND XDR ZAR
    """.split()
)
"""Every code in ``CL_CURRENCY`` that is a real unit, including ``NOK`` itself.

Validated locally so a typo fails fast with a readable message. Some codes are
retired and end mid-history rather than being removed: ``RUB`` ends 2022-03-01,
``HRK`` 2022-12-30 and ``BGN`` 2025-12-31 (Bulgaria adopting the euro).
"""

INDEX_CODES: frozenset[str] = frozenset({"TWI", "I44"})
"""Krone indices published in the currency dimension. Not rates — see the module docstring."""

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = REPO_ROOT / "data" / "cache" / "norges_bank_exr.parquet"
# Committed slice: EUR and USD from 2015, the two series CA4 shows. It is source,
# not generated, so a fresh clone reproduces every quoted count without a
# network call.
SLICE_PATH = (
    REPO_ROOT / "data" / "precomputed" / "norges_bank" / "eur_usd_2015.parquet"
)

FRAME_COLUMNS = ("date", "currency", "nok_per_unit", "unit_mult")


class NorgesBankError(RuntimeError):
    """Base class for anything this module raises about the service."""


class NorgesBankNoData(NorgesBankError):
    """The service answered 404: no observations for that key and window.

    Also raised for an unknown dimension value, because the service does not
    distinguish the two. :func:`fetch_rates` validates codes first for that
    reason.
    """


class NorgesBankRequestError(NorgesBankError):
    """The service rejected the request (400/406) or failed (5xx).

    These arrive as XML even when ``format=sdmx-json`` was requested, so the
    message carries the body verbatim, truncated.
    """


class HttpSession(Protocol):
    """The one method this module needs from ``requests``.

    Typed as a protocol so tests can pass a stub instead of monkeypatching the
    library, and so a caller can supply a ``requests.Session`` with retries.
    """

    def get(self, url: str, **kwargs: Any) -> requests.Response:  # pragma: no cover
        ...


@dataclass(frozen=True)
class Series:
    """One decoded SDMX series with its multipliers already applied."""

    key: str
    """Dimension values joined by ``.``, e.g. ``B.USD.NOK.SP``."""

    dimensions: dict[str, str] = field(default_factory=dict)
    """Dimension id → code, in the order the structure declared them."""

    unit_mult: int = 1
    """The divisor that was applied to every observation."""

    decimals: int = 4
    """Provider precision hint (``DECIMALS``), preserved for display."""

    collection: str = ""
    """``C`` = ECB concertation 14:15 CET for ``B``; ``A`` = period average."""

    observations: dict[str, float] = field(default_factory=dict)
    """Observation date (ISO ``YYYY-MM-DD``) → NOK per one unit of ``currency``."""

    @property
    def currency(self) -> str:
        """The ``BASE_CUR`` code, or an empty string if the dimension is absent."""
        return self.dimensions.get("BASE_CUR", "")


def build_url(
    key: str,
    *,
    start: str | None = None,
    end: str | None = None,
    last: int | None = None,
    first: int | None = None,
    locale: str = "en",
    base: str = BASE_URL,
    dataflow: str = DATAFLOW,
) -> str:
    """Compose a data URL for ``key``.

    ``key`` is ``FREQ.BASE_CUR.QUOTE_CUR.TENOR`` with ``+`` for alternatives and
    an empty segment as a wildcard (``B..NOK.SP`` = every currency). Periods
    accept ``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``. Query-string characters in
    the key are rejected: the service would read them as dimension values and
    answer *404 no data*.

    The path is ``/api/data/{dataflow}/{key}`` — the dataflow id is easy to drop
    and the service then reads the key as the dataflow name and answers *"No
    Dataflow exists for query"*, which looks like a bad key.
    """
    if not key:
        raise ValueError("key must not be empty; use 'B..NOK.SP' for all currencies")
    for bad in ("?", "&", "#", "/", " ", "\t", "\n"):
        if bad in key:
            raise ValueError(
                f"key {key!r} contains {bad!r}; the query string must be passed as "
                "keyword arguments, not appended to the key, and the dataflow "
                "is added by this function"
            )

    segments = key.split(".")
    if len(segments) != 4:
        raise ValueError(
            f"key {key!r} has {len(segments)} segments; expected "
            "FREQ.BASE_CUR.QUOTE_CUR.TENOR (4), with an empty segment as wildcard"
        )
    if segments[0] and segments[0] not in FREQUENCIES:
        raise ValueError(
            f"key {key!r} starts with frequency {segments[0]!r}; "
            f"populated frequencies are {sorted(FREQUENCIES)}"
        )

    params: list[tuple[str, str]] = [("format", "sdmx-json"), ("locale", locale)]
    if start is not None:
        params.append(("startPeriod", start))
    if end is not None:
        params.append(("endPeriod", end))
    if last is not None:
        params.append(("lastNObservations", str(last)))
    if first is not None:
        params.append(("firstNObservations", str(first)))

    query = "&".join(f"{name}={quote(value, safe='')}" for name, value in params)
    return f"{base}/{dataflow}/{key}?{query}"


def decode(payload: dict[str, Any]) -> list[Series]:
    """Decode an SDMX-JSON 1.0 data message into :class:`Series` objects.

    Three independent index spaces have to be resolved, which is why this is
    not a one-liner:

    ===========================  ==========================================
    ``"0:2:0:0"``                index into each ``dimensions.series[i].values``
    ``series["attributes"]``     index into each ``attributes.series[i].values``
    ``observations["37"]``       index into ``dimensions.observation[0].values``
    ===========================  ==========================================

    Attribute value lists are per attribute and shrink to the values present in
    the response, so a three-currency query can make ``UNIT_MULT`` a two-element
    list. Positions are therefore never hardcoded.
    """
    if "errors" in payload:
        raise NorgesBankNoData(str(payload["errors"]))

    data = payload.get("data", payload)
    datasets = data.get("dataSets") or [{}]
    raw_series: dict[str, Any] = datasets[0].get("series", {})
    if not raw_series:
        return []

    structure = data["structure"]
    series_dims = structure["dimensions"]["series"]
    dim_ids = [dim["id"] for dim in series_dims]
    dim_codes = [[value["id"] for value in dim["values"]] for dim in series_dims]
    times = [value["id"] for value in structure["dimensions"]["observation"][0]["values"]]

    attribute_ids: list[str] = []
    attribute_codes: list[list[str]] = []
    for attribute in structure.get("attributes", {}).get("series", []):
        attribute_ids.append(attribute["id"])
        attribute_codes.append([value["id"] for value in attribute["values"]])

    decoded: list[Series] = []
    for series_key, body in raw_series.items():
        positions = [int(part) for part in series_key.split(":")]
        dimensions = {
            dim_ids[i]: dim_codes[i][positions[i]] for i in range(len(dim_ids))
        }
        label = ".".join(dimensions[dim_id] for dim_id in dim_ids)

        attributes = {
            attribute_ids[i]: attribute_codes[i][body["attributes"][i]]
            for i in range(len(attribute_ids))
        }

        mult_code = attributes.get("UNIT_MULT", "0")
        if mult_code not in UNIT_MULT:
            raise NorgesBankError(
                f"unknown UNIT_MULT code {mult_code!r} on {label}; "
                "extend UNIT_MULT before trusting the values"
            )
        divisor = UNIT_MULT[mult_code]
        decimals = int(attributes.get("DECIMALS", "4"))

        observations: dict[str, float] = {}
        for position, values in body.get("observations", {}).items():
            raw = values[0] if values else None
            if raw is None or raw == "":
                continue
            # Dividing by 100 adds places, so keep the provider precision plus
            # headroom for the shift rather than truncating the scaled value.
            observations[times[int(position)]] = round(float(raw) / divisor, decimals + 6)

        decoded.append(
            Series(
                key=label,
                dimensions=dimensions,
                unit_mult=divisor,
                decimals=decimals,
                collection=attributes.get("COLLECTION", ""),
                observations=observations,
            )
        )

    return decoded


def fetch_key(
    key: str,
    *,
    start: str | None = None,
    end: str | None = None,
    last: int | None = None,
    first: int | None = None,
    timeout: int = 60,
    session: HttpSession | None = None,
) -> list[Series]:
    """Request one key and decode it. Raises :class:`NorgesBankError` subclasses.

    A 404 is turned into :class:`NorgesBankNoData`. Remember that the service
    uses 404 both for "empty window" and "unknown dimension value".
    """
    url = build_url(key, start=start, end=end, last=last, first=first)
    client = session or requests

    response = client.get(url, timeout=timeout, headers={"Accept-Encoding": "gzip"})
    if response.status_code == 404:
        raise NorgesBankNoData(f"no data for {key}: {_error_message(response)}")
    if response.status_code >= 400:
        raise NorgesBankRequestError(
            f"HTTP {response.status_code} for {key}: {_error_message(response)}"
        )

    try:
        payload = response.json()
    except json.JSONDecodeError as exc:  # the error paths answer in XML
        raise NorgesBankRequestError(
            f"HTTP {response.status_code} returned non-JSON body: {response.text[:300]}"
        ) from exc

    return decode(payload)


def _error_message(response: requests.Response) -> str:
    """Pull the human-readable part out of a JSON or XML SDMX error body."""
    try:
        payload = response.json()
    except json.JSONDecodeError:
        return " ".join(response.text.split())[:300]

    errors = payload.get("errors")
    if isinstance(errors, list) and errors:
        messages = [str(item.get("message", item)) for item in errors]
        return "; ".join(messages)
    return str(payload)[:300]


def _key_for(currencies: str | Iterable[str] | None, frequency: str, include_indices: bool) -> str:
    """Build the path key for a currency selection, validating the codes.

    Validation is deliberate: the service answers 404 for an unknown code with
    exactly the message it uses for an empty window, so this converts a typo
    into a readable ``ValueError`` before any request is made.
    """
    if frequency not in FREQUENCIES:
        raise ValueError(
            f"frequency {frequency!r} is not populated; choose from {sorted(FREQUENCIES)}"
        )

    if currencies is None:
        return f"{frequency}..NOK.{TENOR}"

    if isinstance(currencies, str):
        codes = [currencies.upper()]
    else:
        codes = [str(code).upper() for code in currencies]
    if not codes:
        raise ValueError("currencies must not be empty; use None for every currency")

    allowed = CURRENCY_CODES | (INDEX_CODES if include_indices else frozenset())
    unknown = [code for code in codes if code not in allowed]
    if unknown:
        indices = [code for code in unknown if code in INDEX_CODES]
        hint = ""
        if indices:
            plural = "indices" if len(indices) > 1 else "index"
            verb = "are" if len(indices) > 1 else "is"
            hint = (
                f"; {', '.join(indices)} {verb} a krone {plural}"
                ", pass include_indices=True"
            )
        raise ValueError(
            f"unknown currency code(s) {', '.join(unknown)}{hint}; "
            f"known codes: {', '.join(sorted(allowed))}"
        )

    return f"{frequency}.{'+'.join(codes)}.NOK.{TENOR}"


def to_frame(series: Sequence[Series], *, include_indices: bool = False) -> pd.DataFrame:
    """Stack decoded series into a long frame.

    Columns: ``date`` (datetime64), ``currency``, ``nok_per_unit`` and
    ``unit_mult``. The units are **already applied** — ``unit_mult`` is kept so
    the transformation stays auditable, not so it can be applied again.
    """
    rows: list[dict[str, Any]] = []
    for item in series:
        currency = item.currency
        if not currency:
            raise NorgesBankError(f"series {item.key!r} has no BASE_CUR dimension")
        if currency in INDEX_CODES and not include_indices:
            continue
        for day, value in item.observations.items():
            rows.append(
                {
                    "date": day,
                    "currency": currency,
                    "nok_per_unit": value,
                    "unit_mult": item.unit_mult,
                }
            )

    frame = pd.DataFrame(rows, columns=list(FRAME_COLUMNS))
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"])
    frame["currency"] = frame["currency"].astype(str)
    frame["nok_per_unit"] = frame["nok_per_unit"].astype(float)
    frame["unit_mult"] = frame["unit_mult"].astype(int)
    return frame.sort_values(["currency", "date"]).reset_index(drop=True)


def fetch_rates(
    currencies: str | Iterable[str] | None = None,
    *,
    frequency: str = DEFAULT_FREQUENCY,
    start: str | None = None,
    end: str | None = None,
    last: int | None = None,
    include_indices: bool = False,
    timeout: int = 60,
    session: HttpSession | None = None,
) -> pd.DataFrame:
    """Fetch a currency selection as a long frame.

    ``currencies=None`` asks the service for every base currency (``B..NOK.SP``)
    and then drops the index codes locally. Passing an explicit list is
    preferable in a notebook: it keeps the request small and the result
    reproducible if Norges Bank later adds a currency.
    """
    key = _key_for(currencies, frequency, include_indices)
    series = fetch_key(key, start=start, end=end, last=last, timeout=timeout, session=session)
    return to_frame(series, include_indices=include_indices)


def pivot(frame: pd.DataFrame) -> pd.DataFrame:
    """Wide view: one column per currency, dates on the index.

    Convenient for plotting and for cross-rate arithmetic. Business-day
    frequencies leave different currencies with different histories (a retired
    code ends), so the result is deliberately not forward-filled.
    """
    return frame.pivot_table(
        index="date", columns="currency", values="nok_per_unit", aggfunc="first"
    )


def _read_parquet_frame(path: Path) -> pd.DataFrame:
    """Read one of the pinned parquet frames with parsed dates."""
    frame = pd.read_parquet(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def _requested_codes(currencies: str | Iterable[str]) -> list[str]:
    """Normalise one code or a sequence of codes to an upper-case list."""
    codes = [currencies] if isinstance(currencies, str) else list(currencies)
    wanted = [str(code).strip().upper() for code in codes if str(code).strip()]
    if not wanted:
        raise ValueError("currencies must name at least one code")
    return wanted


@st.cache_data(ttl=12 * 3600, show_spinner="Loading Norges Bank exchange rates...")
def load(currencies: str | Iterable[str] | None = None) -> pd.DataFrame:
    """Return the business-day history as a long frame.

    ``currencies=None`` keeps the pinned view: the committed EUR/USD slice
    first (``data/precomputed``, reproduces the figures in the write-up), then
    the parquet snapshot (``data/cache``, every currency), then a live request.
    The first two are pinned artifacts; only the third needs the network.

    Passing one code or a sequence asks for those codes. The slice holds only
    EUR and USD, so a selection reads the snapshot instead and filters it; a
    code the snapshot does not hold raises rather than returning a short frame.
    With no snapshot the request goes to the service.
    """
    if currencies is None:
        if SLICE_PATH.exists():
            return _read_parquet_frame(SLICE_PATH)
        if CACHE_PATH.exists():
            return _read_parquet_frame(CACHE_PATH)
        return fetch_rates()

    wanted = _requested_codes(currencies)
    if not CACHE_PATH.exists():
        return fetch_rates(wanted)

    frame = _read_parquet_frame(CACHE_PATH)
    available = sorted(str(code) for code in frame["currency"].unique())
    missing = [code for code in wanted if code not in available]
    if missing:
        raise KeyError(
            f"Norges Bank snapshot has no {missing}; available: "
            f"{', '.join(available)}. Run refresh_cache() for a wider snapshot."
        )
    return frame.loc[frame["currency"].isin(wanted)].reset_index(drop=True)


def _today() -> pd.Timestamp:
    """Today at midnight. A function, not an inline call, so tests can pin it.

    Nothing in the tail path may depend on the wall clock: a test that reads it
    passes today and fails tomorrow.
    """
    return pd.Timestamp.today().normalize()


def _base_frame() -> pd.DataFrame:
    """The pinned history a tail is appended to: slice, snapshot, then load().

    The same precedence as :func:`load`, written out so the tail never reads a
    different base from the one the page charts.
    """
    if SLICE_PATH.exists():
        return _read_parquet_frame(SLICE_PATH)
    if CACHE_PATH.exists():
        return _read_parquet_frame(CACHE_PATH)
    return load()


def latest_tail(
    currencies: str | Iterable[str] = ("EUR", "USD"),
    *,
    session: HttpSession | None = None,
    timeout: int = 60,
) -> tuple[pd.DataFrame, int, pd.Timestamp | None]:
    """Append the business days after the committed slice to the pinned history.

    Requests **only** ``slice_max + 1 day → today``, so the call is a handful of
    rows rather than a full history. Returns ``(frame, new_days, last_live)``:

    ``frame``
        The pinned history for ``currencies`` plus the live tail, de-duplicated
        on ``(date, currency)`` with the live row winning. A day the provider
        revises is therefore the provider's latest value, not the slice's.
    ``new_days``
        Business days returned after ``slice_max`` — weekends and Norwegian
        holidays are absent, so an empty weekend is zero, not missing data.
    ``last_live``
        The last date the live request returned, or ``None`` when it returned
        nothing.

    :class:`NorgesBankNoData` is the service's answer for an empty window
    (404, shared with an unknown code), so it is treated as zero new rows rather
    than an error. Any other :class:`NorgesBankError` propagates: the page shows
    it and falls back to the slice, and a caller that swallowed it would hide a
    5xx or a malformed body behind "already current".

    No Streamlit cache here: this is the testable core, wrapped by
    :func:`load_latest` for the app.
    """
    wanted = _requested_codes(currencies)
    base = _base_frame()
    base = base.loc[base["currency"].isin(wanted)]
    base = base.loc[:, list(FRAME_COLUMNS)].reset_index(drop=True)
    if base.empty:
        return base, 0, None

    slice_max = cast(pd.Timestamp, base["date"].max())
    today = _today()
    start = slice_max + pd.Timedelta(days=1)
    if start > today:
        # The pinned history already reaches today; a window whose start is
        # after its end is not a valid request, and there is nothing to add.
        return base, 0, None

    try:
        live = fetch_rates(
            wanted,
            start=start.strftime("%Y-%m-%d"),
            end=today.strftime("%Y-%m-%d"),
            session=session,
            timeout=timeout,
        )
    except NorgesBankNoData:
        return base, 0, None

    live = live.reindex(columns=list(FRAME_COLUMNS))
    if live.empty:
        return base, 0, None

    live["date"] = pd.to_datetime(live["date"])
    live["currency"] = live["currency"].astype(str)
    live["nok_per_unit"] = live["nok_per_unit"].astype(float)
    live["unit_mult"] = live["unit_mult"].astype(int)

    new_days = int(live.loc[live["date"] > slice_max, "date"].nunique())
    last_live = cast(pd.Timestamp, live["date"].max())

    # keep="last": the live rows come second, so a revision of a day the slice
    # already holds replaces the slice's value instead of duplicating the key.
    combined = pd.concat([base, live], ignore_index=True)
    combined = combined.drop_duplicates(subset=["date", "currency"], keep="last")
    combined["date"] = pd.to_datetime(combined["date"])
    combined["currency"] = combined["currency"].astype(str)
    combined["nok_per_unit"] = combined["nok_per_unit"].astype(float)
    combined["unit_mult"] = combined["unit_mult"].astype(int)
    combined = combined.sort_values(["currency", "date"]).reset_index(drop=True)
    return combined, new_days, last_live


@st.cache_data(ttl=12 * 3600, show_spinner="Fetching data...")
def load_latest(
    currencies: tuple[str, ...] = ("EUR", "USD"),
) -> tuple[pd.DataFrame, int, pd.Timestamp | None]:
    """Cached :func:`latest_tail` for the page. ``.clear()`` works like ``load``.

    The spinner is off because the page shows its own ``st.status`` around the
    call; two waiting indicators for one request is noise. The cache lasts 12
    hours, matching :func:`load` — the service appends daily, so a shorter TTL
    would only re-ask for the same rows.
    """
    return latest_tail(currencies)


def refresh_cache(currencies: str | Iterable[str] | None = None) -> Path:
    """Fetch from the service and overwrite the parquet snapshot.

    Returns the path written. The snapshot is gitignored: it is a run-time
    artifact, not a source file.
    """
    frame = fetch_rates(currencies)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(CACHE_PATH, index=False)
    return CACHE_PATH


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: ``python -m src.utils.norges_bank --refresh``."""
    parser = argparse.ArgumentParser(description="Norges Bank exchange-rate snapshot")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="fetch from the service and overwrite the parquet snapshot",
    )
    parser.add_argument(
        "--currencies",
        help="comma-separated codes, e.g. USD,EUR,JPY (default: every currency)",
    )
    args = parser.parse_args(argv)

    codes = [code.strip() for code in args.currencies.split(",")] if args.currencies else None

    if args.refresh:
        path = refresh_cache(codes)
        frame = pd.read_parquet(path)
        print(f"wrote {path} ({len(frame):,} rows, {frame['currency'].nunique()} series)")
        return 0

    frame = load()
    print(f"{len(frame):,} rows, {frame['currency'].nunique()} currencies")
    print(frame.groupby("currency")["date"].agg(["min", "max"]).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
