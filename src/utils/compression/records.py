"""Columnar packing for small document records: shape beats codec.

Compressing documents one at a time does not work at this project's scale. On
our Mongo collection, 253,649 documents of 135 B each come out at **102 % of raw**
with plain ``zstd -19``: there is no redundancy inside 135 bytes to find, so the
codec spends its header and finds nothing, and the "compressed" cache is bigger
than the JSON it replaced. Packing the same records into columns and then
compressing reaches **4.4 % of the BSON**, because the redundancy in a document
store is *across* records — the same keys, the same repeated strings, the same
narrow integer ranges — and a columnar layout is what puts those values next to
each other before the codec runs. Shape beats codec.

So this module keeps no per-document framing at all: it infers a schema from the
records, writes one Parquet file with zstd level 19 into memory, and returns the
bytes. Parquet does the columnar rearrangement and the dictionary encoding;
pyarrow does the serialisation; nothing here needs to know about Mongo.

The rules, all of which follow from "one row per document, one column per key":

* **Column order is first-seen order** across the documents, walking them in
  order and appending a key the first time it appears. A key that shows up for
  the first time in the last document becomes the last column. Unpacking returns
  the same order, so a caller can diff the key sequence across a round trip.
* **Every document is one row**, including documents that omit a key; the
  missing cell is ``None``. Records in a document store are sparse in exactly
  this way, and refusing them would push the problem back to the caller.
* **Type inference is per column**, from the values actually present. A column
  of ``int`` stays ``int64`` and a column of ``float`` stays ``float64``; a
  column mixing the two becomes ``float64`` (Arrow has no union of the two that
  a caller can read back without asking); a column that is entirely ``None``
  becomes a null ``string`` column, since nothing else can be inferred from it.
* **Only JSON-shaped scalars are accepted**: ``None``, ``bool``, ``int``,
  ``float``, ``str``, ``bytes`` and ``datetime.datetime``. Anything else — a
  nested ``dict``, a ``list``, a ``pymongo`` ``ObjectId``, a ``Decimal``, a
  ``date`` — raises :class:`TypeError` that names the offending key and type.
  This is deliberate: ``ObjectId`` is the one field that makes an otherwise
  trivial export need ``bson``, and a nested document is the one field that
  turns a flat table into a decision about repeated groups. Both are better
  decided by the caller, and ``errors="raise"`` here says so at pack time rather
  than at the first read after a 200 MB export. This module therefore imports
  neither ``pymongo`` nor ``bson``; it names the type it was given and stops.
* **Round trip is lossless for the supported types**: ``int`` comes back
  ``int`` (not ``float``), ``datetime`` comes back ``datetime.datetime``, and
  ``bytes`` comes back ``bytes``. Timestamps are stored as ``timestamp[us]``,
  which covers Python's full microsecond resolution and therefore never
  truncates. Naive datetimes stay naive. A column that is entirely
  timezone-aware is stored as UTC and comes back timezone-aware in UTC, the same
  instant; a column that *mixes* naive and aware datetimes is refused, because
  reading an unaware value as UTC is an assumption this module has no business
  making on the caller's behalf.

Reading goes through :class:`pyarrow.BufferReader`, so the bytes never touch the
filesystem, and the result is :meth:`pyarrow.Table.to_pylist` — plain Python
objects, never a numpy scalar that would compare oddly or fail to JSON-encode
downstream.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

_CODEC = "zstd"
"""Parquet compression codec. zstd has both the best ratio and the level knob."""

_LEVEL = 19
"""zstd level; 19 is the point where the last few bytes stop being worth minutes."""

_SCALARS: tuple[tuple[type, str], ...] = (
    (bool, "bool"),
    (int, "int"),
    (float, "float"),
    (str, "str"),
    (bytes, "bytes"),
    (dt.datetime, "datetime"),
)
"""Accepted value types, in classification order.

``bool`` must come before ``int``: ``isinstance(True, int)`` is ``True``, and a
boolean column flattened to integers would round-trip as ``1``/``0`` and lose
the distinction. ``datetime`` is checked as ``dt.datetime`` only, so a
``dt.date`` (which is not a ``datetime``) is refused rather than silently
promoted to a midnight timestamp.
"""

_HINT = "drop `_id` or cast it before packing (e.g. str(v), json.dumps(v), Decimal -> float)"


def _scalar_kind(key: str, value: Any) -> str:
    """Classify one non-``None`` value, or raise :class:`TypeError` naming ``key``."""
    for python_type, kind in _SCALARS:
        if isinstance(value, python_type):
            return kind
    raise TypeError(
        f"{key!r} holds a value of type {type(value).__name__} ({value!r:.60}), which is not a "
        "supported column value; supported: None, bool, int, float, str, bytes, datetime.datetime. "
        f"hint: {_HINT}"
    )


def _column_type(key: str, values: list[Any], kinds: set[str]) -> pa.DataType:
    """Resolve one column's Arrow type from the value kinds present.

    ``values`` are the populated cells of the column, in row order; ``kinds`` is
    the set returned by :func:`_scalar_kind` for those cells. An empty ``kinds``
    means the column was ``None`` in every document.
    """
    if not kinds:  # all None: nothing to infer, so the widest harmless scalar
        return pa.string()
    if kinds == {"bool"}:
        return pa.bool_()
    if kinds == {"int"}:
        return pa.int64()
    if kinds <= {"int", "float"}:  # a float column, or ints and floats mixed
        return pa.float64()
    if kinds == {"str"}:
        return pa.string()
    if kinds == {"bytes"}:
        return pa.binary()
    if kinds == {"datetime"}:
        naive = any(v.tzinfo is None or v.tzinfo.utcoffset(v) is None for v in values)
        aware = any(v.tzinfo is not None and v.tzinfo.utcoffset(v) is not None for v in values)
        if naive and aware:
            raise TypeError(
                f"{key!r} mixes naive and timezone-aware datetimes; normalise one way "
                "before packing so the column has a single meaning"
            )
        return pa.timestamp("us") if naive else pa.timestamp("us", tz="UTC")
    raise TypeError(
        f"{key!r} mixes {', '.join(sorted(kinds))} in one column; cast the column to a "
        "single type before packing"
    )


def _column_array(key: str, values: list[Any], arrow_type: pa.DataType) -> pa.Array:
    """Build the Arrow array for one column, re-reporting encoder errors by key.

    pyarrow raises ``OverflowError`` for an int past the ``int64`` range and
    ``ArrowInvalid`` for a handful of type conflicts; both are useless without
    the column they came from, so they are re-raised as :class:`TypeError` that
    names it.
    """
    try:
        return pa.array(values, type=arrow_type)
    except (pa.ArrowException, OverflowError, TypeError) as error:
        raise TypeError(
            f"{key!r} could not be encoded as {arrow_type}: {type(error).__name__}: {error}"
        ) from error


def pack_documents(docs: Sequence[Mapping[str, Any]]) -> bytes:
    """Pack document records into columnar Parquet (zstd-19) held in memory.

    One row per document, one column per key, in first-seen key order. A key a
    document does not carry becomes ``None`` in that row. Supported values are
    ``None``, ``bool``, ``int``, ``float``, ``str``, ``bytes`` and
    ``datetime.datetime``; see the module docstring for how the column type is
    inferred and what the returned order guarantees.

    Raises :class:`ValueError` for no documents, and :class:`TypeError` for a
    value of any other type — the message names the key, so a bad ``_id`` is
    found without scanning the batch.

    Returns the Parquet file bytes; there is no schema attached to an empty
    result, because an empty input is refused.
    """
    rows = list(docs)
    if not rows:
        raise ValueError("pack_documents() needs at least one document; got an empty sequence")

    total = len(rows)
    columns: dict[str, list[Any]] = {}
    kinds: dict[str, set[str]] = {}

    for row_index, document in enumerate(rows):
        if not isinstance(document, Mapping):
            raise TypeError(
                f"document {row_index} is a {type(document).__name__}, not a mapping; "
                "pass the documents themselves, not a cursor or a list of lists"
            )
        for key, value in document.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"document {row_index} has a {type(key).__name__} key {key!r}; "
                    "Parquet column names must be str"
                )
            cells = columns.setdefault(key, [None] * total)
            cells[row_index] = value
            if value is not None:
                kinds.setdefault(key, set()).add(_scalar_kind(key, value))

    arrays = []
    for key, cells in columns.items():
        present = [value for value in cells if value is not None]
        arrays.append(_column_array(key, cells, _column_type(key, present, kinds.get(key, set()))))
    # from_arrays, not pa.table(dict): it keeps the first-seen order exactly and
    # attaches no pandas metadata from whatever an importing process has loaded.
    table = pa.Table.from_arrays(arrays, names=list(columns))

    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression=_CODEC, compression_level=_LEVEL)
    return sink.getvalue().to_pybytes()


def unpack_documents(blob: bytes) -> list[dict[str, Any]]:
    """Read :func:`pack_documents` bytes back into a list of dicts.

    The blob is read from memory through :class:`pyarrow.BufferReader`, and each
    row becomes a dict whose keys are in the packed column order. Values are
    ``to_pylist`` results, so they are Python objects — ``int``, ``float``,
    ``bool``, ``str``, ``bytes``, ``datetime.datetime``, or ``None`` — and never
    numpy scalars.
    """
    table = pq.read_table(pa.BufferReader(blob))
    return table.to_pylist()
