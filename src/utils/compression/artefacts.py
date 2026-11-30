"""Artefact writes with the provenance kept beside them, not inside them.

A compressed file on disk answers one question — "what are my bytes?" — and
:mod:`src.utils.compression.frame` answers it completely. It cannot answer the
questions an operator actually asks a week later: which role and codec produced
this, at what level, was the level honoured, how long did the write take, and
does the file on disk still match the payload that was handed in. The frame
header could carry some of that, but only what the writer knew at write time and
only by spending header bytes forever; a sidecar file can grow, and its absence
is a fact rather than a corruption.

So every write here leaves ``<name>.manifest.json`` next to ``<name>``: one
small JSON object per artefact, written *after* the artefact so a manifest never
describes a file that does not exist. It is read by humans and by tooling that
will not open a 40 MB payload to learn its codec.

**Why the manifest is written with its own tmp + :func:`os.replace`.** An
in-place rewrite of a JSON file is the one write where a crash is visible as
invalid JSON *and* as plausible-looking nonsense (`{"path": "/…", "role": "ho`),
which is worse than no manifest at all. The temporary file lives in the
destination's own directory because a rename across filesystems is a copy.

**Why parquet gets the same treatment.** :func:`pyarrow.parquet.write_table`
opens the destination for writing, truncating it, and only then emits row
groups: a failure halfway through turns the previous good file into a truncated
one, and it is not atomic. Writing to a temporary path in the same directory,
fsyncing it and replacing the destination keeps the old table readable for as
long as the new one is incomplete.

**Why one shape of manifest for two kinds of file.** A framed artefact records
``codec``/``level``/``honours_level``; a parquet artefact records
``compression``/``compression_level`` and repeats them under the same generic
keys, so a reader that only wants "what compression, at what level, how big"
reads one key set regardless of which writer produced the file. ``raw_size`` is
``None`` for parquet because pyarrow owns the encoding: the caller's row count
is the meaningful denominator there, not a byte count that was never in hand.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # pyarrow is a project dependency, but reading a manifest must not need it
    import pyarrow as pa
except ImportError:  # pragma: no cover - exercised only on a broken install
    pa = None  # type: ignore[assignment]

from src.utils.compression.codecs import get_codec
from src.utils.compression.frame import read_frame, write_frame
from src.utils.compression.policy import choose

PARQUET_LEVEL_CODECS = frozenset({"zstd", "gzip", "brotli", "lz4"})
"""Parquet codecs that take a compression level.

Verified against pyarrow 24: ``snappy`` and ``none`` raise
``ArrowInvalid: Codec 'snappy' doesn't support setting a compression level``, so
claiming ``honours_level`` for them would be a manifest that lies.
"""


def manifest_path(path: str | Path) -> Path:
    """The sidecar manifest belonging to ``path``: ``path + ".manifest.json"``.

    The suffix is appended rather than replaced, so ``cache/roads.zst`` and
    ``cache/roads.parquet`` cannot collide in the same directory.
    """
    return Path(str(path) + ".manifest.json")


def write_framed(
    path: str | Path,
    payload: bytes,
    role: str = "hot-frame",
    *,
    record: bool = True,
) -> dict[str, Any]:
    """Frame ``payload`` at ``role``'s policy and write it to ``path``.

    The codec and level come from :func:`src.utils.compression.policy.choose`,
    so a caller names what the bytes are *for* and the measurement behind the
    choice stays in one table. The frame itself is written by
    :func:`src.utils.compression.frame.write_frame` — this module adds the
    manifest, not a second writer.

    ``pack_ms`` covers the pack and the write together, since that is the cost
    the caller waits for. ``record=False`` skips the sidecar for scaffolding
    writes (a probe, a test fixture) that should not leave a second file behind.

    Returns the manifest dict. The parent directory is not created for you.
    """
    policy = choose(role)
    destination = Path(path)

    started = time.perf_counter()
    write_frame(destination, payload, policy.codec, policy.level)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    manifest: dict[str, Any] = {
        "path": str(destination.resolve()),
        "role": role,
        "codec": policy.codec,
        "level": policy.level,
        "honours_level": get_codec(policy.codec).honours_level,
        "pyarrow": _pyarrow_version(),
        "size": destination.stat().st_size,
        "raw_size": len(payload),
        "pack_ms": round(elapsed_ms, 2),
        "written_at": _utc_now(),
        "crc32": zlib.crc32(payload),
    }
    if record:
        _write_json_atomic(manifest_path(destination), manifest)
    return manifest


def read_framed(path: str | Path) -> bytes:
    """Read ``path`` and return its verified payload.

    Exactly :func:`src.utils.compression.frame.read_frame`: a framed artefact is
    only trustworthy after its length and CRC have been checked, so there is no
    unchecked variant to reach for here.
    """
    return read_frame(path)


def write_parquet(
    path: str | Path,
    table: Any,
    compression: str = "zstd",
    compression_level: int = 19,
) -> dict[str, Any]:
    """Write an Arrow ``table`` to ``path`` atomically and record its manifest.

    pyarrow writes parquet in place, truncating the destination first, so the
    table is built at a temporary path in the same directory, fsynced, and moved
    into place — a crash leaves the previous file intact and no ``.tmp`` behind.
    ``compression_level`` is passed through unclamped: a codec that cannot take
    a level (``snappy``, ``none``) raises from pyarrow, which is the honest
    answer for a level the caller explicitly asked for.

    Returns the manifest dict, which carries ``rows`` instead of a byte-based
    ``raw_size`` (``None``): the encoded size is pyarrow's business, the row
    count is the caller's.
    """
    import pyarrow.parquet as pq  # local: importing this module must not need parquet

    destination = Path(path)
    handle, temporary = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    os.close(handle)  # pyarrow opens the path itself and truncates it
    try:
        pq.write_table(
            table, temporary, compression=compression, compression_level=compression_level
        )
        descriptor = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise

    manifest: dict[str, Any] = {
        "path": str(destination.resolve()),
        "codec": compression,
        "level": compression_level,
        "honours_level": str(compression).strip().lower() in PARQUET_LEVEL_CODECS,
        "compression": compression,
        "compression_level": compression_level,
        "pyarrow": _pyarrow_version(),
        "size": destination.stat().st_size,
        "rows": table.num_rows,
        "raw_size": None,
        "written_at": _utc_now(),
    }
    _write_json_atomic(manifest_path(destination), manifest)
    return manifest


def _pyarrow_version() -> str | None:
    """pyarrow's version, or ``None`` when the install lacks it.

    Recorded because a parquet or zstd frame is only reproducible against the
    pyarrow that produced it, and ``None`` says "no pyarrow here" rather than an
    empty string that reads like a version.
    """
    return getattr(pa, "__version__", None) if pa is not None else None


def _utc_now() -> str:
    """Now, as ISO 8601 UTC with a trailing ``Z``.

    ``+00:00`` is what :meth:`datetime.isoformat` emits and is valid, but a
    manifest is parsed by hand as often as by code, and one spelling beats two.
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _write_json_atomic(destination: Path, document: dict[str, Any]) -> None:
    """Write ``document`` to ``destination`` as JSON, atomically.

    Temporary file in the destination's own directory, fsync, then
    :func:`os.replace`; the temporary is removed on any failure so a broken
    write does not leave a ``.tmp`` for the next reader to trip over.
    """
    text = json.dumps(document, indent=2) + "\n"
    handle, temporary = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
