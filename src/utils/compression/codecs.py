"""Compression backends behind :mod:`src.utils.compression.frame`.

The frame header stores one codec id, so every backend the project can read
back has to be described in one place: a stable id, the two functions the
frame needs, and whether the level byte means anything to it. That is
:class:`CodecSpec`, and :data:`CODECS` is the whole table.

**Why four standard-library codecs plus three pyarrow ones.** ``zlib``,
``gzip``, ``bz2`` and ``lzma`` are free — they are in the interpreter and they
take a level. ``zstd``, ``brotli`` and ``lz4`` have no standard-library
implementation and their Python bindings (``zstandard``, ``brotli``, ``lz4``)
are not project dependencies; pyarrow is (pandas reads parquet through it) and
it exposes all three through ``pa.compress``/``pa.decompress``. The price is
that pyarrow's frame API takes no compression level, so those specs report
``honours_level=False``: the header byte records the level the caller asked
for, not the level used, and pyarrow compresses at the codec's default
(effectively zstd level 1). Callers that need a specific zstd level have to
add ``zstandard`` as a dependency first — a decision, not something this
module can paper over.

**The two pyarrow traps, both verified on this machine.** ``pa.decompress``
*defaults to the lz4 codec*, so a zstd frame handed to it without ``codec=``
fails with ``LZ4 decompress failed: ERROR_frameType_unknown`` — a message that
mentions lz4 and sends you looking in the wrong place. And every pyarrow frame
format requires ``decompressed_size``: without it the call raises
``ValueError: Must pass decompressed_size``. Both are passed explicitly in
:func:`_arrow_decompress`; neither has a default that would do the right
thing.

**Availability is probed, never assumed.** pyarrow can be built without brotli,
and a missing backend must not break importing the package or the app. Each
spec is round-tripped once at import time; a codec that fails is kept in the
table with ``available=False`` and the failure in :attr:`CodecSpec.detail`, so
:func:`get_codec` can report it by name instead of raising something opaque
from deep inside a decoder.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
import zlib
from dataclasses import dataclass, replace
from typing import Callable

try:  # pyarrow is a project dependency, but importing it must not be required
    import pyarrow as pa
except ImportError:  # pragma: no cover - exercised only on a broken install
    pa = None  # type: ignore[assignment]

PROBE = b"IND320 frame probe " * 4
"""The bytes every codec is round-tripped on at import time."""

PROBE_LEVEL = 0
"""Probed at the default level: a level outside a backend's range is a caller error, not a missing codec."""


@dataclass(frozen=True)
class CodecSpec:
    """One codec, as the frame format needs to see it."""

    id: int
    """The byte stored in the frame header. Fixed: never renumber."""

    name: str
    """The name :func:`get_codec` accepts, e.g. ``"zstd"``."""

    pack: Callable[[bytes, int], bytes]
    """``pack(payload, level) -> compressed``; ``level`` 0 means the backend default."""

    unpack: Callable[[bytes, int], bytes]
    """``unpack(blob, raw_len) -> payload``. ``raw_len`` is the header's claim,
    and the most a decoder may return or allocate (it is given ``raw_len + 1``
    as a hard output cap, so a stream that expands further is cut off and
    rejected by :func:`frame.unpack`'s length comparison)."""

    honours_level: bool
    """Whether a non-zero level actually changes the output."""

    available: bool
    """Whether this codec round-tripped at import time on this machine."""

    detail: str
    """Where the implementation comes from, or why it is unavailable."""


def _resolve_level(level: int, low: int, high: int, default: int, *, codec: str) -> int:
    """Turn the header's level byte into a level this backend accepts.

    ``0`` means "the backend default": the frame byte records a request, and a
    caller who has no opinion should not need to know four different ranges. A
    non-zero level outside ``low..high`` is rejected rather than clamped,
    because the header would then record a level that was not used.
    """
    if level == 0:
        return default
    if not low <= level <= high:
        raise ValueError(
            f"{codec} accepts levels {low}-{high}, or 0 for the default, not {level}"
        )
    return level


def _none_pack(payload: bytes, _level: int) -> bytes:
    return payload


def _none_unpack(blob: bytes, _raw_len: int) -> bytes:
    return blob


def _zlib_pack(payload: bytes, level: int) -> bytes:
    return zlib.compress(payload, _resolve_level(level, 1, 9, 6, codec="zlib"))


def _zlib_unpack(blob: bytes, raw_len: int) -> bytes:
    """Decode at most ``raw_len + 1`` bytes, so the header bounds the allocation.

    ``raw_len`` is the frame header's claim, and it is used here as a memory
    bound, not just as an expectation: ``decompress(blob, max_length)`` stops
    producing output at ``raw_len + 1`` bytes, so a body that expands past the
    claim — a decompression bomb — cannot be materialised. The extra byte is
    what turns "the stream is bigger than claimed" into an over-length return
    that :func:`frame.unpack`'s length comparison rejects; it is also why the
    limit is never allowed to be zero, since ``max_length=0`` means no limit.

    A stream that ends before it has produced everything it promised is still
    reported as truncated, as ``zlib.decompress`` would, rather than returned
    short: ``eof`` is only true once the trailer has been consumed.
    """
    decoder = zlib.decompressobj()
    payload = decoder.decompress(blob, raw_len + 1)
    if len(payload) <= raw_len and not decoder.eof:
        raise zlib.error("incomplete or truncated compressed stream")
    return payload


def _gzip_pack(payload: bytes, level: int) -> bytes:
    # mtime=0 keeps the gzip header free of the clock: without it two calls on
    # the same payload produce different bytes and every determinism check and
    # content hash downstream becomes noise.
    return gzip.compress(
        payload, compresslevel=_resolve_level(level, 1, 9, 9, codec="gzip"), mtime=0
    )


def _gzip_unpack(blob: bytes, raw_len: int) -> bytes:
    """Decode at most ``raw_len + 1`` bytes, so the header bounds the allocation.

    ``gzip.decompress`` is unbounded, so the gzip wrapper is driven through a
    bounded zlib decompressor instead: ``16 + zlib.MAX_WBITS`` selects gzip's
    framing and ``max_length=raw_len + 1`` caps the output. Anything beyond that
    is left in the decoder, and :func:`frame.unpack`'s length comparison rejects
    the frame; see :func:`_zlib_unpack` for why the limit is ``raw_len + 1``.

    Two whole-stream behaviours are kept: a truncated stream raises (``eof``
    false), and bytes after the end of the member raise, as ``gzip.decompress``
    does when the tail is not another gapless member.
    """
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    payload = decoder.decompress(blob, raw_len + 1)
    if len(payload) <= raw_len:
        if not decoder.eof:
            raise zlib.error("incomplete or truncated gzip stream")
        if decoder.unused_data:
            raise zlib.error("trailing data after the gzip stream")
    return payload


def _bz2_pack(payload: bytes, level: int) -> bytes:
    return bz2.compress(payload, compresslevel=_resolve_level(level, 1, 9, 9, codec="bz2"))


def _bz2_unpack(blob: bytes, raw_len: int) -> bytes:
    """Decode at most ``raw_len + 1`` bytes, so the header bounds the allocation.

    ``bz2.decompress`` materialises the whole stream; the incremental
    decompressor takes ``max_length`` and stops at ``raw_len + 1`` bytes, so a
    body that expands past the header's claim (a decompression bomb) is never
    fully allocated. The over-length return is then rejected by
    :func:`frame.unpack`'s length comparison; see :func:`_zlib_unpack` for why
    the limit is ``raw_len + 1`` rather than ``raw_len``.

    A stream that ends before its end-of-stream marker raises, as
    ``bz2.decompress`` would, instead of being returned short.
    """
    decoder = bz2.BZ2Decompressor()
    payload = decoder.decompress(blob, max_length=raw_len + 1)
    if len(payload) <= raw_len and not decoder.eof:
        raise ValueError("Compressed data ended before the end-of-stream marker was reached")
    return payload


def _lzma_pack(payload: bytes, level: int) -> bytes:
    # Presets 0-9 only: PRESET_EXTREME is 1 << 31 and would not fit the level
    # byte, so the frame could not record what it actually used.
    return lzma.compress(payload, preset=_resolve_level(level, 0, 9, 6, codec="lzma"))


def _lzma_unpack(blob: bytes, raw_len: int) -> bytes:
    """Decode at most ``raw_len + 1`` bytes, so the header bounds the allocation.

    ``lzma.decompress`` materialises the whole stream; the incremental
    decompressor takes ``max_length`` and stops at ``raw_len + 1`` bytes, which
    is the only thing keeping a crafted header from forcing a multi-megabyte
    allocation out of a few kilobytes of lzma. The over-length return is
    rejected by :func:`frame.unpack`'s length comparison; see
    :func:`_zlib_unpack` for why the limit is ``raw_len + 1``.

    A stream that ends before its end-of-stream marker raises
    :class:`lzma.LZMAError`, as ``lzma.decompress`` would, instead of being
    returned short.
    """
    decoder = lzma.LZMADecompressor()
    payload = decoder.decompress(blob, max_length=raw_len + 1)
    if len(payload) <= raw_len and not decoder.eof:
        raise lzma.LZMAError("Compressed data ended before the end-of-stream marker was reached")
    return payload


def _arrow_compress(payload: bytes, _level: int, *, codec: str) -> bytes:
    if pa is None:  # pragma: no cover - import guard
        raise ImportError("pyarrow is not installed")
    # No level argument exists here; the header records the request regardless.
    return pa.compress(payload, codec=codec, asbytes=True)


def _arrow_decompress(blob: bytes, raw_len: int, *, codec: str) -> bytes:
    if pa is None:  # pragma: no cover - import guard
        raise ImportError("pyarrow is not installed")
    # Both keywords are load-bearing: the default codec is lz4, and these frame
    # formats refuse to decompress without the expected size.
    return pa.decompress(blob, codec=codec, decompressed_size=raw_len, asbytes=True)


def _zstd_pack(payload: bytes, level: int) -> bytes:
    return _arrow_compress(payload, level, codec="zstd")


def _zstd_unpack(blob: bytes, raw_len: int) -> bytes:
    return _arrow_decompress(blob, raw_len, codec="zstd")


def _brotli_pack(payload: bytes, level: int) -> bytes:
    return _arrow_compress(payload, level, codec="brotli")


def _brotli_unpack(blob: bytes, raw_len: int) -> bytes:
    return _arrow_decompress(blob, raw_len, codec="brotli")


def _lz4_pack(payload: bytes, level: int) -> bytes:
    return _arrow_compress(payload, level, codec="lz4")


def _lz4_unpack(blob: bytes, raw_len: int) -> bytes:
    return _arrow_decompress(blob, raw_len, codec="lz4")


def _arrow_detail(codec: str) -> str:
    """Describe a pyarrow-backed codec without claiming a level it cannot take."""
    return (
        f"pyarrow {getattr(pa, '__version__', 'unknown')} {codec} frame; level ignored "
        "(no level argument, effectively level 1)"
    )


def _probed(spec: CodecSpec) -> CodecSpec:
    """Round-trip :data:`PROBE` through ``spec``; mark it unavailable on failure.

    The failure replaces the provenance in :attr:`CodecSpec.detail`: once a
    codec does not work, the only fact a caller can act on is why it does not.
    """
    try:
        if spec.unpack(spec.pack(PROBE, PROBE_LEVEL), len(PROBE)) != PROBE:
            raise ValueError("round trip returned different bytes")
    except Exception as error:  # noqa: BLE001 - any backend failure means "unavailable"
        return replace(
            spec,
            available=False,
            detail=f"{type(error).__name__}: {error}",
        )
    return spec


_SPECS: tuple[CodecSpec, ...] = (
    CodecSpec(0, "none", _none_pack, _none_unpack, False, True, "stored verbatim"),
    CodecSpec(1, "zlib", _zlib_pack, _zlib_unpack, True, True, "stdlib zlib deflate, levels 1-9"),
    CodecSpec(2, "gzip", _gzip_pack, _gzip_unpack, True, True, "stdlib gzip, levels 1-9, mtime=0"),
    CodecSpec(3, "bz2", _bz2_pack, _bz2_unpack, True, True, "stdlib bz2, levels 1-9"),
    CodecSpec(4, "lzma", _lzma_pack, _lzma_unpack, True, True, "stdlib lzma, presets 0-9"),
    CodecSpec(5, "zstd", _zstd_pack, _zstd_unpack, False, True, _arrow_detail("zstd")),
    CodecSpec(6, "brotli", _brotli_pack, _brotli_unpack, False, True, _arrow_detail("brotli")),
    CodecSpec(7, "lz4", _lz4_pack, _lz4_unpack, False, True, _arrow_detail("lz4")),
)

CODECS: dict[str, CodecSpec] = {spec.name: _probed(spec) for spec in _SPECS}
"""Every known codec by name, available or not — the table is the record of both."""

CODECS_BY_ID: dict[int, CodecSpec] = {spec.id: spec for spec in CODECS.values()}
"""The same specs by header id, for reading a frame back."""


def get_codec(name: str) -> CodecSpec:
    """Return the spec for ``name``, raising :class:`UnsupportedCodec` if unusable.

    Names are matched case-insensitively, so a filename suffix or a CLI flag
    does not need normalising at every call site. Unknown and known-but-broken
    codecs are both refused here, with a different message, so a missing pyarrow
    build cannot surface as a ``KeyError`` halfway through unpacking a frame.

    The import is local: :mod:`src.utils.compression.frame` imports this module,
    so importing it back at module level would close a cycle.
    """
    from src.utils.compression.frame import UnsupportedCodec

    spec = CODECS.get(name.strip().lower())
    if spec is None:
        raise UnsupportedCodec(
            f"unknown codec {name!r}; available: {', '.join(available_codecs())}"
        )
    if not spec.available:
        raise UnsupportedCodec(f"codec {spec.name!r} is unavailable: {spec.detail}")
    return spec


def available_codecs() -> tuple[str, ...]:
    """Names of the codecs that work on this machine, in header-id order."""
    return tuple(spec.name for spec in CODECS.values() if spec.available)
