"""A small self-describing container for compressed project artefacts.

Every artefact this project writes and reads back — cached GeoJSON, parquet
blobs, notebook outputs — is compressed with whichever codec is cheapest for
its role, and that choice changes over time. Without a header, the file on disk
does not say which codec produced it: ``lzma.decompress`` on a gzip file raises
something about a corrupt stream, and a reader who guesses wrong spends an
afternoon on the wrong question. Worse, a frame that is decompressed and packed
again grows silently with every pass.

So the format is fixed and tiny: a 13-byte header, then exactly one payload.

===========================  ====  ==========================================
field                        type  meaning
===========================  ====  ==========================================
magic ``b"IC"``              2s    refuses a file that is not a frame
version                       B    ``1``; any other value is unreadable, by design
codec id                      B    index into :data:`CODECS_BY_ID`
level                         B    the level requested, 0 meaning the default
raw length                    I    payload length before compression
crc32                         I    IEEE CRC-32 of the *raw* payload
===========================  ====  ==========================================

**Why CRC-32 over the raw payload, and not over the file.** The compressed
bytes are a function of the codec *and* the level, so a checksum over them
would fail the moment a file is repacked at a different level — exactly the
rebuild this project does. Over the raw payload it answers the question that
matters ("did I get my bytes back?") and stays valid across recompression.
CRC-32 is not a cryptographic MAC: it catches corruption, not tampering.

**Why the length is stored twice.** ``raw_len`` bounds the decoder *before* it
allocates anything, which is what makes :data:`MAX_RAW_LEN` a real defence
against a crafted header claiming four gigabytes; the CRC then confirms the
bytes that came back are the ones that went in. Decoding first and comparing
lengths afterwards would already have allocated the memory.

**Why :class:`AlreadyFramed`.** Compressing an already-compressed frame is the
quiet failure mode: nothing errors, the file is a few bytes bigger, and reading
it back yields the inner frame's bytes rather than the artefact. Refusing at
``pack`` time costs one two-byte comparison and turns a data bug into a stack
trace.

Header layout is :data:`_HEADER`, little-endian, with no padding: 13 bytes.
"""

from __future__ import annotations

import os
import struct
import tempfile
import zlib
from pathlib import Path

from src.utils.compression.codecs import CODECS_BY_ID, get_codec

MAGIC = b"IC"
"""First two bytes of every frame. A payload starting with it is refused."""

VERSION = 1
"""Format version. A frame carrying another version is not guessed at."""

MAX_RAW_LEN = 512 * 1024 * 1024
"""512 MiB. The ceiling the header's length field is checked against."""

_HEADER = struct.Struct("<2sBBBII")
"""``magic, version, codec, level, raw_len, crc32`` — 13 bytes, no padding."""


class FrameError(Exception):
    """Base class for everything this module raises about frame bytes."""


class NotAFrame(FrameError):
    """The bytes are not a frame: bad magic, unknown version, or too short.

    A file shorter than the header cannot be a frame at all, so it is reported
    here rather than as a truncation of something that never existed.
    """


class UnsupportedCodec(FrameError):
    """The codec is unknown or not usable on this machine.

    Raised for a name (from :func:`get_codec`) and for a header id (from
    :func:`unpack`) alike, so a file written elsewhere on a build without, say,
    brotli fails with one message instead of an ``ImportError`` from a decoder.
    """


class RawLengthExceeded(FrameError):
    """The header claims a payload larger than the caller allows.

    Checked before decoding, so a crafted or corrupt header cannot make this
    module allocate the claimed size.
    """


class ChecksumMismatch(FrameError):
    """The payload decoded, but not to the bytes the header describes."""


class AlreadyFramed(FrameError):
    """The payload already starts with :data:`MAGIC`; packing it again would nest frames."""


def pack(
    payload: bytes,
    codec: str = "zstd",
    level: int = 0,
    *,
    max_raw_len: int = MAX_RAW_LEN,
) -> bytes:
    """Compress ``payload`` into a frame with ``codec``.

    ``level`` is the requested compression level, stored verbatim in the
    header; ``0`` means the codec's own default. A codec that ignores levels
    (all the pyarrow ones) still records what was asked, so a file says what
    the caller intended and :attr:`CodecSpec.honours_level` says whether it
    happened. A negative or >255 level is refused rather than truncated: the
    header has one byte for it.

    Refuses a payload that already begins with :data:`MAGIC`
    (:class:`AlreadyFramed`) — see the module docstring.
    """
    if payload.startswith(MAGIC):
        raise AlreadyFramed(
            "payload already starts with the frame magic b'IC'; unpack it before packing again"
        )
    if len(payload) > max_raw_len:
        raise RawLengthExceeded(
            f"payload is {len(payload):,} bytes, over the {max_raw_len:,}-byte limit"
        )
    if not 0 <= level <= 255:
        raise ValueError(f"level must fit one byte (0-255), not {level}")

    spec = get_codec(codec)
    body = spec.pack(payload, level)
    header = _HEADER.pack(MAGIC, VERSION, spec.id, level, len(payload), zlib.crc32(payload))
    return header + body


def unpack(blob: bytes, *, max_raw_len: int = MAX_RAW_LEN) -> bytes:
    """Verify a frame and return its raw payload.

    Checks run cheapest-first and in the order that keeps the messages honest:
    the header must parse (:class:`NotAFrame`), the codec must exist here
    (:class:`UnsupportedCodec`), the claimed length must be allowed
    (:class:`RawLengthExceeded`), the payload must decode and decode to that
    length (:class:`FrameError`), and only then must its CRC match
    (:class:`ChecksumMismatch`).
    """
    if len(blob) < _HEADER.size:
        raise NotAFrame(
            f"{len(blob)} bytes is shorter than the {_HEADER.size}-byte frame header"
        )
    magic, version, codec_id, _level, raw_len, crc = _HEADER.unpack_from(blob, 0)
    if magic != MAGIC:
        raise NotAFrame(f"magic is {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise NotAFrame(f"frame version {version} is not supported (this build reads {VERSION})")

    spec = CODECS_BY_ID.get(codec_id)
    if spec is None:
        raise UnsupportedCodec(
            f"unknown codec id {codec_id}; known ids: {', '.join(str(i) for i in sorted(CODECS_BY_ID))}"
        )
    if not spec.available:
        raise UnsupportedCodec(f"codec {spec.name!r} is unavailable: {spec.detail}")

    if raw_len > max_raw_len:
        raise RawLengthExceeded(
            f"frame claims {raw_len:,} raw bytes, over the {max_raw_len:,}-byte limit"
        )

    try:
        payload = spec.unpack(blob[_HEADER.size :], raw_len)
    except Exception as error:  # noqa: BLE001 - a decoder's error is this module's FrameError
        raise FrameError(
            f"{spec.name} payload did not decode: {type(error).__name__}: {error}"
        ) from error

    if len(payload) != raw_len:
        raise FrameError(
            f"decoded {len(payload):,} bytes but the header claims {raw_len:,}"
        )
    if zlib.crc32(payload) != crc:
        raise ChecksumMismatch(
            f"crc32 {zlib.crc32(payload):#010x} does not match the header's {crc:#010x}"
        )
    return payload


def is_frame(blob: bytes) -> bool:
    """Whether ``blob`` starts like a frame.

    Only the magic and the minimum length are checked: this is the cheap test
    used to decide how to read a file, not a validation. :func:`unpack` is what
    refuses a frame that cannot be decoded.
    """
    return len(blob) >= _HEADER.size and blob.startswith(MAGIC)


def read_frame(path: str | Path) -> bytes:
    """Read ``path`` and return its verified payload.

    A file that is not a frame raises :class:`NotAFrame` rather than being
    returned as-is, so a reader can treat "this is framed" and "this decodes"
    as one decision.
    """
    return unpack(Path(path).read_bytes())


def write_frame(
    path: str | Path,
    payload: bytes,
    codec: str = "zstd",
    level: int = 0,
) -> Path:
    """Frame ``payload`` and write it to ``path`` atomically.

    The bytes go to a temporary file in the destination's own directory and are
    moved into place with :func:`os.replace`, so the destination is either the
    old file or the complete new one — never a half-written frame next to a
    reader, even if this process dies mid-write. The temporary file has to
    share the directory: a rename across filesystems is a copy, and not atomic.

    Returns the path written. The parent directory is not created for you.
    """
    destination = Path(path)
    frame = pack(payload, codec, level)

    handle, temporary = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(frame)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return destination
