"""Adversarial tests for the frame container: an attempt to break it.

Written from the format specification and from reading ``frame.py`` /
``codecs.py`` — not from the author's own tests. Each test tries to make the
container do something it promises not to: accept a header it should reject,
return bytes it should not, lose atomicity, or claim a bound it does not
enforce.

Three behaviours are *recorded* rather than demanded, because the written spec
does not legislate them; they are called out where they appear:

* ``level`` is advisory on read (a frame claiming a level the caller could not
  have written still decodes) — :func:`test_level_byte_is_informational_on_read`.
* trailing bytes after the body are invisible to the single-stream decoders —
  :func:`test_trailing_bytes_are_ignored_by_single_stream_codecs`.
* a payload that legitimately begins with ``b"IC"`` cannot be framed at all —
  :func:`test_pack_refuses_payload_starting_with_magic`.

One test is a genuine defect probe and is expected to fail against this
implementation — :func:`test_max_raw_len_does_not_bound_decoder_allocation`.
See its comment for the documented invariant it holds the module to.
"""

from __future__ import annotations

import gc
import gzip
import os
import random
import struct
import time
import tracemalloc
import zlib
from dataclasses import replace
from pathlib import Path

import bz2
import lzma
import pytest

from src.utils.compression.codecs import CODECS, available_codecs
from src.utils.compression.frame import (
    MAX_RAW_LEN,
    MAGIC,
    VERSION,
    AlreadyFramed,
    ChecksumMismatch,
    FrameError,
    NotAFrame,
    RawLengthExceeded,
    UnsupportedCodec,
    is_frame,
    pack,
    read_frame,
    unpack,
    write_frame,
)

AVAILABLE = available_codecs()
"""Names of the codecs that actually work on this machine, in header-id order."""

HONOURS_LEVEL = tuple(name for name in AVAILABLE if CODECS[name].honours_level)
"""Codecs whose non-zero level changes the output, per the table."""

PAYLOAD = b"the quick brown fox jumps over the lazy dog. " * 40
"""A payload with enough entropy and repetition to be worth compressing."""

CODE_BY_NAME = {
    "none": 0,
    "zlib": 1,
    "gzip": 2,
    "bz2": 3,
    "lzma": 4,
    "zstd": 5,
    "brotli": 6,
    "lz4": 7,
}
"""Header ids from the spec, restated here so a renumbering breaks this file."""

HEADER_SIZE = 13
"""Bytes of header, from the spec — not read from the implementation."""


def header_fields(blob: bytes) -> tuple:
    """Parse ``blob``'s first 13 bytes by hand, with the spec's layout."""
    return struct.unpack("<2sBBBII", blob[:HEADER_SIZE])


def with_bytes(blob: bytes, offset: int, replacement: bytes) -> bytes:
    """Return ``blob`` with ``replacement`` written at ``offset``."""
    out = bytearray(blob)
    out[offset : offset + len(replacement)] = replacement
    return bytes(out)


def field_bytes(value: int, width: int) -> bytes:
    """Little-endian encoding of ``value``, for hand-built headers."""
    return value.to_bytes(width, "little")


# --------------------------------------------------------------------------- #
# Header layout: the spec's 13 bytes, at the spec's offsets, little-endian.
# --------------------------------------------------------------------------- #


def test_header_is_thirteen_bytes_with_no_padding() -> None:
    for codec in AVAILABLE:
        frame = pack(PAYLOAD, codec)
        assert len(frame) > HEADER_SIZE
        assert struct.calcsize("<2sBBBII") == HEADER_SIZE


def test_header_field_offsets_and_encoding_are_as_specified() -> None:
    payload = b"header layout probe"
    frame = pack(payload, "zlib", level=3)
    crc = zlib.crc32(payload)

    # Slice-by-slice, so a field-order or endianness change fails here rather
    # than in a decoder.
    assert frame[0:2] == b"IC"
    assert frame[2:3] == bytes([VERSION]) == b"\x01"
    assert frame[3:4] == b"\x01"  # zlib id
    assert frame[4:5] == b"\x03"  # level, stored verbatim
    assert frame[5:9] == len(payload).to_bytes(4, "little")
    assert frame[9:13] == crc.to_bytes(4, "little")

    magic, version, codec_id, level, raw_len, crc_field = header_fields(frame)
    assert (magic, version, codec_id, level) == (b"IC", 1, 1, 3)
    assert raw_len == len(payload)
    assert crc_field == crc


@pytest.mark.parametrize("codec", AVAILABLE)
def test_header_codec_byte_matches_the_table_not_the_body(codec: str) -> None:
    frame = pack(PAYLOAD, codec)
    _, _, codec_id, level, raw_len, crc = header_fields(frame)
    assert codec_id == CODE_BY_NAME[codec]
    assert level == 0
    assert raw_len == len(PAYLOAD)
    assert crc == zlib.crc32(PAYLOAD)


def test_header_is_identical_across_codecs_except_id_and_body() -> None:
    zlib_frame = pack(PAYLOAD, "zlib")
    lzma_frame = pack(PAYLOAD, "lzma")
    assert zlib_frame[0:3] == lzma_frame[0:3]  # magic + version
    assert zlib_frame[4:13] == lzma_frame[4:13]  # level + raw_len + crc
    assert zlib_frame[3:4] != lzma_frame[3:4]  # codec id
    assert zlib_frame[HEADER_SIZE:] != lzma_frame[HEADER_SIZE:]


# --------------------------------------------------------------------------- #
# The CRC is over the raw payload, not the frame.
# --------------------------------------------------------------------------- #


def test_crc_is_over_the_raw_payload_not_the_frame() -> None:
    zlib_frame = pack(PAYLOAD, "zlib")
    lzma_frame = pack(PAYLOAD, "lzma")
    zlib_crc = header_fields(zlib_frame)[5]
    lzma_crc = header_fields(lzma_frame)[5]

    assert zlib_crc == lzma_crc == zlib.crc32(PAYLOAD)
    # If the checksum were over the frame, differing bodies would give differing
    # checksums. They do not, and neither checksum is the CRC of either body.
    assert zlib_frame[HEADER_SIZE:] != lzma_frame[HEADER_SIZE:]
    assert zlib_crc != zlib.crc32(zlib_frame)
    assert zlib_crc != zlib.crc32(lzma_frame)


def test_crc_survives_a_different_level_and_the_frames_still_read_back() -> None:
    low = pack(PAYLOAD, "zlib", 1)
    high = pack(PAYLOAD, "zlib", 9)
    assert header_fields(low)[3] == 1
    assert header_fields(high)[3] == 9
    assert header_fields(low)[5] == header_fields(high)[5] == zlib.crc32(PAYLOAD)
    # The repacked-at-a-different-level frame is still valid: that is the whole
    # point of checksumming the payload.
    assert unpack(low) == unpack(high) == PAYLOAD


def _payload_with_high_crc_bit() -> bytes:
    """A short payload whose CRC-32 has bit 31 set.

    The header field is unsigned; a signed struct code would round-trip this
    payload wrongly or fail to compare equal.
    """
    for index in range(10_000):
        candidate = f"high-bit-{index}".encode()
        if zlib.crc32(candidate) >= 0x8000_0000:
            return candidate
    raise AssertionError("no high-bit CRC payload found")  # pragma: no cover


@pytest.mark.parametrize("codec", AVAILABLE)
def test_unsigned_crc_field_round_trips(codec: str) -> None:
    payload = _payload_with_high_crc_bit()
    crc = zlib.crc32(payload)
    assert crc >= 0x8000_0000
    frame = pack(payload, codec)
    assert header_fields(frame)[5] == crc
    assert frame[9:13] == crc.to_bytes(4, "little")
    assert unpack(frame) == payload


# --------------------------------------------------------------------------- #
# pack's refusals.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("payload", [b"IC", b"IC\x00", b"ICICIC", MAGIC + b"junk"])
def test_pack_refuses_payload_starting_with_magic(payload: bytes) -> None:
    """A payload that legitimately starts with ``b"IC"`` is refused.

    LIMITATION (spec-mandated, recorded deliberately): the container has no
    escape hatch, so *any* real artefact whose first two bytes are 0x49 0x43 —
    a pickled object, a custom binary header, a prefix-colliding format — can
    never be framed as-is. The caller has to alter its bytes before packing.
    That is a hard limitation of a 2-byte magic with no escape sequence, not a
    bug in ``pack``; this test records it so it is not discovered in production.
    """
    with pytest.raises(AlreadyFramed) as info:
        pack(payload, "zlib")
    assert type(info.value) is AlreadyFramed


def test_pack_only_looks_at_the_first_two_bytes() -> None:
    payload = b"xICx" + b"y" * 50
    assert unpack(pack(payload, "zlib")) == payload


@pytest.mark.parametrize("level", [-1, 256, 999, -255])
def test_pack_refuses_a_level_that_does_not_fit_one_byte(level: int) -> None:
    with pytest.raises(ValueError):
        pack(PAYLOAD, "zlib", level=level)


@pytest.mark.parametrize(("codec", "level"), [("zlib", 255), ("lzma", 10), ("bz2", 10), ("gzip", 10)])
def test_pack_refuses_a_level_the_backend_cannot_honour(codec: str, level: int) -> None:
    """Inside the byte range but outside the codec's: still refused, not clamped.

    A frame must never record a level that was not used.
    """
    with pytest.raises(ValueError):
        pack(PAYLOAD, codec, level=level)


def test_pack_raw_len_cap_boundary() -> None:
    assert unpack(pack(b"x" * 10, "none", max_raw_len=10)) == b"x" * 10
    with pytest.raises(RawLengthExceeded):
        pack(b"x" * 11, "none", max_raw_len=10)
    # Empty payload against a zero cap: 0 > 0 is false, so it is allowed.
    assert unpack(pack(b"", "none", max_raw_len=0)) == b""


# --------------------------------------------------------------------------- #
# unpack's structural refusals.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("length", range(0, HEADER_SIZE))
def test_every_prefix_shorter_than_the_header_is_not_a_frame(length: int) -> None:
    frame = pack(PAYLOAD, "none")
    with pytest.raises(NotAFrame) as info:
        unpack(frame[:length])
    assert type(info.value) is NotAFrame


@pytest.mark.parametrize(
    ("offset", "replacement"),
    [
        (0, b"X"),
        (1, b"Z"),
        (0, b"ic"),
        (0, b"\x00\x00"),
        (0, b"ICI"),
    ],
)
def test_bad_magic_is_not_a_frame(offset: int, replacement: bytes) -> None:
    frame = with_bytes(pack(PAYLOAD, "none"), offset, replacement)
    with pytest.raises(NotAFrame) as info:
        unpack(frame)
    assert type(info.value) is NotAFrame


@pytest.mark.parametrize("version", [0, 2, 3, 255])
def test_unknown_version_is_not_a_frame(version: int) -> None:
    frame = with_bytes(pack(PAYLOAD, "none"), 2, bytes([version]))
    with pytest.raises(NotAFrame) as info:
        unpack(frame)
    assert type(info.value) is NotAFrame


def test_version_is_checked_before_the_codec_id() -> None:
    """A frame that is both the wrong version and an unknown codec reports the version."""
    blob = with_bytes(with_bytes(pack(PAYLOAD, "none"), 2, b"\x09"), 3, b"\x63")
    with pytest.raises(NotAFrame):
        unpack(blob)


@pytest.mark.parametrize("codec_id", [8, 9, 42, 200, 255])
def test_unknown_codec_id_raises_unsupported_codec(codec_id: int) -> None:
    frame = with_bytes(pack(PAYLOAD, "none"), 3, bytes([codec_id]))
    with pytest.raises(UnsupportedCodec) as info:
        unpack(frame)
    assert type(info.value) is UnsupportedCodec


def test_unknown_codec_is_checked_before_the_length_claim() -> None:
    """Documented order: codec before length, so the message names the real problem."""
    blob = with_bytes(with_bytes(pack(PAYLOAD, "none"), 3, b"\x63"), 5, field_bytes(2**32 - 1, 4))
    with pytest.raises(UnsupportedCodec):
        unpack(blob, max_raw_len=1024)


def test_unavailable_codec_in_a_header_raises_unsupported(monkeypatch) -> None:
    """A frame written on a build with brotli, read on one without it.

    All codecs are available on this machine, so the ``available`` branch is
    otherwise dead code here; mark one unavailable and make sure the reader
    reports it instead of leaking a decoder error.
    """
    import src.utils.compression.frame as frame_module

    spec = CODECS["brotli"]
    monkeypatch.setitem(
        frame_module.CODECS_BY_ID,
        spec.id,
        replace(spec, available=False, detail="simulated: pyarrow built without brotli"),
    )
    with pytest.raises(UnsupportedCodec) as info:
        unpack(pack(PAYLOAD, "brotli"))
    assert "brotli" in str(info.value)


@pytest.mark.parametrize("target_id", [0, 2, 3, 4, 5, 6, 7])
def test_flipping_the_codec_id_never_decodes_to_the_payload(target_id: int) -> None:
    """A zlib frame relabelled as another available codec must not read back."""
    frame = with_bytes(pack(PAYLOAD, "zlib"), 3, bytes([target_id]))
    with pytest.raises(FrameError):
        unpack(frame)


def test_header_only_frame_claiming_an_empty_zlib_payload_is_rejected() -> None:
    """13 bytes, valid header, no body: nothing to decompress, so not a frame."""
    header = struct.pack("<2sBBBII", MAGIC, VERSION, 1, 0, 0, 0)
    with pytest.raises(FrameError) as info:
        unpack(header)
    assert type(info.value) is FrameError


def test_a_hand_built_frame_is_accepted() -> None:
    """unpack must read the format, not just the bytes pack happens to emit."""
    payload = b"hello"
    blob = struct.pack("<2sBBBII", MAGIC, VERSION, 0, 0, len(payload), zlib.crc32(payload)) + payload
    assert unpack(blob) == payload


# --------------------------------------------------------------------------- #
# raw_len: length mismatch vs. the caller's cap.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("codec", ["none", "zlib", "gzip", "bz2", "lzma", "zstd"])
@pytest.mark.parametrize("delta", [-1, +1])
def test_raw_len_that_disagrees_with_the_decoded_length_is_a_frame_error(
    codec: str, delta: int
) -> None:
    frame = pack(PAYLOAD, codec)
    claimed = len(PAYLOAD) + delta
    blob = with_bytes(frame, 5, field_bytes(claimed, 4))
    with pytest.raises(FrameError) as info:
        unpack(blob)
    # These decoders report their true output length, so the length comparison
    # is what fires. brotli and lz4 are excluded: see the dedicated test below.
    assert type(info.value) is FrameError


@pytest.mark.parametrize("codec", ["brotli", "lz4"])
def test_brotli_and_lz4_pad_an_oversized_length_claim_then_the_crc_catches_it(
    codec: str,
) -> None:
    """Recorded: these two pyarrow decoders satisfy a too-large length literally.

    Asked for one byte more than the stream holds, they return the true payload
    plus one leftover byte from their own buffer instead of raising, so the
    decoded length equals the header's claim and the length check cannot fire.
    Still safe — the CRC rejects the result before it reaches the caller — but it
    means the length comparison is not the guard for these two codecs, and a
    caller must not read "length matched" as "the bytes are the payload".
    """
    frame = pack(PAYLOAD, codec)
    oversized = with_bytes(frame, 5, field_bytes(len(PAYLOAD) + 1, 4))
    with pytest.raises(ChecksumMismatch) as info:
        unpack(oversized)
    assert type(info.value) is ChecksumMismatch

    # Undersized is rejected by the decoder itself, wrapped as a plain FrameError.
    undersized = with_bytes(frame, 5, field_bytes(len(PAYLOAD) - 1, 4))
    with pytest.raises(FrameError) as info:
        unpack(undersized)
    assert type(info.value) is FrameError


def test_raw_len_disagreement_is_reported_before_the_checksum() -> None:
    """Both raw_len and crc wrong: the length is the honest complaint."""
    frame = pack(PAYLOAD, "none")
    blob = with_bytes(with_bytes(frame, 5, field_bytes(len(PAYLOAD) + 1, 4)), 9, field_bytes(0xDEADBEEF, 4))
    with pytest.raises(FrameError) as info:
        unpack(blob)
    assert type(info.value) is FrameError


def test_raw_len_check_is_strictly_greater_than_the_cap() -> None:
    cap = 10
    # Exactly at the cap: allowed past the length gate, then caught by the
    # decoded-length check (the body is empty).
    at_cap = struct.pack("<2sBBBII", MAGIC, VERSION, 0, 0, cap, 0)
    with pytest.raises(FrameError) as info:
        unpack(at_cap, max_raw_len=cap)
    assert type(info.value) is FrameError

    over = struct.pack("<2sBBBII", MAGIC, VERSION, 0, 0, cap + 1, 0)
    with pytest.raises(RawLengthExceeded) as info:
        unpack(over, max_raw_len=cap)
    assert type(info.value) is RawLengthExceeded


def test_a_4gib_length_claim_is_refused_without_allocating() -> None:
    """A crafted header claiming 2**32-1 must fail instantly and cheaply."""
    blob = struct.pack("<2sBBBII", MAGIC, VERSION, 0, 0, 2**32 - 1, 0) + b"x"
    gc.collect()
    tracemalloc.start()
    started = time.monotonic()
    try:
        with pytest.raises(RawLengthExceeded) as info:
            unpack(blob, max_raw_len=1024)
        elapsed = time.monotonic() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert type(info.value) is RawLengthExceeded
    assert elapsed < 1.0, f"refusing a 4 GiB claim took {elapsed:.3f}s"
    assert peak < 2 * 1024 * 1024, f"refusing a 4 GiB claim allocated {peak:,} bytes"


# --------------------------------------------------------------------------- #
# The checksum.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("codec", AVAILABLE)
@pytest.mark.parametrize("corruption", [0b1, 0xFFFF, 0x8000_0000])
def test_crc_byte_flip_is_a_checksum_mismatch(codec: str, corruption: int) -> None:
    frame = pack(PAYLOAD, codec)
    crc = header_fields(frame)[5]
    blob = with_bytes(frame, 9, field_bytes(crc ^ corruption, 4))
    with pytest.raises(ChecksumMismatch) as info:
        unpack(blob)
    assert type(info.value) is ChecksumMismatch


@pytest.mark.parametrize("position", [0, 31, 63, -1])
def test_none_codec_payload_corruption_is_a_checksum_mismatch(position: int) -> None:
    """The only codec where a payload change survives decoding: the honest CRC test."""
    payload = bytes(range(64))
    frame = pack(payload, "none")
    body_offset = HEADER_SIZE + (position % len(payload))
    flipped = frame[body_offset] ^ 0xFF
    blob = with_bytes(frame, body_offset, bytes([flipped]))
    assert len(blob) == len(frame)
    with pytest.raises(ChecksumMismatch) as info:
        unpack(blob)
    assert type(info.value) is ChecksumMismatch


def test_crc_that_is_zero_for_a_non_empty_payload_is_a_mismatch() -> None:
    frame = pack(b"not empty", "none")
    blob = with_bytes(frame, 9, b"\x00\x00\x00\x00")
    with pytest.raises(ChecksumMismatch):
        unpack(blob)


# --------------------------------------------------------------------------- #
# Truncation.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("codec", AVAILABLE)
def test_truncating_one_body_byte_is_a_frame_error(codec: str) -> None:
    frame = pack(PAYLOAD, codec)
    assert len(frame) > HEADER_SIZE + 1
    with pytest.raises(FrameError) as info:
        unpack(frame[:-1])
    assert type(info.value) is FrameError


@pytest.mark.parametrize("codec", AVAILABLE)
def test_truncating_the_body_in_half_is_a_frame_error(codec: str) -> None:
    frame = pack(PAYLOAD, codec)
    body = frame[HEADER_SIZE:]
    keep = HEADER_SIZE + len(body) // 2
    assert keep >= HEADER_SIZE
    with pytest.raises(FrameError) as info:
        unpack(frame[:keep])
    assert type(info.value) is FrameError


def test_truncation_to_the_header_alone_is_rejected_for_a_non_empty_payload() -> None:
    frame = pack(PAYLOAD, "none")
    with pytest.raises(FrameError):
        unpack(frame[:HEADER_SIZE])


# --------------------------------------------------------------------------- #
# Round trips: empty, one byte, 4 MiB random.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("codec", AVAILABLE)
def test_empty_payload_round_trips(codec: str) -> None:
    frame = pack(b"", codec)
    assert header_fields(frame)[4] == 0
    assert unpack(frame) == b""
    if codec == "none":
        assert len(frame) == HEADER_SIZE
    else:
        assert len(frame) > HEADER_SIZE


@pytest.mark.parametrize("codec", AVAILABLE)
def test_single_byte_payload_round_trips(codec: str) -> None:
    for payload in (b"\x00", b"\xff", b"I", b"C"):
        frame = pack(payload, codec)
        assert header_fields(frame)[4] == 1
        assert unpack(frame) == payload


@pytest.mark.parametrize("codec", AVAILABLE)
def test_four_megabytes_of_random_bytes_round_trip(codec: str) -> None:
    payload = random.Random(0).randbytes(4 * 1024 * 1024)
    frame = pack(payload, codec)
    assert header_fields(frame)[4] == len(payload)
    assert header_fields(frame)[5] == zlib.crc32(payload)
    assert unpack(frame) == payload


def test_none_codec_stores_the_payload_without_padding() -> None:
    frame = pack(PAYLOAD, "none")
    assert len(frame) == HEADER_SIZE + len(PAYLOAD)
    assert frame[HEADER_SIZE:] == PAYLOAD


# --------------------------------------------------------------------------- #
# Level, determinism, and the gzip clock.
# --------------------------------------------------------------------------- #


def test_level_byte_is_informational_on_read() -> None:
    """Recorded: a frame may claim a level pack would have refused.

    ``pack`` rejects level 255 for zlib (outside 1-9), but ``unpack`` never
    looks at the level byte, so a frame edited to claim 255 still decodes. That
    is consistent with the spec (the byte records what the caller asked for),
    and it means the level byte must never be trusted as evidence of anything.
    """
    frame = with_bytes(pack(PAYLOAD, "zlib", 3), 4, b"\xff")
    assert header_fields(frame)[3] == 255
    assert unpack(frame) == PAYLOAD


@pytest.mark.parametrize("codec", HONOURS_LEVEL)
def test_packing_twice_is_byte_identical(codec: str) -> None:
    assert pack(PAYLOAD, codec) == pack(PAYLOAD, codec)
    assert pack(PAYLOAD, codec, 1) == pack(PAYLOAD, codec, 1)


@pytest.mark.parametrize("codec", HONOURS_LEVEL)
def test_packing_twice_is_byte_identical_after_a_delay(codec: str) -> None:
    """Catches a clock leaking into the output (gzip's mtime is the usual one)."""
    first = pack(PAYLOAD, codec)
    time.sleep(0.05)
    assert pack(PAYLOAD, codec) == first


def test_gzip_frame_records_a_zero_mtime() -> None:
    """gzip's header carries a 4-byte mtime at body offset 4; it must be zero."""
    frame = pack(PAYLOAD, "gzip")
    body = frame[HEADER_SIZE:]
    assert body[0:2] == b"\x1f\x8b"
    assert body[4:8] == b"\x00\x00\x00\x00"


# --------------------------------------------------------------------------- #
# is_frame is a cheap test, not a validation.
# --------------------------------------------------------------------------- #


def test_is_frame_is_false_for_short_or_arbitrary_bytes() -> None:
    assert is_frame(b"") is False
    assert is_frame(b"IC") is False
    assert is_frame(b"IC" + b"\x00" * 10) is False  # 12 bytes: one short
    assert is_frame(b'{"type": "FeatureCollection", "features": []}') is False
    assert is_frame(b"\x00" * 4096) is False
    assert is_frame(os.urandom(64)) is False


def test_is_frame_is_true_for_a_real_frame() -> None:
    for codec in AVAILABLE:
        assert is_frame(pack(PAYLOAD, codec)) is True


def test_is_frame_checks_magic_only_not_the_header() -> None:
    """Documented: is_frame is the cheap 'how do I read this' test."""
    blob = with_bytes(pack(b"x", "none"), 3, b"\x63")  # unknown codec id
    assert is_frame(blob) is True
    with pytest.raises(UnsupportedCodec):
        unpack(blob)


def test_read_frame_refuses_a_file_that_is_not_a_frame(tmp_path) -> None:
    path = tmp_path / "readme.bin"
    path.write_bytes(b"plain text, not a frame")
    with pytest.raises(NotAFrame):
        read_frame(path)


# --------------------------------------------------------------------------- #
# write_frame: atomicity and no stray temporary files.
# --------------------------------------------------------------------------- #


def test_write_frame_leaves_only_the_destination(tmp_path) -> None:
    destination = tmp_path / "artifact.bin"
    returned = write_frame(destination, PAYLOAD, "zstd")

    assert returned == destination
    assert isinstance(returned, Path)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["artifact.bin"]
    assert read_frame(destination) == PAYLOAD


def test_write_frame_replaces_an_existing_file_without_a_stray_tmp(tmp_path) -> None:
    destination = tmp_path / "artifact.bin"
    destination.write_bytes(b"older content that must be replaced")

    write_frame(destination, b"new payload", "lzma")

    assert read_frame(destination) == b"new payload"
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["artifact.bin"]


@pytest.mark.parametrize("codec", AVAILABLE)
def test_write_frame_round_trips_every_codec(tmp_path, codec: str) -> None:
    destination = tmp_path / f"artifact-{codec}.bin"
    write_frame(destination, PAYLOAD, codec)
    assert read_frame(destination) == PAYLOAD
    assert [entry.name for entry in tmp_path.iterdir()] == [destination.name]


def test_write_frame_refusal_leaves_the_directory_untouched(tmp_path) -> None:
    destination = tmp_path / "artifact.bin"
    with pytest.raises(AlreadyFramed):
        write_frame(destination, b"IC already framed", "zlib")
    assert list(tmp_path.iterdir()) == []
    assert not destination.exists()


def test_write_frame_with_an_invalid_level_leaves_no_file(tmp_path) -> None:
    destination = tmp_path / "artifact.bin"
    with pytest.raises(ValueError):
        write_frame(destination, PAYLOAD, "zlib", level=300)
    assert list(tmp_path.iterdir()) == []


def test_write_frame_does_not_create_the_parent_directory(tmp_path) -> None:
    destination = tmp_path / "missing" / "artifact.bin"
    with pytest.raises(OSError):
        write_frame(destination, PAYLOAD, "none")
    assert not destination.exists()
    assert not destination.parent.exists()


def test_write_frame_overwrite_is_a_whole_frame(tmp_path) -> None:
    """The replacement is either the old file or a complete frame, never a splice."""
    destination = tmp_path / "artifact.bin"
    destination.write_bytes(pack(b"first payload that is quite long " * 100, "none"))
    write_frame(destination, b"second", "gzip")

    written = destination.read_bytes()
    assert is_frame(written)
    assert unpack(written) == b"second"
    assert len(written) == 13 + len(written[HEADER_SIZE:])


# --------------------------------------------------------------------------- #
# Recorded limitation: trailing bytes.
# --------------------------------------------------------------------------- #


def test_trailing_bytes_are_ignored_by_single_stream_codecs() -> None:
    """Recorded limitation: appended bytes are invisible to half the decoders.

    ``unpack`` slices the body and hands it to the codec, which for zlib, bz2,
    lzma and brotli stops at the end of the first stream and ignores whatever
    follows. The CRC covers the raw payload only, so it cannot see the tail
    either: ``unpack(frame + junk)`` returns the payload and the junk vanishes.
    Nothing in the spec requires rejecting trailing bytes, so this pins today's
    behaviour rather than failing — but it means a frame is not canonical and
    "the file contains exactly one frame" cannot be established by unpacking.
    """
    accepted = set()
    rejected = set()
    for codec in AVAILABLE:
        frame = pack(PAYLOAD, codec)
        try:
            assert unpack(frame + b"JUNKJUNKJUNK") == PAYLOAD
            accepted.add(codec)
        except FrameError:
            rejected.add(codec)

    assert accepted == {"zlib", "bz2", "lzma", "brotli"}
    assert rejected == {"none", "gzip", "zstd", "lz4"}


# --------------------------------------------------------------------------- #
# DEFECT PROBE: the raw_len cap does not bound the decoder.
# --------------------------------------------------------------------------- #


def _decompression_bomb_body(codec: str, size: int) -> bytes:
    """A body that expands to ``size`` bytes, cheaply and compressible."""
    raw = b"\x00" * size
    if codec == "zlib":
        return zlib.compress(raw, 1)
    if codec == "gzip":
        return gzip.compress(raw, 1, mtime=0)
    if codec == "bz2":
        return bz2.compress(raw, 1)
    if codec == "lzma":
        return lzma.compress(raw, preset=0)
    raise AssertionError(codec)  # pragma: no cover


@pytest.mark.parametrize("codec", ["zlib", "gzip", "bz2", "lzma"])
def test_max_raw_len_does_not_bound_decoder_allocation(codec: str) -> None:
    """The module's own docstring claims raw_len bounds the decoder's allocation.

    ``frame.py`` says: "``raw_len`` bounds the decoder *before* it allocates
    anything, which is what makes MAX_RAW_LEN a real defence against a crafted
    header claiming four gigabytes", and ``docs/compression.md`` lists "refuse a
    ``raw_len`` beyond a configured cap (decompression bomb)" as non-negotiable.
    The header check does run before decoding, but it bounds only the *claim*:
    ``_zlib_unpack``, ``_gzip_unpack``,
    ``_bz2_unpack`` and ``_lzma_unpack`` ignore ``raw_len`` completely and call
    a whole-stream decompressor. A frame claiming 100 bytes whose body expands
    to 16 MiB is fully decoded (16 MiB allocated) and only then rejected by the
    length comparison. So the cap adds a header check, not a memory bound, for
    every expanding stdlib codec; only the pyarrow codecs (which are handed
    ``decompressed_size``) fail before materialising the output.

    Impact scales with the ratio, not the file: this body is 16 MiB of zeros in
    ~2.5 KB (lzma) and is fully materialised. At the module's default 512 MiB
    cap, a ~100 KB lzma body already forces several hundred megabytes of
    allocation, and nothing bounds it above that.

    Expected to FAIL against this implementation. The failure is the finding.
    """
    bomb_size = 16 * 1024 * 1024
    body = _decompression_bomb_body(codec, bomb_size)
    assert len(body) < bomb_size // 100  # genuinely a bomb, not a stored blob
    # The header claims 100 bytes and its CRC matches those 100 bytes, so the
    # only thing standing between this frame and the allocator is max_raw_len.
    header = struct.pack("<2sBBBII", MAGIC, VERSION, CODE_BY_NAME[codec], 0, 100, zlib.crc32(b"\x00" * 100))

    gc.collect()
    tracemalloc.start()
    started = time.monotonic()
    try:
        with pytest.raises(FrameError):
            unpack(header + body, max_raw_len=1024)
        elapsed = time.monotonic() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 4 * 1024 * 1024, (
        f"{codec}: unpack allocated {peak / 2**20:.1f} MiB while max_raw_len was "
        f"1 KiB and the claimed length was 100 bytes ({elapsed:.3f}s); the cap is "
        f"checked against the header claim, not enforced during decoding"
    )
