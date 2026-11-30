"""The frame container: every codec round-trips, and every corruption is named.

The interesting half of this module is the failure paths. A frame that unpacks
is easy; the bugs live in a header one byte too short, a length field that
disagrees with the payload, and a codec that is not installed on the machine
that writes the file. Each of those has its own exception so a caller can say
what went wrong, so each gets a test that asserts the exception *and* the
mechanism — the header is rebuilt here from the documented layout rather than
imported, so a field moved in the implementation cannot pass by moving the test
with it.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import replace

import numpy as np
import pytest

from src.utils.compression import (
    CODECS,
    CODECS_BY_ID,
    MAGIC,
    MAX_RAW_LEN,
    VERSION,
    AlreadyFramed,
    ChecksumMismatch,
    FrameError,
    NotAFrame,
    RawLengthExceeded,
    UnsupportedCodec,
    available_codecs,
    get_codec,
    is_frame,
    pack,
    read_frame,
    unpack,
    write_frame,
)
from src.utils.compression.policy import POLICY, choose

HEADER = struct.Struct("<2sBBBII")
"""``magic, version, codec, level, raw_len, crc32`` — the format, as documented."""

HEADER_SIZE = 13
"""What :data:`HEADER` must stay at: the frame is a header plus exactly one payload."""

AVAILABLE = available_codecs()
"""Every codec this machine can write, in header-id order."""

HONOURS_LEVEL = tuple(name for name in AVAILABLE if CODECS[name].honours_level)
"""The codecs for which the level byte is a promise rather than a note."""

MB = 1 << 20


@pytest.fixture(scope="session")
def payloads() -> dict[str, bytes]:
    """The three inputs every codec has to survive: nothing, repetition, noise.

    Random bytes are the case that catches a codec silently replacing its input
    (a buffer reused across calls, a size passed in rather than measured);
    repetition is the case that catches a wrong ``decompressed_size``.
    """
    noise = np.random.default_rng(320).integers(0, 256, MB, dtype=np.uint8)
    return {
        "empty": b"",
        "repetitive": (b"IND320-cold-frame-" * (MB // 19 + 1))[:MB],
        "random": noise.tobytes(),
    }


def flip_last_payload_byte(frame: bytes) -> bytes:
    """Copy ``frame`` with the final byte inverted: still parseable, no longer true."""
    corrupted = bytearray(frame)
    corrupted[-1] ^= 0xFF
    return bytes(corrupted)


def with_field(frame: bytes, offset: int, width: int, value: int) -> bytes:
    """Copy ``frame`` with one header field overwritten (``<I`` or one byte)."""
    patched = bytearray(frame)
    packed = struct.pack("<I", value) if width == 4 else bytes([value])
    patched[offset : offset + width] = packed
    return bytes(patched)


def test_header_is_thirteen_bytes() -> None:
    assert HEADER.size == HEADER_SIZE
    assert (MAGIC, VERSION) == (b"IC", 1)


@pytest.mark.parametrize("case", ["empty", "repetitive", "random"])
@pytest.mark.parametrize("codec", AVAILABLE)
def test_round_trip(codec: str, case: str, payloads: dict[str, bytes]) -> None:
    payload = payloads[case]
    frame = pack(payload, codec)

    magic, version, codec_id, _level, raw_len, crc = HEADER.unpack_from(frame)
    assert (magic, version, codec_id, raw_len) == (MAGIC, VERSION, CODECS[codec].id, len(payload))
    assert is_frame(frame)
    assert unpack(frame) == payload


@pytest.mark.parametrize("codec", ["zlib", "zstd"])
def test_crc_is_over_the_raw_payload(codec: str) -> None:
    payload = b"IND320 " * 500
    frame = pack(payload, codec)
    _magic, _version, _codec_id, _level, _raw_len, crc = HEADER.unpack_from(frame)

    assert crc == zlib.crc32(payload)
    # A checksum over the compressed bytes would change with the level; this one
    # must not, and must not equal the CRC of the body it was stored beside.
    assert crc != zlib.crc32(frame[HEADER_SIZE:])


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("codec", HONOURS_LEVEL)
def test_deterministic_when_the_level_is_honoured(
    codec: str, level: int, payloads: dict[str, bytes]
) -> None:
    payload = payloads["repetitive"]
    first = pack(payload, codec, level)
    second = pack(payload, codec, level)

    assert first == second
    assert HEADER.unpack_from(first)[3] == level
    assert unpack(first) == payload


@pytest.mark.parametrize("codec", ["zstd", "brotli", "lz4"])
def test_pyarrow_codecs_record_a_level_they_cannot_honour(codec: str) -> None:
    if codec not in AVAILABLE:
        pytest.skip(f"{codec} is unavailable on this machine")

    frame = pack(b"payload " * 100, codec, 19)
    assert HEADER.unpack_from(frame)[3] == 19
    assert CODECS[codec].honours_level is False


def test_corrupt_payload_byte_is_a_checksum_mismatch() -> None:
    # The stored codec keeps its payload verbatim, so this isolates the CRC from
    # any decoder behaviour: same length, different bytes.
    frame = pack(b"IND320" * 20, "none")
    with pytest.raises(ChecksumMismatch):
        unpack(flip_last_payload_byte(frame))


@pytest.mark.parametrize("codec", AVAILABLE)
def test_corrupt_payload_byte_never_returns_wrong_bytes(
    codec: str, payloads: dict[str, bytes]
) -> None:
    frame = pack(payloads["repetitive"], codec)
    # A compressed stream usually fails in the decoder; if it does not, the CRC
    # catches it. Either way the caller gets an error, never other bytes.
    with pytest.raises(FrameError):
        unpack(flip_last_payload_byte(frame))


@pytest.mark.parametrize(
    "blob",
    [
        b"",
        b"IC",
        MAGIC + bytes(3),
        MAGIC + bytes([VERSION, 1]) + bytes(4),
        b"XX" + bytes(11),
    ],
    ids=["empty", "magic-only", "five-bytes", "eight-bytes", "wrong-magic"],
)
def test_truncated_or_foreign_header_is_not_a_frame(blob: bytes) -> None:
    assert not is_frame(blob)
    with pytest.raises(NotAFrame):
        unpack(blob)


def test_truncated_header_of_a_real_frame_is_not_a_frame() -> None:
    frame = pack(b"payload", "zlib")
    with pytest.raises(NotAFrame):
        unpack(frame[: HEADER_SIZE - 1])


@pytest.mark.parametrize("codec", AVAILABLE)
def test_truncated_payload_raises_frame_error(codec: str, payloads: dict[str, bytes]) -> None:
    frame = pack(payloads["repetitive"], codec)
    with pytest.raises(FrameError):
        unpack(frame[:-4])


def test_lying_raw_len_beyond_the_default_limit() -> None:
    frame = with_field(pack(b"x" * 64, "zlib"), 5, 4, MAX_RAW_LEN + 1)
    with pytest.raises(RawLengthExceeded):
        unpack(frame)


def test_lying_raw_len_beyond_a_caller_limit() -> None:
    frame = with_field(pack(b"x" * 64, "none"), 5, 4, 65)
    with pytest.raises(RawLengthExceeded):
        unpack(frame, max_raw_len=64)


def test_pack_refuses_a_payload_over_the_limit() -> None:
    with pytest.raises(RawLengthExceeded):
        pack(b"x" * 8, "none", max_raw_len=4)


def test_unknown_codec_id_is_unsupported() -> None:
    frame = with_field(pack(b"payload", "zlib"), 3, 1, 200)
    with pytest.raises(UnsupportedCodec):
        unpack(frame)


def test_unknown_version_is_not_a_frame() -> None:
    frame = with_field(pack(b"payload", "zlib"), 2, 1, VERSION + 1)
    with pytest.raises(NotAFrame):
        unpack(frame)


@pytest.mark.parametrize("codec", ["none", "zstd"])
def test_payload_already_starting_with_magic_is_refused(codec: str) -> None:
    with pytest.raises(AlreadyFramed):
        pack(MAGIC + b"payload", codec)
    with pytest.raises(AlreadyFramed):
        pack(pack(b"payload", codec), codec)


def test_level_must_fit_the_header_byte() -> None:
    for level in (-1, 256):
        with pytest.raises(ValueError):
            pack(b"payload", "zlib", level)


def test_level_outside_a_codecs_range_is_refused_not_clamped() -> None:
    with pytest.raises(ValueError, match="zlib"):
        pack(b"payload" * 10, "zlib", 19)


@pytest.mark.parametrize("codec", AVAILABLE)
def test_write_frame_round_trips_and_leaves_no_temporary(
    codec: str, tmp_path, payloads: dict[str, bytes]
) -> None:
    target = tmp_path / "artefact.ic"
    written = write_frame(target, payloads["repetitive"], codec)

    assert written == target
    assert [entry.name for entry in tmp_path.iterdir()] == [target.name]
    assert read_frame(target) == payloads["repetitive"]
    assert read_frame(str(target)) == payloads["repetitive"]


def test_write_frame_replaces_an_existing_file(tmp_path) -> None:
    target = tmp_path / "artefact.ic"
    target.write_bytes(b"stale")
    write_frame(target, b"fresh", "none")
    assert read_frame(target) == b"fresh"


def test_read_frame_refuses_plain_bytes(tmp_path) -> None:
    path = tmp_path / "plain.bin"
    path.write_bytes(b"not a frame at all")
    with pytest.raises(NotAFrame):
        read_frame(path)


def test_unavailable_codec_is_reported_rather_than_crashing(monkeypatch) -> None:
    frame = pack(b"payload", "zstd")
    broken = replace(CODECS["zstd"], available=False, detail="probe failed: Boom")
    monkeypatch.setitem(CODECS, "zstd", broken)
    monkeypatch.setitem(CODECS_BY_ID, broken.id, broken)

    assert "zstd" not in available_codecs()
    with pytest.raises(UnsupportedCodec, match="unavailable"):
        get_codec("zstd")
    # A frame written before the backend broke is refused by id, not decoded.
    with pytest.raises(UnsupportedCodec, match="unavailable"):
        unpack(frame)


def test_unknown_codec_name_is_unsupported() -> None:
    with pytest.raises(UnsupportedCodec, match="unknown codec"):
        get_codec("snappy")


def test_every_policy_role_is_choosable_and_names_its_codec() -> None:
    for role, policy in POLICY.items():
        assert choose(role) is policy
        assert policy.codec in CODECS
        assert policy.why


def test_choose_names_the_roles_it_knows() -> None:
    with pytest.raises(KeyError) as raised:
        choose("warm-frame")
    assert "hot-frame" in str(raised.value)
