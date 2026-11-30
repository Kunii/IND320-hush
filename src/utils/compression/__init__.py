"""Framed compression for project artefacts.

One container for every compressed file this project writes: a 13-byte header
naming the codec, the level requested, the raw length and a CRC-32 of the raw
bytes, followed by exactly one compressed payload. A reader therefore never has
to guess a codec from a filename suffix, and a repack at a different level does
not invalidate the checksum — see :mod:`src.utils.compression.frame`.

Three modules, three jobs:

* :mod:`src.utils.compression.codecs` — the codec table and which of them work
  on this machine (pyarrow is probed, not assumed).
* :mod:`src.utils.compression.frame` — ``pack``/``unpack``, the exceptions, and
  the atomic ``write_frame``/``read_frame`` pair.
* :mod:`src.utils.compression.policy` — which codec each kind of artefact gets,
  with the measurement that decided it.

Importing this package is safe: no codec is loaded until it is used, and a
missing backend becomes an unavailable entry rather than an import error.
"""

from __future__ import annotations

from src.utils.compression.codecs import (
    CODECS,
    CODECS_BY_ID,
    CodecSpec,
    available_codecs,
    get_codec,
)
from src.utils.compression.frame import (
    MAGIC,
    MAX_RAW_LEN,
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
from src.utils.compression.policy import POLICY, Policy, choose

__all__ = [
    "pack",
    "unpack",
    "is_frame",
    "read_frame",
    "write_frame",
    "MAGIC",
    "VERSION",
    "MAX_RAW_LEN",
    "FrameError",
    "NotAFrame",
    "UnsupportedCodec",
    "RawLengthExceeded",
    "ChecksumMismatch",
    "AlreadyFramed",
    "CODECS",
    "CODECS_BY_ID",
    "get_codec",
    "available_codecs",
    "CodecSpec",
    "POLICY",
    "choose",
    "Policy",
]
