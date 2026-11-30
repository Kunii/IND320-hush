"""Which codec an artefact gets, decided once instead of at every call.

The measurement that shapes this table, on the 2.36 MB GeoJSON the project
serves: lzma-6 reaches 481 KB and zstd-19 reaches 479 KB — lzma is *larger* —
but lzma takes 24.5 ms to decode against zstd's 0.9 ms. Compression ratio is
therefore not the axis that matters here; how often the bytes are read is. A
cache entry read on every request and an archive opened once want different
codecs even when their sizes are within 0.4% of each other.

The roles below name that axis, so a caller says what the bytes *are for*
(``"hot-frame"``) and not which codec to use (``"zstd"`` with a level guessed
from a blog post). Changing the codec for every hot frame is then one edit in
one table, and the reason it was chosen stays next to it in :attr:`Policy.why`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    """One role's codec choice, with the evidence for it."""

    role: str
    """What the artefact is for, e.g. ``"hot-frame"``."""

    codec: str
    """Codec name, as :func:`src.utils.compression.get_codec` accepts it."""

    level: int
    """Requested level; ``0`` means the codec's default. Stored in the header."""

    why: str
    """The measured fact that settled the choice, so it is not re-litigated."""


POLICY: dict[str, Policy] = {
    "hot-frame": Policy(
        role="hot-frame",
        codec="zstd",
        level=0,
        why=(
            "read on every request, so decode time decides. pyarrow's frame API has no "
            "level argument and compresses at zstd's default (effectively level 1); the "
            "2.36 MB GeoJSON decodes in 0.9 ms at zstd-19 and level-1 frames decode no "
            "slower, so the level byte records a request rather than a setting."
        ),
    ),
    "text-frame": Policy(
        role="text-frame",
        codec="zstd",
        level=0,
        why=(
            "text and JSON that a page or a test reads repeatedly. The 2.36 MB GeoJSON "
            "reaches 479 KB at zstd-19 in 0.9 ms decode, so text does not need lzma to "
            "be small enough to ship; level 0 because pyarrow ignores the level anyway."
        ),
    ),
    "cold-archive": Policy(
        role="cold-archive",
        codec="lzma",
        level=6,
        why=(
            "written once, read rarely or never. lzma-6 on the 2.36 MB GeoJSON = 481 KB "
            "at 24.5 ms decode against zstd-19 = 479 KB at 0.9 ms decode: 2 KB (0.4%) "
            "smaller for 27x the decode time, which only pays when nobody waits for it."
        ),
    ),
    "none": Policy(
        role="none",
        codec="none",
        level=0,
        why=(
            "for bytes already compressed with zstd or already carrying this frame's magic: "
            "a second pass measured 97-99% of the input, i.e. CPU and a header for nothing. "
            "Not a blanket rule for parquet, though: a snappy parquet re-framed with lzma "
            "measured 52.7% (2.15 MB -> 1.14 MB), so the test is the codec inside the file, "
            "not whether the file is parquet."
        ),
    ),
}
"""Every role this project assigns. Roles are the vocabulary; codecs are details."""


def choose(role: str) -> Policy:
    """Return the policy for ``role``.

    Raises :class:`KeyError` naming the known roles: a typo here is a code
    error, and the message should read as a list of choices rather than as a
    missing dictionary key.
    """
    try:
        return POLICY[role]
    except KeyError:
        raise KeyError(
            f"unknown role {role!r}; available roles: {', '.join(sorted(POLICY))}"
        ) from None
