"""Build the committed full-history Magasinstatistikk snapshot.

The local ``data/cache`` parquet is gitignored and can go stale, and a fresh
clone has no cache. This script pins the full API response under
``data/precomputed/magasin`` so every count in the notebook and the app is
reproducible offline. Re-run it only when a later cut-off is needed.

    env -u PYTHONPATH .venv/bin/python scripts/build_magasin_snapshot.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.magasin import SNAPSHOT_PATH, fetch_magasinstatistikk  # noqa: E402


def main() -> int:
    """Fetch the full history and write the committed parquet."""
    frame = fetch_magasinstatistikk()
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(SNAPSHOT_PATH, index=False)

    size_kb = SNAPSHOT_PATH.stat().st_size / 1024
    print(f"wrote {SNAPSHOT_PATH.relative_to(REPO_ROOT)} ({size_kb:,.0f} kB)")
    print(
        f"{len(frame):,} rows · {frame['date'].nunique():,} dates · "
        f"{frame['date'].min().date()} -> {frame['date'].max().date()}"
    )
    print(frame.groupby("area_type")["area_number"].nunique().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
