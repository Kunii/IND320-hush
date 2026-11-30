"""Build the committed NO3 hourly weather backfill for reproducible coverage.

The multi-year backfill lives in ``data/cache`` and is gitignored, so a fresh
clone sees only the shipped 2024 cache. This script concatenates the local
backfill into one tracked parquet under ``data/precomputed/weather``; the
forecast loader already reads that folder and deduplicates timestamps.

Run with the project interpreter:

    env -u PYTHONPATH .venv/bin/python scripts/build_no3_weather.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "cache"
OUT_DIR = REPO_ROOT / "data" / "precomputed" / "weather"
OUT_PATH = OUT_DIR / "weather_electricity_NO3_2016-2026_c100_land3035_hourly.parquet"
PATTERN = "weather_electricity_NO3_*_hourly.parquet"


def build() -> pd.DataFrame:
    """Concatenate every NO3 hourly backfill file into one sorted frame."""
    paths = sorted(
        path for path in CACHE_DIR.glob(PATTERN) if "_cds" not in path.name
    )
    if not paths:
        raise FileNotFoundError(f"no NO3 hourly backfill under {CACHE_DIR}")

    frames = [pd.read_parquet(path) for path in paths]
    hourly = (
        pd.concat(frames, ignore_index=True)
        .assign(timestamp=lambda frame: pd.to_datetime(frame["timestamp"]))
        .drop_duplicates(subset="timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return hourly


def main() -> None:
    """Write the combined parquet and print the provenance a reader needs."""
    hourly = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(OUT_PATH, compression="zstd", index=False)

    print(f"files: {len(list(CACHE_DIR.glob(PATTERN)))}")
    print(f"rows: {len(hourly):,}")
    print(f"span: {hourly['timestamp'].min()} -> {hourly['timestamp'].max()}")
    print(f"columns: {list(hourly.columns)}")
    print(f"written: {OUT_PATH.relative_to(REPO_ROOT)} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
