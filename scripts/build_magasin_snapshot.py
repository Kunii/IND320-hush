"""Build the committed full-history Magasinstatistikk snapshot.

The local ``data/cache`` parquet is gitignored and can go stale, and a fresh
clone has no cache. This script pins the full API response under
``data/precomputed/magasin`` so every count in the notebook and the app is
reproducible offline. Re-run it only when a later cut-off is needed.

The response is checked against the file it would replace: a missing column, a
duplicated key or a max date that goes backwards refuses the write, and a row
count that shrinks is reported before the write proceeds. ``--force`` overrides
the refusal.

    env -u PYTHONPATH .venv/bin/python scripts/build_magasin_snapshot.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.magasin import (  # noqa: E402
    REQUIRED_COLUMNS,
    SNAPSHOT_PATH,
    fetch_magasinstatistikk,
)

KEY = ["area_type", "area_number", "date"]


def snapshot_issues(
    new: pd.DataFrame, previous: pd.DataFrame | None
) -> tuple[list[str], list[str]]:
    """Compare a fetched frame with the snapshot it would replace.

    Returns ``(errors, warnings)``: errors block the write, warnings are
    printed and the write proceeds.
    """
    errors: list[str] = []
    warnings: list[str] = []

    missing = sorted(set(REQUIRED_COLUMNS) - set(new.columns))
    if missing:
        errors.append("missing columns: " + ", ".join(missing))
    if new.empty:
        errors.append("the response has no rows")

    if not missing and not new.empty:
        duplicated = int(new.duplicated(KEY).sum())
        if duplicated:
            errors.append(f"{duplicated} duplicated {tuple(KEY)} rows")

    if previous is not None and not previous.empty and not new.empty and not missing:
        new_max = pd.to_datetime(new["date"]).max()
        old_max = pd.to_datetime(previous["date"]).max()
        if new_max < old_max:
            errors.append(
                f"max date would go backwards: {old_max.date()} -> {new_max.date()}"
            )
        if len(new) < len(previous):
            warnings.append(f"row count shrinks: {len(previous):,} -> {len(new):,}")

    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    """Fetch the full history, check it, and write the committed parquet."""
    parser = argparse.ArgumentParser(
        description="Pin the full Magasinstatistikk history as a committed parquet."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="write even when the snapshot checks fail",
    )
    args = parser.parse_args(argv)

    frame = fetch_magasinstatistikk()
    previous = pd.read_parquet(SNAPSHOT_PATH) if SNAPSHOT_PATH.exists() else None
    errors, warnings = snapshot_issues(frame, previous)

    for warning in warnings:
        print(f"warning: {warning}")
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        if not args.force:
            print(
                "refusing to overwrite the committed snapshot; "
                "re-run with --force to override",
                file=sys.stderr,
            )
            return 1
        print("writing anyway because --force was given", file=sys.stderr)

    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = SNAPSHOT_PATH.with_name(SNAPSHOT_PATH.name + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, SNAPSHOT_PATH)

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
