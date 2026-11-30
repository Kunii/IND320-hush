"""Importing the secrets module must not require secrets to exist.

The Streamlit pages import ``mongo`` at module scope; a missing ``.secrets``
file used to raise from the singleton's constructor, so the page could not even
render an error. Loading is deferred to first access instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.env import SecretManager

MISSING = Path("/nonexistent/secrets.toml")


def test_missing_file_does_not_raise_at_construction() -> None:
    manager = SecretManager(MISSING)
    assert manager.file_path == MISSING


def test_missing_file_raises_on_first_access() -> None:
    manager = SecretManager(MISSING)
    with pytest.raises(FileNotFoundError, match="No secrets found"):
        manager.get_required("mongo_db.username")


def test_failure_is_cached_not_reprinted(capsys) -> None:
    manager = SecretManager(MISSING)
    capsys.readouterr()

    for _ in range(2):
        with pytest.raises(FileNotFoundError):
            manager.get("anything")

    output = capsys.readouterr().out
    assert output.count("Local secrets file not found") == 1
