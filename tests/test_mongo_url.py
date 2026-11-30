"""The MongoDB URL must survive credentials that need percent-encoding."""

from __future__ import annotations

from urllib.parse import urlsplit

import pytest

from src.utils import mongo

TEMPLATE = "mongodb+srv://<username>:<password>@cluster.example.net/"


class StubSecrets:
    """Minimal stand-in for the secrets singleton."""

    def __init__(self, username: str, password: str, url: str = TEMPLATE) -> None:
        self._values = {
            "mongo_db.username": username,
            "mongo_db.password": password,
            "mongo_db.url": url,
        }

    def get_required(self, key: str) -> str:
        return self._values[key]


def stub(monkeypatch, password: str, url: str = TEMPLATE) -> None:
    """Point the module at a stubbed secrets object."""
    monkeypatch.setattr(mongo, "secrets", StubSecrets("user", password, url))


def test_special_characters_are_percent_encoded(monkeypatch) -> None:
    stub(monkeypatch, "p@ss:word/x")
    url = mongo._mongo_url()

    assert "p%40ss%3Aword%2Fx" in url
    parts = urlsplit(url)
    assert parts.hostname == "cluster.example.net"
    assert parts.password == "p%40ss%3Aword%2Fx"


def test_plain_password_is_unchanged(monkeypatch) -> None:
    stub(monkeypatch, "hunter2")
    assert "user:hunter2@cluster.example.net" in mongo._mongo_url()


def test_bad_port_is_refused_without_echoing_the_url(monkeypatch) -> None:
    stub(monkeypatch, "hunter2", TEMPLATE.replace(".net/", ".net:abc/"))
    with pytest.raises(ValueError, match="mongo_db.url") as excinfo:
        mongo._mongo_url()

    assert "hunter2" not in str(excinfo.value)
    assert "cluster.example.net" not in str(excinfo.value)


def test_non_mongo_scheme_is_refused(monkeypatch) -> None:
    stub(monkeypatch, "hunter2", "https://<username>:<password>@example.net/")
    with pytest.raises(ValueError, match="mongodb"):
        mongo._mongo_url()
