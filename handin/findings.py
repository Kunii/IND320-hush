"""Record measured findings once and write the canonical JSON record.

The notebook builds its findings table from :meth:`Run.record` return values, so
the table and ``findings.json`` share one execution. Docs quote the canonical
``display`` string through markers checked by :mod:`handin.markers`.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
STABILITY = ("stable", "volatile")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _format_value(value: Any, precision: int | None) -> str:
    """Format a scalar for display; non-scalars must pass ``display``."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.{precision if precision is not None else 2}f}"
    if isinstance(value, str):
        return value
    raise ValueError("non-scalar findings need an explicit display string")


class Run:
    """Collect findings from one notebook or command run."""

    def __init__(self, part: str, source: str | Path | None = None) -> None:
        self.part = part
        self.source_path = Path(source) if source is not None else None
        if self.source_path is not None and not self.source_path.is_absolute():
            self.source_path = REPO_ROOT / self.source_path
        self.source_sha256: str | None = None
        if self.source_path is not None and self.source_path.exists():
            self.source_sha256 = sha256_file(self.source_path)
        self.findings: dict[str, dict[str, Any]] = {}

    def record(
        self,
        key: str,
        value: Any,
        *,
        display: str | None = None,
        unit: str | None = None,
        precision: int | None = None,
        stability: str = "stable",
        source: str = "",
        superseded: list[str] | None = None,
        cell: str | None = None,
        command: str | None = None,
        cwd: str | None = None,
    ) -> str:
        """Record one finding and return its canonical display string."""
        if key in self.findings:
            raise ValueError(f"duplicate finding key: {key}")
        if stability not in STABILITY:
            raise ValueError(f"stability must be one of {STABILITY}")
        rendered = display if display is not None else _format_value(value, precision)
        if not rendered:
            raise ValueError(f"empty display for {key}")
        old = list(superseded or [])
        if rendered in old:
            raise ValueError(f"{key}: a superseded value equals the current display")
        finding: dict[str, Any] = {
            "value": value,
            "display": rendered,
            "stability": stability,
        }
        if unit is not None:
            finding["unit"] = unit
        if precision is not None:
            finding["precision"] = precision
        if source:
            finding["source"] = source
        if old:
            finding["superseded"] = old
        if cell is not None:
            finding["cell"] = cell
        if command is not None:
            finding["command"] = command
        if cwd is not None:
            finding["cwd"] = cwd
        self.findings[key] = finding
        return rendered

    def display(self, key: str) -> str:
        """Return the canonical display string for a recorded key."""
        return self.findings[key]["display"]

    def format(self, key: str, template: str | None = None) -> str:
        """Render a finding, optionally through a ``str.format`` template."""
        finding = self.findings[key]
        if template is None:
            return finding["display"]
        return template.format(value=finding["value"])

    def document(self) -> dict[str, Any]:
        """Return the JSON-ready document for this run."""
        source = str(self.source_path.relative_to(REPO_ROOT)) if self.source_path else None
        doc: dict[str, Any] = {
            "schema": 1,
            "part": self.part,
            "source": source,
            "source_sha256": self.source_sha256,
            "measured_on": date.today().isoformat(),
            "findings": self.findings,
        }
        return doc

    def write(self, path: str | Path) -> Path:
        """Atomically write ``findings.json`` and return its path."""
        target = Path(path)
        if not target.is_absolute():
            target = REPO_ROOT / target
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self.document(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)
        return target


def load(path: str | Path) -> dict[str, Any]:
    """Load a findings document without validating it."""
    target = Path(path)
    if not target.is_absolute():
        target = REPO_ROOT / target
    return json.loads(target.read_text(encoding="utf-8"))


def validate(doc: dict[str, Any]) -> list[str]:
    """Return a list of schema errors; an empty list means valid."""
    errors: list[str] = []
    if doc.get("schema") != 1:
        errors.append("schema must be 1")
    if not isinstance(doc.get("part"), str) or not doc["part"]:
        errors.append("part must be a non-empty string")
    source_hash = doc.get("source_sha256")
    if source_hash is not None and (
        not isinstance(source_hash, str) or len(source_hash) != 64
    ):
        errors.append("source_sha256 must be 64 hex characters or null")
    findings = doc.get("findings")
    if not isinstance(findings, dict):
        return errors + ["findings must be an object"]
    for key, finding in findings.items():
        prefix = f"{key}: "
        if not isinstance(key, str) or not key:
            errors.append("finding key must be a non-empty string")
            continue
        if not isinstance(finding, dict):
            errors.append(prefix + "finding must be an object")
            continue
        if "value" not in finding:
            errors.append(prefix + "missing value")
        display = finding.get("display")
        if not isinstance(display, str) or not display:
            errors.append(prefix + "display must be a non-empty string")
        if finding.get("stability") not in STABILITY:
            errors.append(prefix + "stability must be stable or volatile")
        superseded = finding.get("superseded", [])
        if not isinstance(superseded, list) or not all(
            isinstance(item, str) for item in superseded
        ):
            errors.append(prefix + "superseded must be a list of strings")
        elif display in superseded:
            errors.append(prefix + "current display is also marked superseded")
    return errors
