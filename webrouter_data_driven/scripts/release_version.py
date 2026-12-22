"""Keep the package's version equal to the data release it ships: one number names both."""

from __future__ import annotations

import re
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
_VERSION_LINE = re.compile(r'^version = "[^"]*"', re.MULTILINE)
MSG_NO_VERSION = "{path} has no top-level version line to set"


def with_version(pyproject: Path, version: str) -> str:
    """``pyproject``'s text with ``version`` as the project's version: the first ``version = "..."`` line,
    [project]'s."""
    updated, count = _VERSION_LINE.subn(f'version = "{version}"', pyproject.read_text(encoding="utf-8"), count=1)
    if not count:
        raise ValueError(MSG_NO_VERSION.format(path=pyproject))
    return updated


def set_version(version: str, pyproject: Path = PYPROJECT) -> None:
    """Write ``version`` as the project's version."""
    pyproject.write_text(with_version(pyproject, version), encoding="utf-8")
