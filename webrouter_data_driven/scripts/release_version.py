"""Keep the package's version equal to the data release it ships: one number names both."""

from __future__ import annotations

import re
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
_VERSION_LINE = re.compile(r'^version = "[^"]*"', re.MULTILINE)
MSG_NO_VERSION = "{path} has no top-level version line to set"


def set_version(version: str, pyproject: Path = PYPROJECT) -> None:
    """Write ``version`` as the project's version, the first ``version = "..."`` line being [project]'s."""
    text = pyproject.read_text(encoding="utf-8")
    updated, count = _VERSION_LINE.subn(f'version = "{version}"', text, count=1)
    if not count:
        raise ValueError(MSG_NO_VERSION.format(path=pyproject))
    pyproject.write_text(updated, encoding="utf-8")
