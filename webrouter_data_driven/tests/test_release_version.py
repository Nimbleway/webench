"""The package version is set to the data release an import brings."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.release_version import with_version

PROJECT = '[project]\nname = "x"\nversion = "0.2.0"  # a note\n\n[tool.x]\nversion = "keep"\n'


def test_the_project_version_is_set_and_nothing_else(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(PROJECT, encoding="utf-8")
    assert with_version(pyproject, "0.3.0") == PROJECT.replace('"0.2.0"', '"0.3.0"')


def test_a_file_without_a_version_is_refused(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no top-level version"):
        with_version(pyproject, "0.3.0")
