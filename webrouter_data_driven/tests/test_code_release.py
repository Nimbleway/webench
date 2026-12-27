"""A change of code alone gets a version of its own: the same data files, a new number, and the changelog's section."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import code_release

ROOT = Path(__file__).resolve().parent.parent
SHIPPED = json.loads((code_release.DATA / "manifest.json").read_text())["version"]
MAJOR, MINOR, PATCH = (int(part) for part in SHIPPED.split("."))
NEXT_PATCH = f"{MAJOR}.{MINOR}.{PATCH + 1}"
CHANGELOG = f"# Changelog\n\n## [Unreleased]\n\n### Fixed\n\n- A code change.\n\n## [{SHIPPED}]\n\n- First.\n"


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of what a code release writes to, with one unreleased change in its changelog."""
    shutil.copytree(code_release.DATA, tmp_path / "data")
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy(ROOT / name, tmp_path / name)
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    monkeypatch.setattr(code_release, "DATA", tmp_path / "data")
    monkeypatch.setattr(code_release, "PYPROJECT", tmp_path / "pyproject.toml")
    monkeypatch.setattr(code_release, "LOCK", tmp_path / "uv.lock")
    monkeypatch.setattr(code_release, "CHANGELOG", tmp_path / "CHANGELOG.md")
    return tmp_path


def snapshot(package: Path) -> dict[str, bytes]:
    return {str(path.relative_to(package)): path.read_bytes() for path in package.rglob("*") if path.is_file()}


def test_only_the_version_and_the_changelog_change(package: Path) -> None:
    before = snapshot(package)
    assert code_release.release_code() == NEXT_PATCH
    after = snapshot(package)
    changed = {name for name in before | after if before.get(name) != after.get(name)}
    assert changed == {"data/manifest.json", "pyproject.toml", "uv.lock", "CHANGELOG.md"}
    old, new = SHIPPED.encode(), NEXT_PATCH.encode()
    manifest = b'"version": "%s",\n  "schema"'
    assert after["data/manifest.json"] == before["data/manifest.json"].replace(manifest % old, manifest % new)
    assert after["pyproject.toml"] == before["pyproject.toml"].replace(
        b'\nversion = "%s"' % old, b'\nversion = "%s"' % new, 1
    )
    entry = b'name = "webrouter-data-driven"\nversion = "%s"'
    assert after["uv.lock"] == before["uv.lock"].replace(entry % old, entry % new)


def test_what_was_unreleased_becomes_the_versions_section_and_names_the_data_it_keeps(package: Path) -> None:
    code_release.release_code("9.0.0")
    assert (package / "CHANGELOG.md").read_text(encoding="utf-8") == (
        f"# Changelog\n\n## [9.0.0]\n\nThe data files are those of {SHIPPED}.\n\n### Fixed\n\n- A code change.\n\n"
        f"## [{SHIPPED}]\n\n- First.\n"
    )


@pytest.mark.parametrize(
    "changelog",
    [
        f"# Changelog\n\n## [{SHIPPED}]\n\n- First.\n",
        f"# Changelog\n\n## [Unreleased]\n\n## [{SHIPPED}]\n\n- First.\n",
        "# Changelog\n\n## [Unreleased]\n",
    ],
    ids=["no section", "an empty section", "an empty section, nothing older"],
)
def test_a_release_whose_changelog_says_nothing_is_refused(package: Path, changelog: str) -> None:
    (package / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    before = snapshot(package)
    with pytest.raises(ValueError, match=r"nothing under \[Unreleased\]"):
        code_release.release_code()
    assert snapshot(package) == before


@pytest.mark.parametrize("asked", [SHIPPED, "0.0.1", "0.3"])
def test_a_version_that_is_not_higher_changes_nothing(package: Path, asked: str) -> None:
    before = snapshot(package)
    with pytest.raises(ValueError, match="version"):
        code_release.release_code(asked)
    assert snapshot(package) == before


def test_the_command_says_why_it_refused() -> None:
    ran = subprocess.run(
        [sys.executable, "-m", "scripts.code_release", "--version", "0.0.1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == 1
    assert "must be higher than the shipped" in ran.stderr
