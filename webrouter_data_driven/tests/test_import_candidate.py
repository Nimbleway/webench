"""A candidate webench built becomes the next release: files, manifest, golden file, version and changelog."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from scripts import import_candidate as candidate_import
from scripts import import_release as importer
from scripts.release_replay import differences
from webrouter_data_driven.features import featurize
from webrouter_data_driven.stage2 import checked_stage2
from webrouter_data_driven.table import checked_table

ROOT = Path(__file__).resolve().parent.parent
SHIPPED = json.loads((importer.DATA / "manifest.json").read_text())["version"]
MAJOR, MINOR, PATCH = (int(part) for part in SHIPPED.split("."))
NEXT_PATCH = f"{MAJOR}.{MINOR}.{PATCH + 1}"
NEXT_MINOR = f"{MAJOR}.{MINOR + 1}.0"


class Release:
    """A copy of the shipped release, its golden file, pyproject and changelog, that the import writes to."""

    def __init__(self, root: Path) -> None:
        self.data = root / "data"
        self.golden = root / "golden.jsonl.gz"
        self.pyproject = root / "pyproject.toml"
        self.changelog = root / "CHANGELOG.md"
        self.lock = root / "uv.lock"

    def manifest(self) -> dict[str, Any]:
        return dict(json.loads((self.data / "manifest.json").read_text()))

    def snapshot(self) -> dict[str, bytes]:
        files = [*self.data.iterdir(), self.golden, self.pyproject, self.changelog, self.lock]
        return {path.name: path.read_bytes() for path in files}


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Release:
    copy = Release(tmp_path / "release")
    shutil.copytree(importer.DATA, copy.data)
    shutil.copy(importer.GOLDEN, copy.golden)
    shutil.copy(ROOT / "pyproject.toml", copy.pyproject)
    shutil.copy(ROOT / "CHANGELOG.md", copy.changelog)
    shutil.copy(ROOT / "uv.lock", copy.lock)
    for module in (importer, candidate_import):
        monkeypatch.setattr(module, "DATA", copy.data)
        monkeypatch.setattr(module, "GOLDEN", copy.golden)
    monkeypatch.setattr(candidate_import, "PYPROJECT", copy.pyproject)
    monkeypatch.setattr(candidate_import, "CHANGELOG", copy.changelog)
    monkeypatch.setattr(candidate_import, "LOCK", copy.lock)
    return copy


def write_candidate(folder: Path, files: dict[str, bytes], named: dict[str, str] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (folder / name).write_bytes(content)
    digests = named if named is not None else {name: hashlib.sha256(c).hexdigest() for name, c in files.items()}
    (folder / "candidate.json").write_text(json.dumps({"schema_version": 3, "files": digests}))
    return folder


def retrained_table() -> bytes:
    table = json.loads((importer.DATA / "tool_table.json").read_bytes())
    table["trained_at"] = "2026-12-21"
    return (json.dumps(table, indent=2) + "\n").encode()


def test_a_new_tool_table_ships_as_the_next_patch_with_the_rest_kept(release: Release, tmp_path: Path) -> None:
    before = release.manifest()
    table = retrained_table()
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": table})
    version = candidate_import.import_candidate(folder, today="2026-12-22")
    after = release.manifest()
    assert version == NEXT_PATCH
    assert (release.data / "tool_table.json").read_bytes() == table
    assert after["version"] == NEXT_PATCH and after["built"] == "2026-12-22"
    assert after["tool_table"]["sha256"] == hashlib.sha256(table).hexdigest()
    assert after["tool_table"]["version"] == before["tool_table"]["version"]
    assert {key: after[key] for key in ("stage2", "method_table", "provider_table")} == {
        key: before[key] for key in ("stage2", "method_table", "provider_table")
    }
    assert f'version = "{NEXT_PATCH}"' in release.pyproject.read_text()
    assert f'name = "webrouter-data-driven"\nversion = "{NEXT_PATCH}"' in release.lock.read_text()
    assert f"## [{NEXT_PATCH}]" in release.changelog.read_text().split(f"## [{SHIPPED}]")[0]
    assert "`tool_table.json`" in release.changelog.read_text()


def test_the_rebuilt_golden_file_replays_the_new_release(release: Release, tmp_path: Path) -> None:
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": retrained_table()})
    candidate_import.import_candidate(folder)
    rows = [json.loads(line) for line in gzip.decompress(release.golden.read_bytes()).decode().splitlines()]
    table = checked_table(NEXT_PATCH, json.loads((release.data / "tool_table.json").read_bytes()))
    stage2 = checked_stage2(json.loads((release.data / "stage2.json").read_bytes()))
    assert rows and not differences(rows, table=table, stage2=stage2)


def test_the_version_asked_is_taken_when_it_is_higher(release: Release, tmp_path: Path) -> None:
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": retrained_table()})
    assert candidate_import.import_candidate(folder, NEXT_MINOR) == NEXT_MINOR
    assert release.manifest()["version"] == NEXT_MINOR


@pytest.mark.parametrize(
    ("asked", "reason"),
    [
        (SHIPPED, "higher than the shipped"),
        ("0.0.0", "higher than the shipped"),
        (f"{MAJOR}.{MINOR + 1}", "three numbers"),
        (f"v{NEXT_MINOR}", "three numbers"),
    ],
)
def test_a_version_not_higher_than_the_shipped_one_or_not_three_numbers_changes_nothing(
    release: Release, tmp_path: Path, asked: str, reason: str
) -> None:
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": retrained_table()})
    before = release.snapshot()
    with pytest.raises(ValueError, match=reason):
        candidate_import.import_candidate(folder, asked)
    assert release.snapshot() == before


def test_a_release_the_fixed_requests_do_not_cover_changes_nothing(release: Release, tmp_path: Path) -> None:
    table = json.loads(retrained_table())
    deepest = table["tables"][-1]
    reached = {"|".join(featurize(prompt, table["features"])) for prompt in candidate_import.prompts()}
    values = [sorted({key.split("|")[index] for key in deepest}) for index in range(len(table["features"]))]
    unreached = next(("|".join(key) for key in product(*values) if "|".join(key) not in reached | set(deepest)), None)
    assert unreached is not None, "the fixed requests reach every combination of feature values"
    deepest[unreached] = [1] * len(table["labels"]) + [len(table["labels"])]
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": json.dumps(table).encode()})
    before = release.snapshot()
    with pytest.raises(ValueError, match="the fixed requests do not cover"):
        candidate_import.import_candidate(folder)
    assert release.snapshot() == before


def test_a_lock_with_no_entry_for_the_package_changes_nothing(release: Release, tmp_path: Path) -> None:
    release.lock.write_text(release.lock.read_text().replace('name = "webrouter-data-driven"', 'name = "other"'))
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": retrained_table()})
    before = release.snapshot()
    with pytest.raises(ValueError, match="no webrouter-data-driven entry"):
        candidate_import.import_candidate(folder)
    assert release.snapshot() == before


def test_a_candidate_json_whose_files_is_not_an_object_is_refused(release: Release, tmp_path: Path) -> None:
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": retrained_table()})
    (folder / "candidate.json").write_text(json.dumps({"files": ["tool_table.json"]}))
    before = release.snapshot()
    with pytest.raises(ValueError, match="has no candidate.json"):
        candidate_import.import_candidate(folder)
    assert release.snapshot() == before


def _without_trained_at(table: dict[str, Any]) -> None:
    del table["trained_at"]


def _a_table_as_a_list(table: dict[str, Any]) -> None:
    table["tables"][-1] = list(table["tables"][-1])


def _a_label_as_a_list(table: dict[str, Any]) -> None:
    table["labels"][0] = [table["labels"][0]]


def _a_text_count(table: dict[str, Any]) -> None:
    table["tables"][0][""][0] = "1"


def _a_number_for_trained_at(table: dict[str, Any]) -> None:
    table["trained_at"] = 5


def _a_second_key_for_every_request(table: dict[str, Any]) -> None:
    table["tables"][0]["x"] = table["tables"][0][""]


def _a_short_key(table: dict[str, Any]) -> None:
    deepest = table["tables"][-1]
    key = next(iter(deepest))
    deepest[key.rsplit("|", 1)[0]] = deepest.pop(key)


@pytest.mark.parametrize(
    ("breaks", "why"),
    [
        (_without_trained_at, "needs its version, trained_at"),
        (_a_number_for_trained_at, "needs its version, trained_at"),
        (_a_second_key_for_every_request, "holds only the empty key"),
        (_a_table_as_a_list, "not an object of features"),
        (_a_label_as_a_list, "not an object of features"),
        (_a_text_count, "not an object of features"),
        (_a_short_key, "feature values"),
    ],
)
def test_a_malformed_tool_table_is_refused_saying_why(
    release: Release, tmp_path: Path, breaks: Callable[[dict[str, Any]], None], why: str
) -> None:
    table = json.loads(retrained_table())
    breaks(table)
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": json.dumps(table).encode()})
    before = release.snapshot()
    with pytest.raises(ValueError, match=why):
        candidate_import.import_candidate(folder)
    assert release.snapshot() == before


def test_a_file_that_differs_from_its_candidate_checksum_changes_nothing(release: Release, tmp_path: Path) -> None:
    folder = write_candidate(
        tmp_path / "candidate", {"tool_table.json": retrained_table()}, {"tool_table.json": "0" * 64}
    )
    before = release.snapshot()
    with pytest.raises(ValueError, match="does not match the sha256"):
        candidate_import.import_candidate(folder)
    assert release.snapshot() == before


def test_a_file_this_package_does_not_ship_is_refused(release: Release, tmp_path: Path) -> None:
    folder = write_candidate(tmp_path / "candidate", {"tool_table.json": retrained_table(), "router_eval.json": b"{}"})
    with pytest.raises(ValueError, match="router_eval.json"):
        candidate_import.import_candidate(folder)


def test_a_candidate_equal_to_the_shipped_release_is_refused(release: Release, tmp_path: Path) -> None:
    folder = write_candidate(
        tmp_path / "candidate", {"tool_table.json": (importer.DATA / "tool_table.json").read_bytes()}
    )
    before = release.snapshot()
    with pytest.raises(ValueError, match="nothing to release"):
        candidate_import.import_candidate(folder)
    assert release.snapshot() == before


def test_a_folder_with_no_candidate_json_exits_non_zero_as_its_own_process(tmp_path: Path) -> None:
    ran = subprocess.run(
        [sys.executable, "-m", "scripts.import_candidate", "--candidate", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == 1
    assert "has no candidate.json" in ran.stderr


def test_what_was_unreleased_ships_in_the_new_version() -> None:
    before = (
        f"# Changelog\n\n{candidate_import.CHANGELOG_HEAD}\n"
        "## [Unreleased]\n\n### Changed\n\n- A code change.\n\n## [0.2.0]\n\n- First.\n"
    )
    after = candidate_import.with_changelog(before, "0.2.1", ["tool_table.json"], "2026-12-21")
    assert "Unreleased" not in after
    assert after.count("### Changed") == 1
    new, old = after.index("## [0.2.1]"), after.index("## [0.2.0]")
    assert new < after.index("- A code change.") < after.index("- Data release 0.2.1") < old


def test_a_changelog_with_nothing_unreleased_gets_the_data_release_alone() -> None:
    before = f"{candidate_import.CHANGELOG_HEAD}\n## [0.2.0]\n\n- First.\n"
    after = candidate_import.with_changelog(before, "0.2.1", ["tool_table.json"], "2026-12-21")
    assert after.startswith(f"{candidate_import.CHANGELOG_HEAD}\n## [0.2.1]\n\n### Data\n\n- Data release 0.2.1")
    assert after.endswith("\n\n## [0.2.0]\n\n- First.\n")
