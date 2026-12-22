"""Import a candidate that webench built and validated: ``make import-candidate CANDIDATE=<folder> [VERSION=x.y.z]``.

``CANDIDATE`` is the ``candidate/`` folder of a ``webench release run``: ``candidate.json``, which names each router
file built and its sha256, and those files (``tool_table.json``, ``stage2.json``, ``method_table.json``). Unlike
:mod:`scripts.import_release`, there is no training code to run: webench trained the files with this package's own
features, so the golden file is rebuilt here, from the fixed requests and the new files. This script

1. checks each file the candidate names against its sha256, and each as the router checks it at load;
2. takes ``VERSION``, or the next patch above the shipped release's, and refuses one that is not higher;
3. writes the files, and ``manifest.json`` naming them; a file the candidate did not build is kept, checked
   against its checksum. The tool table keeps its own version in the manifest, beside the release's;
4. rebuilds ``tests/data/golden.jsonl.gz`` from the staged files;
5. sets the package version, in ``pyproject.toml`` and in this package's own entry in ``uv.lock``, and adds a
   ``CHANGELOG.md`` section.

Nothing is replaced until every staged file has been read back against its manifest checksum, as the router reads
it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from scripts.import_release import DATA, GOLDEN, _backup, _publish, staged_check
from scripts.release_files import METHOD_FILE, STAGE2_FILE, method_entry, sha256, stage2_entry
from scripts.release_manifest import (
    CARRIED_ENTRIES,
    PROVIDER_ENTRY,
    TABLE_FILE,
    VERSION_FORM,
    carried,
    carried_entries,
    shipped,
    tool_entry,
)
from scripts.release_prompts import prompts
from scripts.release_replay import routed
from scripts.release_version import PYPROJECT, set_version
from webrouter_data_driven.constants import DATA_DRIVEN_MANIFEST_FILE, DATA_DRIVEN_ROUTER_NAME, DATA_DRIVEN_SCHEMA
from webrouter_data_driven.features import featurize
from webrouter_data_driven.methods import METHOD_ENTRY
from webrouter_data_driven.stage2 import STAGE2_ENTRY, Stage2, checked_stage2
from webrouter_data_driven.stage2_features import featurize_stage2
from webrouter_data_driven.table import ToolTable, checked_table

CANDIDATE_FILE = "candidate.json"
CHANGELOG = DATA.parent.parent.parent / "CHANGELOG.md"
LOCK = PYPROJECT.parent / "uv.lock"
_LOCK_VERSION = re.compile(r'(\[\[package\]\]\nname = "webrouter-data-driven"\nversion = )"[^"]*"')
ENTRIES = {TABLE_FILE: "tool_table", STAGE2_FILE: STAGE2_ENTRY, METHOD_FILE: METHOD_ENTRY}
CHANGELOG_HEAD = "Each version is the data release the package ships.\n"
UNRELEASED = "## [Unreleased]\n"

MSG_NO_CANDIDATE = "{path} has no candidate.json naming the files it built"
MSG_UNKNOWN_FILE = "the candidate names {name!r}, which is not a router file this package ships"
MSG_CHECKSUM = "the candidate's {name} does not match the sha256 its candidate.json names"
MSG_NOTHING_NEW = "every file the candidate built equals the shipped release's: there is nothing to release"
MSG_NOT_HIGHER = "the release version must be higher than the shipped {shipped!r}; got {got!r}"
MSG_NO_RELEASE = "there is no shipped release to import over"
MSG_NO_LOCK_ENTRY = "{path} has no webrouter-data-driven entry to set the version of"
MSG_STAGED = "the staged release does not read back as written: {first}"


def candidate_files(folder: Path) -> dict[str, bytes]:
    """Each router file the candidate built, by name, checked against the sha256 its candidate.json names.

    Raises:
        ValueError: for a missing candidate.json, a file it names that this package doesn't ship, or a checksum
            that differs.
    """
    try:
        named = json.loads((folder / CANDIDATE_FILE).read_bytes())["files"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(MSG_NO_CANDIDATE.format(path=folder)) from exc
    files = {}
    for name, digest in named.items():
        if name not in ENTRIES:
            raise ValueError(MSG_UNKNOWN_FILE.format(name=name))
        path = folder / name
        content = path.read_bytes() if path.is_file() else b""
        if sha256(content) != digest:
            raise ValueError(MSG_CHECKSUM.format(name=name))
        files[name] = content
    return files


def next_version(shipped_version: str) -> str:
    """The next patch above ``shipped_version``."""
    found = VERSION_FORM.fullmatch(shipped_version)
    if found is None:
        raise ValueError(MSG_NO_RELEASE)
    return f"{found[1]}.{found[2]}.{int(found[3]) + 1}"


def release_version(asked: str | None, before: dict[str, Any]) -> str:
    """``asked``, or the next patch above the shipped release's; refused unless it is higher.

    Raises:
        ValueError: for a malformed version, or one not higher than the shipped release's.
    """
    shipped_version = before.get("version")
    if not isinstance(shipped_version, str) or VERSION_FORM.fullmatch(shipped_version) is None:
        raise ValueError(MSG_NO_RELEASE)
    version = asked or next_version(shipped_version)
    found = VERSION_FORM.fullmatch(version)
    numbers = tuple(int(part) for part in found.groups()) if found else None
    if numbers is None or numbers <= tuple(int(part) for part in shipped_version.split(".")):
        raise ValueError(MSG_NOT_HIGHER.format(shipped=shipped_version, got=version))
    return version


def entry(name: str, content: bytes) -> dict[str, Any]:
    """The manifest's entry for a candidate file, checked as the router checks it."""
    if name == TABLE_FILE:
        checked_table("", json.loads(content))
        return tool_entry(content)
    if name == STAGE2_FILE:
        return stage2_entry(content)
    return method_entry(content)


def golden_rows(table: ToolTable, stage2: Stage2 | None) -> list[list[Any]]:
    """Each fixed request with what this package's features, ``table`` and ``stage2`` give it, as the golden file
    holds it (:mod:`scripts.release_replay`)."""
    rows = []
    for prompt in prompts():
        counts = table.row(prompt).counts
        tool = max(counts, key=counts.__getitem__)
        row: list[Any] = [prompt, featurize(prompt, table.features), tool]
        if stage2 is not None:
            found = featurize_stage2(prompt, stage2.features)
            row += [[found[name] for name in stage2.features], stage2.p_research(prompt), routed(tool, prompt, stage2)]
        rows.append(row)
    return rows


def with_changelog(text: str, version: str, files: list[str], built: str) -> str:
    """``text`` with a section for ``version`` on top: what was unreleased, which ships in it, and the files it
    replaces."""
    changed = (
        "### Changed\n\n"
        f"- Data release {version}, built by webench on {built}: new {', '.join(f'`{name}`' for name in files)}.\n\n"
    )
    head, found, rest = text.partition(CHANGELOG_HEAD)
    if not found:
        return f"## [{version}]\n\n{changed}{text}"
    unreleased, older = "", rest.lstrip()
    if older.startswith(UNRELEASED):
        unreleased, mark, released = older.removeprefix(UNRELEASED).lstrip().partition("## [")
        older = mark + released
    return f"{head}{found}\n## [{version}]\n\n{unreleased}{changed}{older}"


def stage(folder: Path, version: str, files: dict[str, bytes], before: dict[str, Any], built: str) -> None:
    """Write ``files`` and the manifest naming them, and what the candidate didn't build kept, into ``folder``."""
    entries = {ENTRIES[name]: entry(name, content) for name, content in files.items()}
    tool = entries.get("tool_table") or dict(before["tool_table"])
    manifest: dict[str, Any] = {
        "_about": "The data-driven router's release: one version for its data files and the features they were "
        "trained with. Written by `make import-candidate`; do not edit by hand.",
        "router": DATA_DRIVEN_ROUTER_NAME,
        "version": version,
        "schema": DATA_DRIVEN_SCHEMA,
        "built": built,
        "tool_table": tool,
    }
    if (providers := carried(before, DATA)) is not None:
        manifest[PROVIDER_ENTRY] = providers
    kept = {**carried_entries(before, DATA, entries), **entries}
    manifest.update((name, kept[name]) for name in CARRIED_ENTRIES if name in kept)
    if "tool_table" not in entries:
        (folder / TABLE_FILE).write_bytes((DATA / TABLE_FILE).read_bytes())
    for name, content in files.items():
        (folder / name).write_bytes(content)
    (folder / DATA_DRIVEN_MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def staged_rows(folder: Path) -> list[list[Any]]:
    """The golden rows the staged release gives the fixed requests."""
    manifest = json.loads((folder / DATA_DRIVEN_MANIFEST_FILE).read_bytes())
    table = checked_table(manifest["version"], json.loads((folder / TABLE_FILE).read_bytes()))
    model = manifest.get(STAGE2_ENTRY)
    stage2 = None
    if isinstance(model, dict):
        path = folder / model["file"] if (folder / model["file"]).is_file() else DATA / model["file"]
        stage2 = checked_stage2(json.loads(path.read_bytes()))
    return golden_rows(table, stage2)


def set_lock_version(version: str, lock: Path) -> None:
    """Write ``version`` as this package's own version in ``uv.lock``, as ``uv lock`` would, so ``--locked`` holds."""
    text = lock.read_text(encoding="utf-8")
    updated, count = _LOCK_VERSION.subn(rf'\g<1>"{version}"', text, count=1)
    if not count:
        raise ValueError(MSG_NO_LOCK_ENTRY.format(path=lock))
    lock.write_text(updated, encoding="utf-8")


def import_candidate(candidate: Path, asked: str | None = None, today: str | None = None) -> str:
    """Stage and read back the candidate's release, then replace the shipped one; return its version."""
    files = candidate_files(candidate)
    before = shipped(DATA)
    version = release_version(asked, before)
    new = sorted(
        name for name, content in files.items() if (before.get(ENTRIES[name]) or {}).get("sha256") != sha256(content)
    )
    if not new:
        raise ValueError(MSG_NOTHING_NEW)
    built = today or datetime.now(UTC).date().isoformat()
    with TemporaryDirectory(dir=DATA.parent) as temporary:
        staged = Path(temporary)
        stage(staged, version, files, before, built)
        rows = staged_rows(staged)
        golden = staged / GOLDEN.name
        golden.write_bytes(
            gzip.compress("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode(), mtime=0)
        )
        if wrong := staged_check(staged, version, rows):
            raise ValueError(MSG_STAGED.format(first=wrong[0]))
        outputs = [
            (staged / name, DATA / name) for name in dict.fromkeys((TABLE_FILE, DATA_DRIVEN_MANIFEST_FILE, *files))
        ]
        outputs.append((golden, GOLDEN))
        _publish(outputs, _backup(outputs, staged))
    set_version(version, PYPROJECT)
    set_lock_version(version, LOCK)
    CHANGELOG.write_text(with_changelog(CHANGELOG.read_text(encoding="utf-8"), version, new, built), encoding="utf-8")
    return version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", type=Path, required=True, help="a webench release run's candidate/ folder")
    parser.add_argument("--version", help="the release's version, x.y.z; the next patch above the shipped one if empty")
    args = parser.parse_args()
    try:
        version = import_candidate(args.candidate.resolve(), args.version or None)
    except ValueError as exc:
        print(f"import-candidate: {exc}", file=sys.stderr)
        return 1
    print(f"data-driven router {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
