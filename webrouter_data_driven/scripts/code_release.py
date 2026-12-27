"""Give a change of code alone a version of its own: ``make code-release [VERSION=x.y.z]``.

The data files stay as they shipped. The package version still equals the manifest's, so the manifest takes the new
number too, and the ``CHANGELOG.md`` section says which release's data files these are. A release that brings new data
goes through :mod:`scripts.import_release` or :mod:`scripts.import_candidate` instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.import_candidate import CHANGELOG, LOCK, UNRELEASED, release_version, with_lock_version
from scripts.import_release import DATA, backup, publish
from scripts.release_manifest import shipped
from scripts.release_version import PYPROJECT, with_version
from webrouter_data_driven.constants import DATA_DRIVEN_MANIFEST_FILE

MSG_NOTHING_UNRELEASED = "{path} has nothing under [Unreleased]: write what changed there first"


def with_release(changelog: Path, version: str, data_version: str) -> str:
    """``changelog``'s text with what was unreleased as ``version``'s section, naming the release its data files are of.

    Raises:
        ValueError: when nothing is unreleased.
    """
    head, _, rest = changelog.read_text(encoding="utf-8").partition(UNRELEASED)
    if not rest.partition("## [")[0].strip():
        raise ValueError(MSG_NOTHING_UNRELEASED.format(path=changelog))
    return f"{head}## [{version}]\n\nThe data files are those of {data_version}.\n{rest}"


def release_code(asked: str | None = None) -> str:
    """Set the version in every file that names it, together, and return it: ``asked``, or the next patch."""
    before = shipped(DATA)
    version = release_version(asked, before)
    versioned = {
        PYPROJECT: with_version(PYPROJECT, version),
        LOCK: with_lock_version(LOCK, version),
        CHANGELOG: with_release(CHANGELOG, version, before["version"]),
        DATA / DATA_DRIVEN_MANIFEST_FILE: json.dumps({**before, "version": version}, indent=2) + "\n",
    }
    with TemporaryDirectory(dir=DATA.parent) as temporary:
        staged = Path(temporary)
        outputs = [(staged / destination.name, destination) for destination in versioned]
        for artifact, destination in outputs:
            artifact.write_text(versioned[destination], encoding="utf-8")
        publish(outputs, backup(outputs, staged))
    return version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", help="the release's version, x.y.z; the next patch above the shipped one if empty")
    args = parser.parse_args()
    try:
        version = release_code(args.version or None)
    except ValueError as exc:
        print(f"code-release: {exc}", file=sys.stderr)
        return 1
    print(f"data-driven router {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
