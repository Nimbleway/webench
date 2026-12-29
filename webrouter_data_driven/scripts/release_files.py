"""The search-or-research model and the method table a delivery brings, for :mod:`scripts.import_release`.

Each is copied byte for byte, so the checksum the manifest names is the delivered file's own, and checked first
as the router checks it at load: a file the router would refuse is never written.

- The model is ``webrouter/artifacts/router1_stage2.json`` in the delivered folder, beside the tool table, where
  the training code loads it from: :func:`scripts.import_release.golden_rows` replays it.
- The method table is its own file (``METHODS=<file>``): ``measured``, the label routing reasons show, and
  ``rows``, every measured backend and tier. A browse row carries ``cost_p90``, the 90th percentile of its measured
  cost per run, which a budget holds it to; no other row has one. It may also carry ``first``, the arm to try first
  for a method, by method.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from webrouter_data_driven.methods import METHOD_ENTRY, checked_methods
from webrouter_data_driven.stage2 import STAGE2_ENTRY, checked_stage2

STAGE2_FILE = "stage2.json"
METHOD_FILE = "method_table.json"
SOURCE_STAGE2 = Path("webrouter") / "artifacts" / "router1_stage2.json"

MSG_METHODS_SHAPE = (
    "the delivered method table needs an object with `measured`, a non-empty label, and `rows`, a list; {why}"
)
MSG_ENTRY_CHANGED = "the {what} differs from the shipped one, so the release needs a version higher than {shipped!r}"
MSG_STAGED_CHECKSUM = "the staged {entry} file does not match the checksum its manifest names; nothing was published"
WHAT = {STAGE2_ENTRY: "search-or-research model", METHOD_ENTRY: "method table"}


def sha256(content: bytes) -> str:
    """A release file's checksum, as its manifest entry names it."""
    return hashlib.sha256(content).hexdigest()


def matches(path: Path, entry: dict[str, Any]) -> bool:
    """Whether ``path`` holds the file ``entry`` names: the one checksum rule every import path checks by."""
    return path.is_file() and sha256(path.read_bytes()) == entry.get("sha256")


def stage2_entry(content: bytes) -> dict[str, Any]:
    """The manifest's entry for a delivered model, checked as the router checks it.

    Raises:
        ReleaseError: for a model the router would refuse.
    """
    model = checked_stage2(json.loads(content))
    return {"file": STAGE2_FILE, "sha256": sha256(content), "features": len(model.features), "terms": len(model.terms)}


def method_entry(content: bytes) -> dict[str, Any]:
    """The manifest's entry for a delivered method table, checked as the router checks it.

    Raises:
        ValueError: for a file that is not a labelled list of rows.
        ReleaseError: for a row the router would refuse, a browse row's ``cost_p90`` among them, or a first choice
            it would refuse.
    """
    try:
        data = json.loads(content)
    except ValueError as exc:
        raise ValueError(MSG_METHODS_SHAPE.format(why=f"it is not JSON ({type(exc).__name__})")) from exc
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError(MSG_METHODS_SHAPE.format(why="it has no `rows` list"))
    if not isinstance(data.get("measured"), str) or not data["measured"]:
        raise ValueError(MSG_METHODS_SHAPE.format(why="it has no `measured` label"))
    checked_methods(data)
    return {"file": METHOD_FILE, "sha256": sha256(content), "measured": data["measured"]}


def delivered(source: Path, methods: Path | None) -> dict[str, tuple[dict[str, Any], bytes]]:
    """The model and method table this import brings, each with its manifest entry and its bytes."""
    found: dict[str, tuple[dict[str, Any], bytes]] = {}
    if (source / SOURCE_STAGE2).is_file():
        content = (source / SOURCE_STAGE2).read_bytes()
        found[STAGE2_ENTRY] = (stage2_entry(content), content)
    if methods is not None:
        content = methods.read_bytes()
        found[METHOD_ENTRY] = (method_entry(content), content)
    return found


def changed(before: dict[str, Any], brought: dict[str, tuple[dict[str, Any], bytes]]) -> list[str]:
    """The entries ``brought`` changes from the shipped release: new, or with another checksum."""
    return [
        name
        for name, (entry, _) in brought.items()
        if not isinstance(before.get(name), dict) or before[name].get("sha256") != entry["sha256"]
    ]


def check_changed_version(before: dict[str, Any], names: list[str], version: str) -> None:
    """Refuse a changed model or method table under the shipped release's version: one version, one set of files."""
    if names and before.get("version") == version:
        raise ValueError(MSG_ENTRY_CHANGED.format(what=WHAT[names[0]], shipped=version))


def staged_json(entry_name: str, entry: dict[str, Any], *folders: Path) -> Any:
    """The file ``entry`` names, from the first of ``folders`` holding it, checked against the entry's checksum."""
    for folder in folders:
        path = folder / entry["file"]
        if path.is_file():
            if not matches(path, entry):
                raise ValueError(MSG_STAGED_CHECKSUM.format(entry=entry_name))
            return json.loads(path.read_bytes())
    raise ValueError(MSG_STAGED_CHECKSUM.format(entry=entry_name))
