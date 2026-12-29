"""A method table's file that a router can't use is refused whole, also when an import only keeps it.

Every row, name and number here is made up.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import import_release as importer
from tests import test_lookup_release as delivery_fixtures
from tests.lookup_helpers import lookup, row
from webrouter_data_driven.constants import DATA_DRIVEN_MANIFEST_FILE
from webrouter_data_driven.errors import ReleaseError
from webrouter_data_driven.methods import checked_methods

release = delivery_fixtures.release

FIELDS = ("arm", "method", "provider", "effort", "quality", "cost", "latency")
ROWS = (
    ("you.search@base", "search", "you", None, 0.70, 0.008, 3.0),
    ("tavily.search@base", "search", "tavily", None, 0.80, 0.010, 2.0),
    ("nimble.research@high", "research", "nimble", "high", 0.88, 0.50, 230.0),
    ("exa.extract@base", "extract", "exa", None, 0.90, 0.002, 1.0),
    ("steel.browse@base", "browse", "steel", None, 0.75, 0.07, 44.5),
)
METHOD_FILE = "method_table.json"


def _method_table(**fields: Any) -> dict[str, Any]:
    """A good method table's file with ``fields`` over it."""
    rows = [dict(zip(FIELDS, values, strict=True)) | {"mode": None} for values in ROWS]
    priced = [made | ({"cost_p90": 0.12} if made["method"] == "browse" else {}) for made in rows]
    return {"measured": "Made-up", "rows": priced, **fields}


@pytest.mark.parametrize("position", [0, 1, 2], ids=["first", "middle", "last"])
@pytest.mark.parametrize(
    ("bad", "good"),
    [
        (("search", "acme@base"), {"extract": "exa.extract@base", "browse": "steel.browse@base"}),
        (("research", "tavily.search@base"), {"search": "you.search@base", "extract": "exa.extract@base"}),
        (("answer", "tavily.search@base"), {"search": "you.search@base", "browse": "steel.browse@base"}),
    ],
    ids=["arm-of-no-row", "arm-of-another-method", "unknown-method"],
)
def test_one_bad_first_choice_refuses_the_file_wherever_it_stands_among_good_ones(
    bad: tuple[str, str], good: dict[str, str], position: int
) -> None:
    assert checked_methods(_method_table(first=good)).first == good
    entries = [*good.items()]
    entries.insert(position, bad)
    with pytest.raises(ReleaseError) as refused:
        checked_methods(_method_table(first=dict(entries)))
    method, arm = bad
    assert method in str(refused.value)
    assert arm in str(refused.value)


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("measured", {}),
        ("measured", {"measured": ""}),
        ("measured", {"measured": None}),
        ("measured", {"measured": 7}),
        ("measured", {"measured": ["Made-up"]}),
        ("rows", {}),
        ("rows", {"rows": None}),
        ("rows", {"rows": 7}),
        ("rows", {"rows": ""}),
        ("rows", {"rows": "you.search@base"}),
        ("rows", {"rows": {}}),
        ("rows", {"rows": {"you.search@base": {"method": "search"}}}),
    ],
    ids=[
        "no-measured",
        "empty-measured",
        "null-measured",
        "number-measured",
        "list-measured",
        "no-rows",
        "null-rows",
        "number-rows",
        "empty-text-rows",
        "text-rows",
        "empty-object-rows",
        "object-rows",
    ],
)
def test_a_file_without_a_label_or_a_list_of_rows_is_refused_naming_the_field(
    field: str, change: dict[str, Any]
) -> None:
    good = _method_table()
    assert checked_methods(good).measured == "Made-up"
    without = {name: value for name, value in good.items() if name != field}
    with pytest.raises(ReleaseError, match=rf"\b{field}\b"):
        checked_methods({**without, **change})


def _ship_methods(output: Path, first: Any) -> tuple[bytes, dict[str, str]]:
    """Put a method table naming ``first`` in the shipped release, under its right checksum: its bytes and its entry."""
    content = json.dumps(_method_table(first=first)).encode()
    entry = {"file": METHOD_FILE, "sha256": hashlib.sha256(content).hexdigest(), "measured": "Made-up"}
    manifest = _manifest(output) | {"method_table": entry}
    (output / METHOD_FILE).write_bytes(content)
    (output / DATA_DRIVEN_MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    return content, entry


def _manifest(output: Path) -> dict[str, Any]:
    return dict(json.loads((output / DATA_DRIVEN_MANIFEST_FILE).read_bytes()))


@pytest.mark.parametrize("brings_a_lookup", [True, False], ids=["new-provider-table", "nothing-new"])
@pytest.mark.parametrize(
    "bad_first",
    [
        {"search": "acme.search@base"},
        {"search": "you.search@base", "research": "tavily.search@base"},
        {"answer": "you.search@base"},
        [],
    ],
    ids=["arm-of-no-row", "second-arm-of-another-method", "unknown-method", "not-an-object"],
)
def test_an_import_keeps_a_method_table_with_a_good_first_choice_and_refuses_to_keep_one_with_a_bad_one(
    release: tuple[Path, Path, Path], bad_first: Any, brings_a_lookup: bool
) -> None:
    source, output, table = release
    importer.import_release(source, "0.1.1", [], table)

    def bring_the_next(version: str) -> list[str]:
        """Import with no method table: a new provider table as ``version``, or the shipped release again."""
        if not brings_a_lookup:
            return importer.import_release(source, "0.1.1", [])
        table.write_text(json.dumps(lookup(row("brave")) | {"version": f"for {version}"}), encoding="utf-8")
        return importer.import_release(source, version, [], table)

    content, entry = _ship_methods(output, {"search": "you.search@base", "browse": "steel.browse@base"})
    bring_the_next("0.1.2")
    assert _manifest(output)["version"] == ("0.1.2" if brings_a_lookup else "0.1.1")
    assert (output / METHOD_FILE).read_bytes() == content
    assert _manifest(output)["method_table"] == entry

    _ship_methods(output, bad_first)
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    assert METHOD_FILE in before
    with pytest.raises(ReleaseError):
        bring_the_next("0.1.3")
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
