"""The import takes a delivered method table: checked as the router checks it, copied as is, named by checksum."""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from scripts import import_release as importer
from scripts.release_files import METHOD_FILE
from tests import test_lookup_release as delivery_fixtures

release = delivery_fixtures.release
SHIPPED = resources.files("webrouter_data_driven").joinpath("data")
BROWSE = {
    "arm": "browser-use.browse@medium",
    "method": "browse",
    "provider": "browser-use",
    "effort": None,
    "mode": None,
    "quality": 0.8,
    "cost": 0.07,
    "cost_p90": 0.12,
    "latency": 44.5,
}
SEARCH = {
    "arm": "brave.search@base",
    "method": "search",
    "provider": "brave",
    "effort": None,
    "mode": None,
    "quality": 0.57,
    "cost": 0.005,
    "latency": 0.61,
}


def _delivered(tmp_path: Path, *rows: dict[str, Any], measured: Any = "WebBench") -> Path:
    path = tmp_path / "delivered_method_table.json"
    path.write_text(json.dumps({"measured": measured, "rows": list(rows)}, indent=2) + "\n", encoding="utf-8")
    return path


def _manifest(output: Path) -> dict[str, Any]:
    return dict(json.loads((output / importer.DATA_DRIVEN_MANIFEST_FILE).read_bytes()))


def _release_bytes(output: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in output.iterdir()}


def test_a_delivered_method_table_is_published_as_delivered_and_named_by_checksum(
    release: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    source, output, _ = release
    methods = _delivered(tmp_path, SEARCH, BROWSE)
    assert importer.import_release(source, "0.1.1", [], methods=methods) == []
    written = (output / METHOD_FILE).read_bytes()
    assert written == methods.read_bytes()
    assert _manifest(output)["method_table"] == {
        "file": METHOD_FILE,
        "sha256": hashlib.sha256(written).hexdigest(),
        "measured": "WebBench",
    }


def test_the_shipped_method_table_imports_as_it_ships(release: tuple[Path, Path, Path], tmp_path: Path) -> None:
    source, output, _ = release
    shipped = tmp_path / "shipped_method_table.json"
    shipped.write_bytes(SHIPPED.joinpath(METHOD_FILE).read_bytes())
    assert importer.import_release(source, "0.1.1", [], methods=shipped) == []
    browse = [row for row in json.loads((output / METHOD_FILE).read_bytes())["rows"] if row["method"] == "browse"]
    assert browse and all(row["cost_p90"] >= row["cost"] for row in browse)


@pytest.mark.parametrize(
    ("rows", "named"),
    [
        ([{key: value for key, value in BROWSE.items() if key != "cost_p90"}], "cost_p90"),
        ([BROWSE | {"cost_p90": 0.01}], "cost_p90"),
        ([SEARCH | {"cost_p90": 0.01}], "cost_p90"),
        ([BROWSE | {"cost_p90": float("nan")}], "cost_p90"),
        ([SEARCH | {"quality": 1.5}], "quality"),
        ([SEARCH, SEARCH], "more than once"),
    ],
)
def test_a_method_table_the_router_would_refuse_stops_the_import(
    rows: list[dict[str, Any]], named: str, release: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    source, output, _ = release
    importer.import_release(source, "0.1.1", [], methods=_delivered(tmp_path, SEARCH, BROWSE))
    before = _release_bytes(output)
    with pytest.raises(ValueError, match=f"method table is not usable.*{named}"):
        importer.import_release(source, "0.1.2", [], methods=_delivered(tmp_path, *rows))
    assert _release_bytes(output) == before


@pytest.mark.parametrize("content", ["[]", '{"rows": []}', '{"measured": "", "rows": []}', '{"measured": "m"}', "{"])
def test_a_method_table_without_its_label_and_rows_stops_the_import(
    content: str, release: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    source, output, _ = release
    methods = tmp_path / "broken.json"
    methods.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="delivered method table needs"):
        importer.import_release(source, "0.1.1", [], methods=methods)
    assert not output.exists() or METHOD_FILE not in _release_bytes(output)


def test_a_changed_method_table_needs_a_higher_release_version(
    release: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    source, output, _ = release
    importer.import_release(source, "0.1.1", [], methods=_delivered(tmp_path, SEARCH, BROWSE))
    importer.import_release(source, "0.1.1", [], methods=_delivered(tmp_path, SEARCH, BROWSE))
    before = _release_bytes(output)
    changed = _delivered(tmp_path, SEARCH, BROWSE | {"cost_p90": 0.13})
    with pytest.raises(ValueError, match=r"method table differs from the shipped one.*higher than '0\.1\.1'"):
        importer.import_release(source, "0.1.1", [], methods=changed)
    assert _release_bytes(output) == before
    assert importer.import_release(source, "0.1.2", [], methods=changed) == []
    assert (_manifest(output)["version"], _manifest(output)["tool_table"]["version"]) == ("0.1.2", "0.1.1")


def test_an_import_with_no_method_table_keeps_the_shipped_one(release: tuple[Path, Path, Path], tmp_path: Path) -> None:
    source, output, _ = release
    importer.import_release(source, "0.1.1", [], methods=_delivered(tmp_path, SEARCH, BROWSE))
    named, written = _manifest(output)["method_table"], (output / METHOD_FILE).read_bytes()
    assert importer.import_release(source, "0.1.1", []) == []
    assert (_manifest(output)["method_table"], (output / METHOD_FILE).read_bytes()) == (named, written)


def test_main_takes_the_method_table(
    release: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, output, _ = release
    methods = _delivered(tmp_path, SEARCH, BROWSE)
    monkeypatch.setattr(importer, "golden_rows", lambda source, model: [])
    argv = ["data-driven-router", "--source", str(source), "--version", "0.1.1", "--methods", str(methods)]
    monkeypatch.setattr(importer.sys, "argv", argv)
    assert importer.main() == 0
    assert (output / METHOD_FILE).read_bytes() == methods.read_bytes()
