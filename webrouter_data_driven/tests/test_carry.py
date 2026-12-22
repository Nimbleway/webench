"""An import keeps the shipped files a delivery does not bring, and cannot carry a changed one under its checksum."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import import_release as importer
from scripts.release_manifest import PROVIDER_FILE
from tests import test_lookup_release as delivery_fixtures

release = delivery_fixtures.release


def test_a_changed_carried_provider_file_stops_publication(release: tuple[Path, Path, Path]) -> None:
    source, output, table = release
    importer.import_release(source, "0.1.1", [], table)
    providers = output / PROVIDER_FILE
    providers.write_bytes(providers.read_bytes() + b" ")
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(ValueError, match="does not match its manifest checksum"):
        importer.import_release(source, "0.1.1", [])
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
    importer.import_release(source, "0.1.1", [], table)
    importer.import_release(source, "0.1.1", [])


def _ship_model(output: Path) -> dict[str, str]:
    """The shipped model's file named in the release's manifest, as a later import finds it."""
    content = delivery_fixtures.SHIPPED.joinpath("stage2.json").read_bytes()
    (output / "stage2.json").write_bytes(content)
    manifest_path = output / importer.DATA_DRIVEN_MANIFEST_FILE
    manifest = json.loads(manifest_path.read_bytes())
    manifest["stage2"] = {"file": "stage2.json", "sha256": hashlib.sha256(content).hexdigest()}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return dict(manifest["stage2"])


def test_an_import_keeps_the_shipped_model_and_method_table(release: tuple[Path, Path, Path]) -> None:
    source, output, table = release
    importer.import_release(source, "0.1.1", [], table)
    named = _ship_model(output)
    importer.import_release(source, "0.1.1", [])
    assert json.loads((output / importer.DATA_DRIVEN_MANIFEST_FILE).read_bytes())["stage2"] == named


def test_a_changed_shipped_model_stops_publication(release: tuple[Path, Path, Path]) -> None:
    source, output, table = release
    importer.import_release(source, "0.1.1", [], table)
    _ship_model(output)
    (output / "stage2.json").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="stage2 file does not match its manifest checksum"):
        importer.import_release(source, "0.1.1", [])


def test_a_staged_provider_file_is_read_back_before_publication(
    release: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider file that differs from the checksum its staged manifest names is never published."""
    source, output, table = release
    importer.import_release(source, "0.1.1", [], table)
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    write = importer.write_release

    def corrupting(*args: Any, **kwargs: Any) -> list[str]:
        written = write(*args, **kwargs)
        staged = kwargs["destination"] / PROVIDER_FILE
        staged.write_bytes(staged.read_bytes() + b" ")
        return written

    monkeypatch.setattr(importer, "write_release", corrupting)
    with pytest.raises(ValueError, match="staged provider_table file does not match"):
        importer.import_release(source, "0.1.1", [], table)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
