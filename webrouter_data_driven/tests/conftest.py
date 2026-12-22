"""Every test sees webrouter as it will be once its built-in data-driven router is gone.

webrouter resolves a router name to its own built-ins before installed plugins, so while it still ships
``data-driven`` the plugin is never asked by that name. Taking the built-in out of the table here makes
``WebRouter(router="data-driven")`` load this package through its ``webrouter.routers`` entry point.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from web_router.routing import registry


@pytest.fixture(autouse=True)
def plugin_serves_data_driven(monkeypatch: pytest.MonkeyPatch) -> None:
    builtins = {name: factory for name, factory in registry._BUILTIN_ROUTERS.items() if name != "data-driven"}
    monkeypatch.setattr(registry, "_BUILTIN_ROUTERS", builtins)


@pytest.fixture(autouse=True)
def importer_sets_a_copys_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A test running the importer's ``main`` sets the version of a copy of pyproject.toml, never the real one."""
    import scripts.import_release as importer

    copy = tmp_path / "pyproject.toml"
    copy.write_bytes(importer.PYPROJECT.read_bytes())
    monkeypatch.setattr(importer, "PYPROJECT", copy)
    return copy
