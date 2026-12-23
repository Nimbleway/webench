"""The package as a webrouter router plugin: the contract kit, the entry point, and a runtime free of webrouter."""

from __future__ import annotations

import subprocess
import sys
import time
import tomllib
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import pytest
from web_router import WebRouter
from web_router.routing import registry
from web_router.routing.plugin_router import PluginRouter
from web_router.routing.plugin_testing import check_router_plugin, sample_requests

from webrouter_data_driven import DataDrivenRouter
from webrouter_data_driven.table import read_release

ROOT = Path(__file__).resolve().parent.parent
LATENCY_S = 0.05


@pytest.mark.parametrize(
    "config", [{}, {"browse": True}, {"prefer": "cheap"}, {"prefer": "accurate"}, {"optimize_for": "speed"}]
)
def test_it_meets_the_router_plugin_contract(config: dict[str, Any]) -> None:
    check_router_plugin(DataDrivenRouter, config)


def test_it_is_installed_under_the_name_data_driven() -> None:
    (found,) = [ep for ep in entry_points(group="webrouter.routers") if ep.name == "data-driven"]
    assert found.load() is DataDrivenRouter


def test_choosing_data_driven_routes_through_the_plugin_once_webrouter_ships_none() -> None:
    with WebRouter(router="data-driven") as router:
        assert isinstance(router._owned_router, PluginRouter)  # the conftest took the built-in out
        assert router.plan("compare EV battery chemistries in depth").decision.router == "data-driven"


def test_while_webrouter_still_ships_its_own_that_one_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()  # the conftest's patch: webrouter as released, with its built-in
    assert registry.is_builtin("data-driven") and not registry.is_plugin("data-driven")


def test_routing_never_imports_webrouter() -> None:
    code = (
        "import sys; from webrouter_data_driven import DataDrivenRouter as R; r = R(); r.describe();"
        "r.route({'schema': 1, 'prompt': 'who won', 'candidates': [{'tool': 'search', 'provider': 'exa'}]});"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('web_router', 'pydantic', 'httpx')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_it_answers_each_sample_request_well_inside_the_contracts_default_timeout() -> None:
    router, samples = DataDrivenRouter(), list(sample_requests().values())
    router.route(samples[0])  # the first call reads the release
    took = []
    for _ in range(20):
        for wire in samples:
            start = time.perf_counter()
            router.route(wire)
            took.append(time.perf_counter() - start)
    assert "timeout_s" not in router.describe() and max(took) < LATENCY_S


def test_the_package_version_is_the_data_release_it_ships() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["version"] == read_release("manifest.json")["version"] == DataDrivenRouter().describe()["version"]
    assert project["dependencies"] == [], "the runtime is the standard library alone"
