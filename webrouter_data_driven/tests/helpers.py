"""What the tests share: the plugin seen through webrouter's wire, and backend keys set by name.

webrouter is a test dependency only. The package never imports it; these helpers do, so the
ported tests can keep asking in webrouter's own types and compare with its built-in router.
"""

from __future__ import annotations

from typing import Any

import pytest
from web_router import RouteDecision, RouteRequest
from web_router.constants import (
    ANSWER_ENV_BY_PROVIDER,
    BROWSE_ENV_BY_PROVIDER,
    ENV_BY_PROVIDER,
    EXTRACT_ENV_BY_PROVIDER,
    RESEARCH_ENV_BY_PROVIDER,
)
from web_router.routing.wire import decision_from_wire, request_to_wire

from webrouter_data_driven import DataDrivenRouter

_TABLES = (ANSWER_ENV_BY_PROVIDER, BROWSE_ENV_BY_PROVIDER, EXTRACT_ENV_BY_PROVIDER, RESEARCH_ENV_BY_PROVIDER)
_ALL_ENV = {var for table in _TABLES for names in table.values() for var in names} | {
    var for var in ENV_BY_PROVIDER.values() if var
}


class WireRouter:
    """The plugin, asked in webrouter's types: each request goes out as wire JSON and the answer comes back read."""

    def __init__(self, **config: Any) -> None:
        self.plugin = DataDrivenRouter(**config)

    def route(self, req: RouteRequest) -> RouteDecision:
        return decision_from_wire(self.plugin.route(request_to_wire(req)))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.plugin, name)


def clear_keys(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Take every backend key out of the environment."""
    for var in _ALL_ENV:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def set_keys(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Give each named backend a test key for every method it serves."""
    for name in names:
        for table in _TABLES:
            for var in table.get(name, ()):
                monkeypatch.setenv(var, "test-key")
        if search_var := ENV_BY_PROVIDER.get(name):
            monkeypatch.setenv(search_var, "test-key")


ALL_BACKENDS = tuple(
    sorted({name for table in _TABLES for name in table} | {n for n, var in ENV_BY_PROVIDER.items() if var})
)
"""Every backend webrouter keys by name: with all of them keyed, a plan offers the router every candidate it has."""
