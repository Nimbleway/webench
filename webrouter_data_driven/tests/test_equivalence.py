"""The plugin decides as webrouter's built-in data-driven router does, over the golden prompts and #663's configs.

webrouter at the plugin-contract commit is installed as a test dependency. For each golden prompt, each config
and each budget, webrouter builds the request its own built-in router is shown; the built-in answers it in
process and the plugin answers the same request as wire JSON. Both answers are read back from the wire, as
webrouter reads a plugin's, and must be equal field for field. What the plugin describes -- the modes it asks
to be shown and the measured costs it prices with -- must equal the built-in's attributes too.

Two differences are intended. Under a cost budget, with no preference, the plugin runs the best quality for its cost
and the built-in the best the budget covers. The built-in decides the same when asked for ``accurate``, so there the
plugin is asked with it (:func:`_plugins_answer`); ``test_tiers.py`` checks its own choice. And when an extract or
browse has no URL to start from, the plugin runs search and lets the search-or-research model decide, where the
built-in runs search for an extract and research for a browse. So only a replaced browse, or a replaced extract the
model then turned into research, may differ; any other request with no URL must still be equal. ``test_router.py``
checks the plugin's own choice.
Both read this package's data files, so a data release changes the tables both decide on, not the code compared.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from web_router import Budget, RouteDecision, RouteRequest, WebRouter
from web_router.routing.contract import Candidate
from web_router.routing.data_driven import DataDrivenRouter as BuiltIn
from web_router.routing.plugin_router import PluginRouter
from web_router.routing.plugin_testing import _cases
from web_router.routing.registry import register_router, unregister_router
from web_router.routing.wire import decision_from_wire, decision_to_wire, request_from_wire, request_to_wire

from tests.helpers import ALL_BACKENDS, built_in_reads_this_release, clear_keys, set_keys
from webrouter_data_driven import DataDrivenRouter
from webrouter_data_driven.constants import DATA_DRIVEN_LONG_PAGE_USD

GOLDEN = Path(__file__).parent / "data" / "golden.jsonl.gz"
CONFIGS = [{}, {"browse": True}, {"prefer": "cheap"}, {"prefer": "accurate"}]
BUDGETS = [None, Budget(max_cost_usd=0.006), Budget(max_cost_usd=0.5), Budget(time_limit_s=5.0, strict=True)]
NO_URL = "since the call names no URL it may read"
BY_MODEL = "research by the search-or-research model"
SHOWN: list[RouteRequest] = []
pytestmark = pytest.mark.usefixtures(built_in_reads_this_release.__name__)


def _golden() -> list[str]:
    return [json.loads(line)[0] for line in gzip.decompress(GOLDEN.read_bytes()).decode("utf-8").splitlines()]


def _prompts() -> list[str]:
    """The golden prompts a plan takes: webrouter refuses a blank one before any router is asked."""
    return [prompt for prompt in _golden() if prompt.strip()]


def _kit_pool() -> tuple[Candidate, ...]:
    """Every candidate the conformance kit offers, once each."""
    pool = {c.id: c for req in _cases().values() for c in req.candidates}
    return tuple(pool.values())


class Recording(BuiltIn):
    """The built-in router, keeping each request webrouter shows it."""

    def route(self, req: RouteRequest) -> RouteDecision:
        SHOWN.append(req)
        return super().route(req)


@pytest.fixture
def every_backend(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    set_keys(clear_keys(monkeypatch), *ALL_BACKENDS)
    register_router("recording", Recording)
    yield
    unregister_router("recording")
    SHOWN.clear()


def _as_read(decision: RouteDecision) -> RouteDecision:
    return decision_from_wire(decision_to_wire(decision))


def _plugins_answer(config: dict[str, Any], req: RouteRequest) -> RouteDecision:
    """The plugin's decision; under a cost budget with no preference, the one it takes when asked for ``accurate``."""
    asked = config
    if req.budget is not None and req.budget.max_cost_usd is not None and not config.get("prefer"):
        asked = {**config, "prefer": "accurate"}
    answer = decision_from_wire(DataDrivenRouter(**asked).route(request_to_wire(req)))
    return replace(answer, prefer=config.get("prefer") if answer.prefer else answer.prefer)


def _chosen_apart_for_no_url(built_in: RouteDecision, plugin: RouteDecision) -> bool:
    """Whether the two start from different methods by the one intended difference, which each reason names."""
    ours, theirs = built_in.reason or "", plugin.reason or ""
    browse = f"research instead of browse, {NO_URL}" in ours and f"search instead of browse, {NO_URL}" in theirs
    extract = f"search instead of extract, {NO_URL}"
    return browse or (extract in ours and f"{extract}; {BY_MODEL}" in theirs)


@pytest.mark.usefixtures("every_backend")
@pytest.mark.parametrize("config", CONFIGS, ids=json.dumps)
def test_every_golden_prompt_is_decided_the_same(config: dict[str, Any]) -> None:
    prompts, built_in = _prompts(), BuiltIn(**config)
    with WebRouter(router="recording", router_config=config) as router:
        for prompt in prompts:
            router.plan(prompt)
        for budget in BUDGETS[1:]:  # every fourth prompt under each budget keeps the run short
            for prompt in prompts[::4]:
                router.plan(prompt, budget=budget)
    assert len(SHOWN) >= len(prompts), "every plan asked the router"
    assert len({len(req.candidates) for req in SHOWN}) >= 1 and max(len(r.candidates) for r in SHOWN) > 10
    differ = []
    for req in SHOWN:
        ours = _as_read(built_in.route(request_from_wire(request_to_wire(req))))
        theirs = _plugins_answer(config, req)
        if theirs != ours and not _chosen_apart_for_no_url(ours, theirs):
            differ.append(req.prompt)
    assert not differ, f"{len(differ)} of {len(SHOWN)} requests decided differently, first {differ[:3]!r}"


@pytest.mark.parametrize("config", CONFIGS, ids=json.dumps)
def test_every_golden_prompt_blank_too_is_decided_the_same_over_the_kits_candidates(config: dict[str, Any]) -> None:
    built_in, pool = BuiltIn(**config), _kit_pool()
    differ = []
    for budget in BUDGETS:
        for prompt in _golden():
            req = RouteRequest(prompt=prompt, candidates=pool, deadline_s=1.0, budget=budget)
            ours = _as_read(built_in.route(request_from_wire(request_to_wire(req))))
            theirs = _plugins_answer(config, req)
            if theirs != ours and not _chosen_apart_for_no_url(ours, theirs):
                differ.append(prompt)
    assert not differ, f"{len(differ)} prompts decided differently, first {differ[:3]!r}"


@pytest.mark.parametrize(
    ("prompt", "apart"),
    [
        ("log in to gamestop and add a PS5 to the cart", True),
        ("Hi, evaluate why the sky is blue at https://example.com/.\nThen compile everything.", True),
        ("extract the table from https://example.com/prices", False),
        ("latest funding round for Acme", False),
    ],
)
def test_only_a_browse_or_a_researched_extract_with_no_url_may_differ(prompt: str, apart: bool) -> None:
    wire = request_to_wire(RouteRequest(prompt=prompt, candidates=_kit_pool(), deadline_s=1.0))
    ours = _as_read(BuiltIn(browse=True).route(request_from_wire(wire)))
    theirs = decision_from_wire(DataDrivenRouter(browse=True).route(wire))
    assert (theirs != ours, _chosen_apart_for_no_url(ours, theirs)) == (apart, apart)


@pytest.mark.parametrize("config", CONFIGS, ids=json.dumps)
def test_it_describes_the_same_modes_and_costs_but_for_pages_billed_by_length(config: dict[str, Any]) -> None:
    adapted, native = PluginRouter("data-driven", DataDrivenRouter(**config)), BuiltIn(**config)
    by_length = {("extract", backend, None): usd for backend, usd in DATA_DRIVEN_LONG_PAGE_USD.items()}
    assert dict(adapted.measured_costs) == native.measured_costs | by_length  # type: ignore[attr-defined]
    assert {k: tuple(v) for k, v in adapted.extra_modes.items()} == {  # type: ignore[attr-defined]
        k: tuple(v) for k, v in native.extra_modes.items()
    }
    assert (tuple(adapted.route_tools), adapted.route_modes) == (native.route_tools, native.route_modes)  # type: ignore[attr-defined]


@pytest.mark.usefixtures("every_backend")
@pytest.mark.parametrize("config", CONFIGS, ids=json.dumps)
def test_a_plan_through_the_plugin_is_the_built_ins_plan(config: dict[str, Any]) -> None:
    register_router("built-in", BuiltIn)
    try:
        with (
            WebRouter(router="built-in", router_config=config) as ours,
            WebRouter(router="data-driven", router_config=config) as theirs,
        ):
            for prompt in _prompts()[::10]:
                a, b = ours.plan(prompt), theirs.plan(prompt)
                if _chosen_apart_for_no_url(a.decision, b.decision):
                    continue
                assert (b.tool, b.decision.merged, b.decision.reason) == (a.tool, a.decision.merged, a.decision.reason)
    finally:
        unregister_router("built-in")
