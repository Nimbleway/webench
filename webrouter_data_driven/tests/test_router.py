"""The built-in ``data-driven`` router: the method it ranks first, what it holds back, and its release's checks."""

from __future__ import annotations

import time
from typing import Any

import pytest
from web_router import RouteRequest, WebRouter
from web_router.routing.registry import available_routers

from tests.helpers import WireRouter as DataDrivenRouter
from tests.helpers import clear_keys, set_keys
from webrouter_data_driven import table as table_module
from webrouter_data_driven.constants import (
    MSG_DATA_DRIVEN_FEATURES,
    MSG_DATA_DRIVEN_METHODS,
    MSG_DATA_DRIVEN_ROOT,
    MSG_DATA_DRIVEN_ROW_TOTAL,
    MSG_DATA_DRIVEN_ROW_WIDTH,
    MSG_DATA_DRIVEN_TABLE_DEPTH,
)
from webrouter_data_driven.stage2 import Stage2
from webrouter_data_driven.table import ToolTable, shipped_table

URL = "https://example.com/prices"


def _req(prompt: str, urls: tuple[str, ...] = ()) -> RouteRequest:
    return RouteRequest(prompt=prompt, candidates=(), deadline_s=0.05, urls=urls)


def _search_or_research_model_says(monkeypatch: pytest.MonkeyPatch, research: bool) -> None:
    """The model's answer, set here, so a data release that retrains it leaves the code path under test."""
    monkeypatch.setattr(Stage2, "research", lambda self, text: research)


@pytest.mark.parametrize(
    ("prompt", "urls", "tools"),
    [
        ("latest funding round for Acme", (), ["search", "research"]),
        ("compare the pricing plans of the top 5 CRM tools", (), ["research", "search"]),
        (f"extract the table from {URL}", (URL,), ["extract", "search"]),
        (f"extract the table from {URL}", (), ["search"]),
        ("fill the top 10 CRM tools then check out", (), ["search", "research"]),  # an action row, browse held back
    ],
)
def test_it_ranks_the_rows_methods_and_holds_back_browse_and_an_extract_with_no_url(
    prompt: str, urls: tuple[str, ...], tools: list[str]
) -> None:
    assert DataDrivenRouter().route(_req(prompt, urls)).tools == tools


def test_browse_is_ranked_only_by_a_router_built_to() -> None:
    site = "https://www.gamestop.com"
    prompt = f"log in to {site} and add a PS5 to the cart"
    opted, held = (DataDrivenRouter(browse=b).route(_req(prompt, (site,))) for b in (True, False))
    assert (opted.tools, opted.confidence) == (["browse", "extract", "search", "research"], pytest.approx(25 / 29))
    assert (held.tools, held.confidence) == (["extract", "search", "research"], pytest.approx(3 / 29)), (
        "the share of the method ranked first"
    )


def test_a_browse_with_no_url_to_start_from_runs_search(monkeypatch: pytest.MonkeyPatch) -> None:
    _search_or_research_model_says(monkeypatch, research=False)
    decision = DataDrivenRouter(browse=True).route(_req("Search web: city council meeting schedule for next month"))
    assert decision.tools == ["search", "research"]
    assert (decision.reason or "").endswith("search instead of browse, since the call names no URL it may read")


def test_a_browse_with_no_url_runs_research_when_the_search_or_research_model_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _search_or_research_model_says(monkeypatch, research=True)
    prompt = (
        "Find the annual report figures for registered security officers over the last five years across every province"
    )
    decision = DataDrivenRouter(browse=True).route(_req(prompt))
    assert decision.tools == ["research", "search"]
    assert (decision.reason or "").endswith(
        "search instead of browse, since the call names no URL it may read; research by the search-or-research model"
    )


@pytest.mark.parametrize("browse", ["false", 1, None])
def test_browse_takes_a_bool_alone(browse: Any) -> None:
    with pytest.raises(ValueError, match="browse=True or browse=False"):
        DataDrivenRouter(browse=browse)


def test_an_extract_with_no_url_it_may_read_runs_search() -> None:
    router = DataDrivenRouter()
    decision = router.route(_req(f"extract the table from {URL}"))
    assert (decision.tools, decision.confidence) == (["search"], 0.0)
    assert decision.reason == (
        f"data-driven {router.version}: extract for verb=extract, url_target=page, plural=no, kw_research=no, "
        "ui_action=no; search instead of extract, since the call names no URL it may read"
    )


def test_an_extract_with_no_url_runs_research_when_the_search_or_research_model_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _search_or_research_model_says(monkeypatch, research=True)
    decision = DataDrivenRouter().route(
        _req("Hi, evaluate why the sky is blue at https://example.com/.\nThen compile everything.")
    )
    assert decision.tools == ["research", "search"]
    assert (decision.reason or "").endswith(
        "search instead of extract, since the call names no URL it may read; research by the search-or-research model"
    )


def test_the_decision_names_the_release_the_row_and_its_share() -> None:
    router = DataDrivenRouter()
    decision = router.route(_req("compare the pricing plans of the top 5 CRM tools"))
    assert decision.reason == f"data-driven {router.version}: research for verb=analyze, url_target=none"
    assert decision.confidence == pytest.approx(34 / 36)


def _table(**changes: Any) -> ToolTable:
    table = {"": [3, 0, 1, 0, 4], "question": [1, 0, 30, 0, 31], "other": [1, 0, 0, 0, 1]}
    fields: dict[str, Any] = {
        "version": "9.9.9",
        "features": ("verb",),
        "labels": ("search", "extract", "research", "browse"),
        "min_count": 20,
        "tables": ({"": table[""]}, {key: row for key, row in table.items() if key}),
    }
    return ToolTable(**{**fields, **changes})


def test_a_row_seen_too_rarely_backs_off_to_the_shorter_key() -> None:
    table = _table()
    assert (table.row("who is it").values, table.row("who is it").counts["research"]) == (("question",), 30)
    rare = table.row("the weather")
    assert (rare.values, rare.counts) == ((), {"search": 3, "extract": 0, "research": 1, "browse": 0})
    assert _table(min_count=1).row("the weather").values == ("other",)


def test_a_request_matching_no_frequent_row_gets_the_overall_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("webrouter_data_driven.router.shipped_table", _table)
    decision = DataDrivenRouter().route(_req("the weather"))
    assert (decision.tools, decision.reason) == (
        ["search", "research"],
        "data-driven 9.9.9: search, the most common method overall",
    )


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"features": ["verb", "mood"]}, MSG_DATA_DRIVEN_FEATURES),
        ({"labels": ["search", "teleport"]}, MSG_DATA_DRIVEN_METHODS),
        ({"tables": [{"": [1, 1]}]}, MSG_DATA_DRIVEN_TABLE_DEPTH),
        ({"tables": []}, MSG_DATA_DRIVEN_TABLE_DEPTH),
        ({"tables": [{"": [1, 1]}, {"other": [1]}]}, MSG_DATA_DRIVEN_ROW_WIDTH),
        ({"tables": [{}, {}]}, MSG_DATA_DRIVEN_ROOT),
        ({"tables": [{"": [0, 0]}, {}]}, MSG_DATA_DRIVEN_ROOT),
        ({"tables": [{"": [1, 1]}, {"question": [1, 20]}]}, MSG_DATA_DRIVEN_ROW_TOTAL),
    ],
)
def test_a_table_this_version_cannot_use_is_refused(change: dict[str, Any], why: str) -> None:
    data = {"features": ["verb"], "labels": ["search"], "min_count": 1, "tables": [{"": [1, 1]}, {}], **change}
    with pytest.raises(ValueError, match=why):
        table_module.checked_table("1.0.0", data)


def test_a_manifest_with_another_schema_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(table_module, "read_release", lambda name: {"schema": 2, "version": "2.0.0"})
    shipped_table.cache_clear()
    try:
        with pytest.raises(ValueError, match=r"schema 2.*reads schema 1"):
            shipped_table()
    finally:
        shipped_table.cache_clear()


def test_the_patterns_stay_fast_on_a_long_prompt() -> None:
    router, start = DataDrivenRouter(), time.perf_counter()
    openers = ("i want to " * 10_000 + "x", "i need to help me to " * 5_000)
    for prompt in (
        "please " * 50_000 + "x",
        "compare " + "a " * 100_000,
        "https://a.example/" + "x/" * 50_000,
        *openers,
    ):
        router.route(_req(prompt))
    # The search-or-research model reads every word, about 5 microseconds each, so these half-megabyte prompts
    # take a second or two; a pattern that backtracked on one would take minutes.
    assert time.perf_counter() - start < 5.0


def test_by_name_it_is_asked_by_plan_and_run_alone() -> None:
    assert "data-driven" in available_routers()
    described = DataDrivenRouter().describe()
    assert (described["route_tools"], described["route_modes"]) == ([], False)
    assert DataDrivenRouter().router_name == "data-driven"


@pytest.mark.parametrize(
    ("prompt", "config", "tool"),
    [
        ("compare A and B across Europe", {}, "research"),
        ("log in to https://www.gamestop.com and add a PS5 to the cart", {"browse": True}, "browse"),
    ],
)
def test_plan_follows_it(prompt: str, config: dict[str, Any], tool: str, monkeypatch: pytest.MonkeyPatch) -> None:
    set_keys(clear_keys(monkeypatch), "exa", "parallel", "tavily", "browser-use")
    with WebRouter(router="data-driven", router_config=config) as router:
        plan = router.plan(prompt)
    assert (plan.tool, plan.decision.router) == (tool, "data-driven")
