"""A release's named first choice, call by call: what the other arms do, which goals and budgets it obeys, for every
method, and what the reason says when the named arm would have run first anyway.

Every row, name and number here is made up.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pytest
from web_router import Budget, RouteDecision, RouteRequest
from web_router.routing.contract import Candidate
from web_router.routing.wire import decision_from_wire, request_to_wire

from tests.helpers import WireRouter
from webrouter_data_driven.methods import MethodTable, checked_rows

FIELDS = ("arm", "method", "provider", "effort", "mode", "quality", "cost", "latency")
ROWS: tuple[tuple[Any, ...], ...] = (
    ("tavily.search@base", "search", "tavily", None, None, 0.82, 0.012, 2.0),  # the best quality
    ("exa.search@base", "search", "exa", None, None, 0.78, 0.006, 1.5),  # near the best, for half the cost
    ("linkup.search@base", "search", "linkup", None, None, 0.76, 0.007, 3.0),  # worse and dearer than Exa's alone
    ("brave.search@base", "search", "brave", None, None, 0.74, 0.002, 0.9),
    ("keenable.search@base", "search", "keenable", None, None, 0.70, 0.003, 2.5),  # worse and dearer than Brave's alone
    ("you.search@base", "search", "you", None, None, 0.55, 0.001, 0.8),  # the cheapest
    ("firecrawl.search@base", "search", "firecrawl", None, None, 0.50, 0.004, 0.3),  # the fastest
    ("nimble.research@high", "research", "nimble", "high", None, 0.90, 0.60, 400.0),
    ("parallel.research@medium", "research", "parallel", "medium", None, 0.87, 0.040, 180.0),
    ("exa.research@medium", "research", "exa", "medium", None, 0.70, 0.030, 150.0),
    ("you.research@high", "research", "you", "high", None, 0.75, 0.12, 90.0),
    ("tavily.research@high", "research", "tavily", "high", None, 0.60, 0.030, 100.0),
    ("parallel.research@low", "research", "parallel", "low", None, 0.55, 0.004, 70.0),
    ("you.research@low", "research", "you", "low", None, 0.50, 0.010, 20.0),
    ("tavily.extract@base", "extract", "tavily", None, None, 0.92, 0.009, 2.5),
    ("exa.extract@base", "extract", "exa", None, None, 0.88, 0.003, 1.2),
    ("firecrawl.extract@base", "extract", "firecrawl", None, None, 0.75, 0.005, 2.0),
    ("jina.extract@base", "extract", "jina", None, None, 0.60, 0.001, 1.8),
    ("nimble.extract@base", "extract", "nimble", None, None, 0.50, 0.002, 0.6),
    ("steel.browse@base", "browse", "steel", None, None, 0.80, 0.20, 50.0),
    ("browser-use.browse@lite", "browse", "browser-use", None, "lite", 0.77, 0.06, 40.0),
    ("hyperbrowser.browse@base", "browse", "hyperbrowser", None, None, 0.60, 0.09, 90.0),
    ("browserbase.browse@base", "browse", "browserbase", None, None, 0.55, 0.03, 45.0),
)
COST_P90 = {"steel": 0.30, "browser-use": 0.10, "hyperbrowser": 0.12, "browserbase": 0.05}
OFFERED = tuple(dict.fromkeys(Candidate(tool=row[1], provider=row[2], mode=row[4]) for row in ROWS))

SHOP = "https://shop.example.com"
PAGE = "https://example.com/p"
CALLS: dict[str, dict[str, Any]] = {
    "search": {"prompt": "who won the 2022 world cup", "pinned_tool": "search"},
    "research": {"prompt": "compare the pricing plans of the top 5 CRM tools", "pinned_tool": "research"},
    "extract": {"prompt": f"extract the table from {PAGE}", "urls": (PAGE,), "pinned_tool": "extract"},
    "browse": {"prompt": f"log in to {SHOP} and add a lamp to the cart", "urls": (SHOP,)},
}

PLAIN = {
    "search": ["search:exa", "search:tavily", "search:brave", "search:you"],
    "research": ["research:parallel@medium", "research:exa@medium"],
    "extract": ["extract:exa", "extract:tavily", "extract:jina"],
    "browse": ["browse:browser-use:lite", "browse:steel", "browse:browserbase"],
}
"""What runs with nothing named, no cost budget, and no preference or "accurate"."""
LINKUP_FIRST = ["search:linkup", "search:exa", "search:tavily", "search:brave", "search:you"]
CHEAPEST_FIRST = ["search:you", "search:brave", "search:exa", "search:tavily"]
STEEL_FIRST = ["browse:steel", "browse:browser-use:lite", "browse:browserbase"]
FASTEST_FIRST = ["search:firecrawl", "search:you", "search:brave", "search:exa", "search:tavily"]

LINKUP, YOU_HIGH = "linkup.search@base", "you.research@high"
FIRECRAWL, HYPERBROWSER, STEEL = "firecrawl.extract@base", "hyperbrowser.browse@base", "steel.browse@base"

AMPLE = Budget(max_cost_usd=20.0)
"""A cost budget every arm fits many times over, so only its being there can change an order."""
TIME_ONLY = Budget(time_limit_s=1000.0)

Decide = Callable[..., RouteDecision]


@pytest.fixture
def decide(monkeypatch: pytest.MonkeyPatch) -> Decide:
    """Ask a router whose release names ``first`` for one method's call, with every measured backend offered.

    ``own_goal`` is the request's own ``optimize_for``. The installed webrouter's ``RouteRequest`` has no such field,
    so it is added to the request as sent, which is where a webrouter that has it puts it.
    """

    def ask(
        first: Mapping[str, str],
        method: str = "search",
        config: Mapping[str, Any] | None = None,
        own_goal: str | None = None,
        **call: Any,
    ) -> RouteDecision:
        rows = [dict(zip(FIELDS, row, strict=True)) for row in ROWS]
        priced = [row | ({"cost_p90": COST_P90[row["provider"]]} if row["method"] == "browse" else {}) for row in rows]
        table = MethodTable("Made-up", checked_rows(priced), first=first)
        monkeypatch.setattr("webrouter_data_driven.router.shipped_methods", lambda: table)
        request = RouteRequest(**{"candidates": OFFERED, "deadline_s": 1.0, **CALLS[method], **call})
        router = WireRouter(**{"browse": method == "browse", **(config or {})})
        if own_goal is None:
            return router.route(request)
        return decision_from_wire(router.plugin.route({**request_to_wire(request), "optimize_for": own_goal}))

    return ask


def _runs(decision: RouteDecision) -> list[str]:
    """What the decision runs, in order: its candidates, then each named provider with the effort it runs at."""
    efforts = {method: f"@{params['effort']}" for method, params in (decision.params or {}).items()}
    providers = (decision.providers or {}).items()
    named = [f"{method}:{name}{efforts.get(method, '')}" for method, names in providers for name in names]
    return [*(decision.attempts or []), *named]


@pytest.mark.parametrize("prefer", [None, "accurate"])
@pytest.mark.parametrize(
    ("arm", "order"),
    [
        ("tavily.search@base", ["search:tavily", "search:exa", "search:brave", "search:you"]),
        ("exa.search@base", ["search:exa", "search:tavily", "search:brave", "search:you"]),
        ("brave.search@base", ["search:brave", "search:exa", "search:tavily", "search:you"]),
    ],
    ids=["best-the-others-are-measured-against", "first-anyway-and-keeps-linkup-out", "keeps-keenable-out"],
)
def test_the_other_arms_keep_the_order_they_have_with_the_named_arm_among_them(
    decide: Decide, arm: str, order: list[str], prefer: str | None
) -> None:
    """Ordered again without the named arm, Brave's would pass Exa's, or an arm only the named one beats would run."""
    assert _runs(decide({}, prefer=prefer)) == ["search:exa", "search:tavily", "search:brave", "search:you"]
    assert _runs(decide({"search": arm}, prefer=prefer)) == order


@pytest.mark.parametrize(
    ("arm", "call", "plain", "order"),
    [
        (HYPERBROWSER, {}, PLAIN["browse"], ["browse:hyperbrowser", *PLAIN["browse"]]),
        (STEEL, {}, PLAIN["browse"], STEEL_FIRST),
        (HYPERBROWSER, {"prefer": "accurate"}, PLAIN["browse"], ["browse:hyperbrowser", *PLAIN["browse"]]),
        (HYPERBROWSER, {"pinned_tool": "browse"}, PLAIN["browse"], ["browse:hyperbrowser", *PLAIN["browse"]]),
        (HYPERBROWSER, {"budget": AMPLE}, STEEL_FIRST, STEEL_FIRST),
        (HYPERBROWSER, {"budget": AMPLE, "prefer": "accurate"}, STEEL_FIRST, STEEL_FIRST),
    ],
    ids=["left-out-arm", "ranked-arm", "accurate", "pinned", "cost-budget", "accurate-cost-budget"],
)
def test_a_named_browse_arm_runs_first_without_a_cost_budget_and_is_ignored_with_one(
    decide: Decide, arm: str, call: dict[str, Any], plain: list[str], order: list[str]
) -> None:
    assert _runs(decide({}, "browse", **call)) == plain
    assert _runs(decide({"browse": arm}, "browse", **call)) == order


@pytest.mark.parametrize(
    ("method", "arm", "call", "order"),
    [
        ("research", YOU_HIGH, {"budget": AMPLE}, ["research:nimble@high"]),
        ("research", YOU_HIGH, {"budget": AMPLE, "prefer": "accurate"}, ["research:nimble@high"]),
        ("research", YOU_HIGH, {"prefer": "cheap"}, ["research:parallel@low"]),
        ("research", YOU_HIGH, {"prefer": "fast"}, ["research:you@low", "research:parallel@low"]),
        ("extract", FIRECRAWL, {"budget": AMPLE}, ["extract:tavily", "extract:exa", "extract:jina"]),
        (
            "extract",
            FIRECRAWL,
            {"budget": AMPLE, "prefer": "accurate"},
            ["extract:tavily", "extract:exa", "extract:jina"],
        ),
        ("extract", FIRECRAWL, {"prefer": "cheap"}, ["extract:jina", "extract:exa", "extract:tavily"]),
        ("extract", FIRECRAWL, {"prefer": "fast"}, ["extract:nimble", "extract:exa", "extract:tavily"]),
    ],
    ids=[
        f"{method}-{call}"
        for method in ("research", "extract")
        for call in ("cost-budget", "accurate-cost-budget", "cheap", "fast")
    ],
)
def test_research_and_extract_ignore_the_named_arm_with_a_cost_budget_or_when_the_call_prefers_cheap_or_fast(
    decide: Decide, method: str, arm: str, call: dict[str, Any], order: list[str]
) -> None:
    named_run = {"research": "research:you@high", "extract": "extract:firecrawl"}[method]
    assert _runs(decide({method: arm}, method))[0] == named_run, "the choice applies to the call without them"
    assert _runs(decide({method: arm}, method, **call)) == order


@pytest.mark.parametrize("budget", [None, TIME_ONLY], ids=["no-budget", "time-limit-only"])
@pytest.mark.parametrize(
    ("method", "arm", "order"),
    [
        ("research", YOU_HIGH, ["research:you@high", "research:nimble@high"]),
        ("extract", FIRECRAWL, ["extract:firecrawl", "extract:exa", "extract:tavily", "extract:jina"]),
    ],
    ids=["research", "extract"],
)
def test_accurate_research_and_extract_without_a_cost_budget_run_the_named_arm_first(
    decide: Decide, method: str, arm: str, order: list[str], budget: Budget | None
) -> None:
    assert _runs(decide({}, method, prefer="accurate", budget=budget)) == PLAIN[method]
    assert _runs(decide({method: arm}, method, prefer="accurate", budget=budget)) == order


@pytest.mark.parametrize(
    ("router_goal", "own_goal", "order"),
    [
        (None, "balanced", LINKUP_FIRST),
        (None, "quality", LINKUP_FIRST),
        (None, "cost", CHEAPEST_FIRST),
        (None, "speed", FASTEST_FIRST),
        ("cost", "balanced", LINKUP_FIRST),
        ("speed", "quality", LINKUP_FIRST),
        ("quality", "cost", CHEAPEST_FIRST),
        ("balanced", "speed", FASTEST_FIRST),
    ],
)
def test_a_requests_own_goal_decides_whether_the_named_arm_runs_first_whatever_the_routers_goal(
    decide: Decide, router_goal: str | None, own_goal: str, order: list[str]
) -> None:
    config = {"optimize_for": router_goal}
    assert _runs(decide({"search": LINKUP}, config=config, own_goal=own_goal)) == order


@pytest.mark.parametrize(
    ("method", "arm", "call", "run", "says"),
    [
        ("search", "exa.search@base", {}, "search:exa", True),
        ("search", "exa.search@base", {"prefer": "accurate"}, "search:exa", True),
        ("research", "parallel.research@medium", {}, "research:parallel@medium", True),
        ("extract", "exa.extract@base", {}, "extract:exa", True),
        ("browse", "browser-use.browse@lite", {}, "browse:browser-use:lite", True),
        ("search", "tavily.search@base", {"budget": AMPLE}, "search:tavily", False),
        ("search", "firecrawl.search@base", {"prefer": "fast"}, "search:firecrawl", False),
        ("research", "nimble.research@high", {"budget": AMPLE, "prefer": "accurate"}, "research:nimble@high", False),
        ("extract", "jina.extract@base", {"prefer": "cheap"}, "extract:jina", False),
        ("browse", STEEL, {"budget": AMPLE}, "browse:steel", False),
    ],
    ids=[
        "search",
        "accurate-search",
        "research",
        "extract",
        "browse",
        "search-cost-budget",
        "fast-search",
        "accurate-research-cost-budget",
        "cheap-extract",
        "browse-cost-budget",
    ],
)
def test_the_reason_of_an_arm_that_runs_first_anyway_says_first_choice_only_when_the_choice_applies(
    decide: Decide, method: str, arm: str, call: dict[str, Any], run: str, says: bool
) -> None:
    plain, named = decide({}, method, **call), decide({method: arm}, method, **call)
    assert _runs(plain)[0] == run
    assert _runs(named) == _runs(plain)
    assert "first choice" not in (plain.reason or "")
    assert ("first choice" in (named.reason or "")) is says
