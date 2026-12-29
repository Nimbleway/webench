"""A release's named first choice: which calls try the named arm first, and which keep the order they have without it.

Every row, name and number here is made up.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pytest
from web_router import Budget, RouteDecision, RouteRequest
from web_router.routing.contract import Candidate

from tests.helpers import WireRouter
from webrouter_data_driven.methods import MethodTable, checked_rows

FIELDS = ("arm", "method", "provider", "effort", "mode", "quality", "cost", "latency")
ROWS = (
    ("tavily.search@base", "search", "tavily", None, None, 0.80, 0.010, 2.0),
    ("exa.search@base", "search", "exa", None, None, 0.78, 0.004, 1.0),
    ("brave.search@base", "search", "brave", None, None, 0.60, 0.001, 0.5),
    ("you.search@base", "search", "you", None, None, 0.70, 0.008, 3.0),
    ("keenable.search@pro", "search", "keenable", None, "pro", 0.65, 0.009, 2.5),
    ("parallel.research@low", "research", "parallel", "low", None, 0.60, 0.005, 60.0),
    ("parallel.research@medium", "research", "parallel", "medium", None, 0.85, 0.025, 200.0),
    ("nimble.research@high", "research", "nimble", "high", None, 0.88, 0.50, 230.0),
    ("you.research@high", "research", "you", "high", None, 0.70, 0.10, 40.0),
    ("exa.extract@base", "extract", "exa", None, None, 0.90, 0.002, 1.0),
    ("reader.extract@base", "extract", "tavily", None, None, 0.80, 0.004, 2.0),  # an id that doesn't say its provider
)
BACKENDS = {
    "search": ("tavily", "exa", "brave", "you"),
    "research": ("parallel", "nimble", "you"),
    "extract": ("exa", "tavily"),
}
OFFERED = tuple(Candidate(tool=tool, provider=name) for tool, names in BACKENDS.items() for name in names)  # type: ignore[arg-type]
CALLS: dict[str, dict[str, Any]] = {
    "search": {"prompt": "who won the 2022 world cup"},
    "research": {"prompt": "compare the pricing plans of the top 5 CRM tools"},
    "extract": {"prompt": "extract the table from https://example.com/p", "urls": ("https://example.com/p",)},
}

YOU, TAVILY, BRAVE, KEENABLE = "you.search@base", "tavily.search@base", "brave.search@base", "keenable.search@pro"
YOU_HIGH, NIMBLE_HIGH = "you.research@high", "nimble.research@high"
SEARCH_YOU = Candidate(tool="search", provider="you")
SEARCH_KEENABLE = Candidate(tool="search", provider="keenable", mode="pro")

PLAIN = {"search": ["search:exa", "search:tavily", "search:brave"], "research": ["research:parallel@medium"]}
"""What runs with nothing named and no preference: You.com's search is left out, as Exa's is better and cheaper."""
CHEAP_OR_FAST = ["search:brave", "search:exa", "search:tavily"]
BEST_FIRST = ["search:tavily", "search:exa", "search:brave"]
YOU_FIRST = ["search:you", "search:exa", "search:tavily", "search:brave"]
TAVILY_FIRST = ["search:tavily", "search:exa", "search:brave"]
YOU_HIGH_FIRST = ["research:you@high", "research:nimble@high"]

ONE_DOLLAR = Budget(max_cost_usd=1.0)

Decide = Callable[..., RouteDecision]


@pytest.fixture
def decide(monkeypatch: pytest.MonkeyPatch) -> Decide:
    """Ask a router whose release names ``first``; a search with everything offered, unless the call says otherwise."""

    def ask(first: Mapping[str, str], config: Mapping[str, Any] | None = None, **call: Any) -> RouteDecision:
        table = MethodTable("Made-up", checked_rows(dict(zip(FIELDS, row, strict=True)) for row in ROWS), first=first)
        monkeypatch.setattr("webrouter_data_driven.router.shipped_methods", lambda: table)
        request = {"candidates": OFFERED, "deadline_s": 1.0, **CALLS["search"], **call}
        return WireRouter(**(config or {})).route(RouteRequest(**request))

    return ask


def _runs(decision: RouteDecision) -> list[str]:
    """What the decision runs, in order: its candidates, then each named provider with the effort it runs at."""
    efforts = {method: f"@{params['effort']}" for method, params in (decision.params or {}).items()}
    providers = (decision.providers or {}).items()
    named = [f"{method}:{name}{efforts.get(method, '')}" for method, names in providers for name in names]
    return [*(decision.attempts or []), *named]


@pytest.mark.parametrize(
    ("arm", "call", "order"),
    [(YOU, {}, YOU_FIRST), (TAVILY, {}, TAVILY_FIRST), (YOU, {"config": {"optimize_for": "balanced"}}, YOU_FIRST)],
    ids=["left-out-arm", "ranked-arm", "balanced"],
)
def test_with_no_preference_the_named_arm_runs_first_and_the_others_keep_their_order(
    decide: Decide, arm: str, call: dict[str, Any], order: list[str]
) -> None:
    assert _runs(decide({"search": arm}, **call)) == order


@pytest.mark.parametrize(("arm", "order"), [(YOU, YOU_FIRST), (TAVILY, TAVILY_FIRST)])
@pytest.mark.parametrize(
    "call",
    [
        {"prefer": "accurate"},
        {"config": {"optimize_for": "quality"}},
        {"prefer": "accurate", "budget": Budget(time_limit_s=10.0)},
    ],
    ids=["call", "router", "time-limit-only"],
)
def test_accurate_without_a_cost_budget_runs_the_named_arm_first(
    decide: Decide, call: dict[str, Any], arm: str, order: list[str]
) -> None:
    assert _runs(decide({"search": arm}, **call)) == order


@pytest.mark.parametrize(
    ("call", "order"),
    [
        ({"prefer": "cheap"}, CHEAP_OR_FAST),
        ({"config": {"optimize_for": "cost"}}, CHEAP_OR_FAST),
        ({"prefer": "fast"}, CHEAP_OR_FAST),
        ({"config": {"optimize_for": "speed"}}, CHEAP_OR_FAST),
        ({"prefer": "accurate", "budget": ONE_DOLLAR}, BEST_FIRST),
        ({"config": {"optimize_for": "quality"}, "budget": ONE_DOLLAR}, BEST_FIRST),
        ({"budget": ONE_DOLLAR}, BEST_FIRST),
        ({"config": {"optimize_for": "balanced"}, "budget": ONE_DOLLAR}, BEST_FIRST),
        ({"budget": Budget(max_cost_usd=1.0, time_limit_s=10.0)}, BEST_FIRST),
        ({**CALLS["research"], "prefer": "cheap"}, ["research:parallel@low"]),
    ],
    ids=[
        "cheap",
        "cost",
        "fast",
        "speed",
        "accurate-budget",
        "quality-budget",
        "no-preference-budget",
        "balanced-budget",
        "cost-and-time-budget",
        "cheap-research",
    ],
)
def test_cheap_fast_and_every_call_with_a_cost_budget_ignore_the_named_arm(
    decide: Decide, call: dict[str, Any], order: list[str]
) -> None:
    first = {"search": YOU, "research": YOU_HIGH}
    assert _runs(decide(first)) == YOU_FIRST
    assert _runs(decide(first, **CALLS["research"])) == YOU_HIGH_FIRST
    assert _runs(decide(first, **call)) == order


@pytest.mark.parametrize(
    ("arm", "usable", "run", "offered_instead"),
    [
        (YOU, SEARCH_YOU, "search:you", ()),
        (YOU, SEARCH_YOU, "search:you", (Candidate(tool="search", provider="you", measured=False),)),
        (YOU, SEARCH_YOU, "search:you", (Candidate(tool="search", provider="you", mode="fast"),)),
        (KEENABLE, SEARCH_KEENABLE, "search:keenable:pro", (Candidate(tool="search", provider="keenable"),)),
        (YOU_HIGH, Candidate(tool="research", provider="you"), "research:you@high", ()),
    ],
    ids=["not-offered", "not-measured", "only-another-mode", "only-the-default-mode", "research-not-offered"],
)
def test_a_named_arm_the_call_cannot_run_leaves_the_order_as_it_was(
    decide: Decide, arm: str, usable: Candidate, run: str, offered_instead: tuple[Candidate, ...]
) -> None:
    method = usable.tool
    others = tuple(c for c in OFFERED if (c.tool, c.provider) != (method, usable.provider))

    def runs(*named: Candidate) -> list[str]:
        return _runs(decide({method: arm}, **CALLS[method], candidates=(*others, *named)))

    assert runs(usable)[0] == run
    assert runs(*offered_instead) == PLAIN[method]


@pytest.mark.parametrize(
    ("method", "arm", "at_the_limit", "just_under", "named_first"),
    [("search", YOU, 3.0, 2.9, YOU_FIRST), ("research", NIMBLE_HIGH, 230.0, 229.9, ["research:nimble@high"])],
)
def test_the_named_arm_runs_first_at_the_time_limit_and_not_when_it_is_slower_than_that(
    decide: Decide, method: str, arm: str, at_the_limit: float, just_under: float, named_first: list[str]
) -> None:
    def runs(time_limit_s: float) -> list[str]:
        return _runs(decide({method: arm}, **CALLS[method], budget=Budget(time_limit_s=time_limit_s)))

    assert runs(at_the_limit) == named_first
    assert runs(just_under) == PLAIN[method]


@pytest.mark.parametrize(
    ("method", "arm", "run"),
    [
        ("search", YOU, "search:you"),
        ("research", YOU_HIGH, "research:you@high"),
        ("extract", "reader.extract@base", "extract:tavily"),
    ],
)
def test_a_choice_named_for_one_method_leaves_the_other_methods_decisions_equal(
    decide: Decide, method: str, arm: str, run: str
) -> None:
    assert _runs(decide({method: arm}, **CALLS[method]))[0] == run
    others = [call for name, call in CALLS.items() if name != method]
    assert len(others) == 2
    for call in others:
        assert decide({method: arm}, **call) == decide({}, **call)


@pytest.mark.parametrize(
    ("arm", "providers", "effort"),
    [(YOU_HIGH, ["you", "nimble"], "high"), ("parallel.research@low", ["parallel"], "low")],
)
def test_a_named_research_arm_decides_the_first_provider_and_the_effort(
    decide: Decide, arm: str, providers: list[str], effort: str
) -> None:
    decision = decide({"research": arm}, **CALLS["research"])
    assert (decision.providers, decision.params) == ({"research": providers}, {"research": {"effort": effort}})


@pytest.mark.parametrize(
    ("method", "arm", "order"), [("search", YOU, YOU_FIRST), ("research", YOU_HIGH, YOU_HIGH_FIRST)]
)
def test_a_pinned_method_with_an_empty_prompt_and_no_time_to_decide_runs_the_named_arm_first(
    decide: Decide, method: str, arm: str, order: list[str]
) -> None:
    assert _runs(decide({method: arm}, prompt="", deadline_s=0.0, pinned_tool=method)) == order


@pytest.mark.parametrize(
    ("first", "call"),
    [
        ({}, {}),
        ({"search": YOU}, {"prefer": "cheap"}),
        ({"search": BRAVE}, {"prefer": "cheap"}),
        ({"search": TAVILY}, {"prefer": "accurate", "budget": ONE_DOLLAR}),
        ({"search": TAVILY}, {"budget": ONE_DOLLAR}),
        ({"research": YOU_HIGH}, {**CALLS["research"], "prefer": "fast"}),
        ({"search": YOU}, {"budget": Budget(time_limit_s=2.9)}),
        ({"search": YOU}, {"candidates": tuple(c for c in OFFERED if c.provider != "you")}),
        ({"research": YOU_HIGH}, {}),
    ],
    ids=[
        "nothing-named",
        "cheap",
        "cheapest-anyway",
        "best-that-fits-anyway",
        "best-that-fits-anyway-no-preference",
        "fastest-research-anyway",
        "too-slow",
        "not-offered",
        "named-for-another-method",
    ],
)
def test_the_reason_says_first_choice_exactly_when_the_arm_runs_first_because_it_was_named(
    decide: Decide, first: dict[str, str], call: dict[str, Any]
) -> None:
    named = {"search": YOU, "research": YOU_HIGH}
    assert "first choice" in (decide(named).reason or "")
    assert "first choice" in (decide(named, **CALLS["research"]).reason or "")
    assert "first choice" not in (decide(first, **call).reason or "")
