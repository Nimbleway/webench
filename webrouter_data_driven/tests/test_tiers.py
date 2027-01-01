"""The ``data-driven`` router's method rules and its measured tiers: the search-or-research model, the browse rule,
the best quality for its cost with no budget, the best that fits under one, and the release files behind them."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib import resources
from typing import Any

import pytest
from web_router import RouteRequest
from web_router.routing.attempts import Attempt
from web_router.routing.contract import Budget, Candidate
from web_router.routing.entry_names import candidate_id
from web_router.routing.pricing import attempt_cost, measured_costs
from web_router.types import ResearchRequest

from tests.helpers import WireRouter as DataDrivenRouter
from webrouter_data_driven.methods import checked_row, checked_rows, shipped_methods
from webrouter_data_driven.stage2 import checked_stage2

SHIPPED = resources.files("webrouter_data_driven").joinpath("data")

RESEARCH = "Write a detailed report comparing every major cloud provider's GPU pricing over the past three years"
SITE = "https://www.cpsc.gov/Recalls"
FIND_ON_SITE = f"find the recall for strollers on {SITE}"


def _shown(*methods: str) -> tuple[Candidate, ...]:
    """A candidate for every measured row of ``methods``, at the row's mode."""
    pairs = {(row.method, row.provider, row.mode) for row in shipped_methods().rows if row.method in methods}
    pairs |= {("search", "exa", None)}
    return tuple(Candidate(tool=t, provider=p, mode=m, id=candidate_id(t, p, m)) for t, p, m in sorted(pairs, key=str))


def _req(prompt: str, budget: float | None = None, urls: tuple[str, ...] = (), **kw: Any) -> RouteRequest:
    spend = Budget(max_cost_usd=budget) if budget is not None else None
    return RouteRequest(
        prompt=prompt,
        candidates=_shown("research", "extract", "browse"),
        deadline_s=0.05,
        budget=spend,
        urls=urls,
        **kw,
    )


def test_the_model_turns_a_research_word_on_a_short_ask_into_search() -> None:
    decision = DataDrivenRouter().route(_req("summarize https://example.com/a"))
    assert decision.tools and decision.tools[0] == "search"
    assert "search by the search-or-research model" in (decision.reason or "")


def test_the_browse_rule_needs_a_router_built_with_browse() -> None:
    opted = DataDrivenRouter(browse=True).route(_req(FIND_ON_SITE, urls=(SITE,)))
    held = DataDrivenRouter().route(_req(FIND_ON_SITE, urls=(SITE,)))
    assert opted.tools and opted.tools[0] == "browse" and "by using the site" in (opted.reason or "")
    assert held.tools and held.tools[0] == "extract" and "browse" not in held.tools


def test_with_no_budget_research_runs_the_best_quality_for_its_cost() -> None:
    """The cheapest tier as good as the best within the measures' confidence intervals: not the top tier."""
    decision = DataDrivenRouter().route(_req(RESEARCH))
    assert decision.tools and decision.tools[0] == "research"
    assert (decision.providers, decision.params) == ({"research": ["parallel"]}, {"research": {"effort": "medium"}})
    assert "the cheapest of the best first" in (decision.reason or "")


def test_with_no_budget_research_does_not_land_on_the_top_quality_tier() -> None:
    """Nimble at ``effort="high"`` measured best, at $0.50 a call; a tier within its confidence interval costs less."""
    top = max(shipped_methods().of("research"), key=lambda row: row.point.quality)
    assert (top.provider, top.effort) == ("nimble", "high")
    decision = DataDrivenRouter().route(_req(RESEARCH))
    assert decision.providers is not None and decision.params is not None
    assert (decision.providers["research"][0], decision.params["research"]["effort"]) != ("nimble", "high")


@pytest.mark.parametrize(("budget", "providers"), [(0.2, ["parallel"]), (1.0, ["nimble", "parallel"])])
def test_a_budgeted_research_call_still_runs_the_best_quality_that_fits(budget: float, providers: list[str]) -> None:
    decision = DataDrivenRouter().route(_req(RESEARCH, budget=budget))
    assert (decision.providers, decision.params) == ({"research": providers}, {"research": {"effort": "high"}})


def test_under_a_budget_research_runs_the_best_quality_that_fits() -> None:
    decision = DataDrivenRouter().route(_req(RESEARCH, budget=0.2))
    assert (decision.providers, decision.params) == ({"research": ["parallel"]}, {"research": {"effort": "high"}})
    assert "best measured quality that fits the budget left" in (decision.reason or "")


@pytest.mark.parametrize("prefer", [None, "accurate"])
def test_under_a_budget_the_reason_names_the_best_that_fits_with_or_without_accurate(prefer: str | None) -> None:
    decision = DataDrivenRouter().route(_req(RESEARCH, budget=0.2, prefer=prefer))
    assert (decision.providers, decision.params) == ({"research": ["parallel"]}, {"research": {"effort": "high"}})
    assert "best measured quality that fits the budget left" in (decision.reason or "")
    assert "the cheapest of the best first" not in (decision.reason or "")


def test_a_research_call_over_half_the_budget_left_runs_search() -> None:
    cheapest = min(row.cost for row in shipped_methods().of("research"))
    decision = DataDrivenRouter().route(_req(RESEARCH, budget=cheapest * 1.5))
    assert decision.tools and decision.tools[0] == "search"
    assert "research" not in decision.tools
    assert "instead of research" in (decision.reason or "")


def test_the_half_budget_check_reads_only_the_tiers_the_call_can_run() -> None:
    rows = shipped_methods().of("research")
    cheapest = min(rows, key=lambda row: row.cost)
    others = [row for row in rows if row.provider != cheapest.provider]
    budget = min(row.cost for row in others) * 1.5  # the cheapest tier fits under half; no other backend's does
    req = _req(RESEARCH, budget=budget)
    without = tuple(c for c in req.candidates if c.tool != "research" or c.provider != cheapest.provider)
    decision = DataDrivenRouter().route(replace(req, candidates=without))
    assert decision.tools and decision.tools[0] == "search"
    assert "instead of research" in (decision.reason or "")


def test_the_half_budget_check_leaves_out_tiers_too_slow_for_the_time_limit() -> None:
    req = replace(_req(RESEARCH), budget=Budget(max_cost_usd=0.014, time_limit_s=100))
    decision = DataDrivenRouter().route(req)  # parallel low ($0.005) takes 134s; the cheapest that fits is $0.00824
    assert decision.tools and decision.tools[0] == "search"
    assert "instead of research" in (decision.reason or "")


def _research_on(**est_cost_usd: float | None) -> RouteRequest:
    """A budgeted research call shown these backends at web-router's estimates."""
    backends = (
        Candidate(tool="research", provider=name, est_cost_usd=cost, id=f"research:{name}")
        for name, cost in est_cost_usd.items()
    )
    return replace(_req(RESEARCH, budget=0.5), candidates=(*_shown("extract"), *backends))


@pytest.mark.parametrize(("est_cost_usd", "runs"), [(None, "research"), (0.25, "research"), (0.26, "search")], ids=str)
def test_a_backend_no_row_measured_is_held_to_half_the_budget_at_its_estimate(
    est_cost_usd: float | None, runs: str
) -> None:
    decision = DataDrivenRouter().route(_research_on(unmeasured=est_cost_usd))
    assert decision.tools and decision.tools[0] == runs
    assert decision.providers is None and decision.params is None, "no row ranks it, so webrouter's own order runs it"


@pytest.mark.parametrize(("est_cost_usd", "runs"), [(None, "search"), (0.0, "research")], ids=str)
def test_the_cheapest_backend_decides_whether_a_row_measured_it_or_not(est_cost_usd: float | None, runs: str) -> None:
    cheapest = min(shipped_methods().of("research"), key=lambda row: row.cost)
    req = replace(
        _research_on(**{"unmeasured": est_cost_usd, cheapest.provider: 0.0}),  # a measured one costs what its row says
        budget=Budget(max_cost_usd=cheapest.cost * 1.5),
    )
    decision = DataDrivenRouter().route(req)
    assert decision.tools and decision.tools[0] == runs


@pytest.mark.parametrize(("share", "runs"), [(0.6, "extract"), (0.4, "browse")])
def test_a_measured_mode_pinned_in_the_chain_is_priced_and_run_by_its_row(share: float, runs: str) -> None:
    """web-router names it by its whole chain entry, with no mode of its own."""
    row = shipped_methods().of("browse")[0]
    pinned = Candidate(tool="browse", provider=f"{row.provider}:{row.mode}", est_cost_usd=0.0)
    req = replace(
        _req(FIND_ON_SITE, budget=row.budget_cost / share, urls=(SITE,)), candidates=(*_shown("extract"), pinned)
    )
    decision = DataDrivenRouter(browse=True).route(req)
    assert decision.tools and decision.tools[0] == runs
    if runs == "browse":
        assert decision.attempts == [pinned.id]


def test_a_browse_with_no_tier_the_call_can_run_runs_extract() -> None:
    site = "https://www.gamestop.com"
    req = _req(f"log in to {site} and add a PS5 to the cart", budget=0.01, urls=(site,))
    no_browse = tuple(c for c in req.candidates if c.tool != "browse")  # none fits the budget, so none is shown
    decision = DataDrivenRouter(browse=True).route(replace(req, candidates=no_browse))
    assert decision.tools and decision.tools[0] == "extract"
    assert "browse" not in decision.tools, "a rejected browse is not left as a fallback"
    assert "instead of browse" in (decision.reason or "")


def test_the_browse_rule_reads_the_url_browse_would_start_from() -> None:
    page = "https://www.cpsc.gov/Recalls/2026/strollers-recalled-for-fall-hazard-26-114"
    prompt = f"find the recall for strollers on {SITE} using {page}"
    decision = DataDrivenRouter(browse=True).route(_req(prompt, urls=(page,)))
    assert decision.tools and decision.tools[0] == "extract"


def test_a_row_whose_backend_the_call_was_not_shown_is_not_ranked() -> None:
    req = _req(RESEARCH)
    only_you = tuple(c for c in req.candidates if c.tool != "research" or c.provider == "you")
    decision = DataDrivenRouter().route(RouteRequest(prompt=RESEARCH, candidates=only_you, deadline_s=0.05))
    assert decision.providers == {"research": ["you"]}


def test_browse_tiers_are_tried_as_vendor_modes_with_a_measured_cost() -> None:
    router = DataDrivenRouter(browse=True)
    site = "https://www.gamestop.com"
    decision = router.route(_req(f"log in to {site} and add a PS5 to the cart", urls=(site,)))
    assert decision.tools and decision.tools[0] == "browse"
    assert decision.attempts and decision.attempts[0] == "browse:browser-use:browser-use-claude-sonnet-5"
    assert router.measured_costs[("browse", "browser-use", "browser-use-claude-sonnet-5")] == pytest.approx(0.33)
    assert "browser-use-gemini-flash-lite-latest" in router.extra_modes["browser-use"]


def test_prefer_cheap_runs_the_cheapest_extract_first() -> None:
    decision = DataDrivenRouter(prefer="cheap").route(
        _req("extract the table from https://example.com/p", urls=("https://example.com/p",))
    )
    assert decision.tools and decision.tools[0] == "extract"
    assert decision.providers and decision.providers["extract"][0] == "jina"


@pytest.mark.parametrize(
    "change",
    [{"quality": 1.5}, {"cost": -1}, {"method": "answer"}, {"provider": ""}, {"effort": 3}, {"latency": float("nan")}],
)
def test_a_method_row_this_version_cannot_use_is_refused(change: dict[str, Any]) -> None:
    row = {
        "arm": "a.research@low",
        "method": "research",
        "provider": "a",
        "effort": "low",
        "mode": None,
        "quality": 0.5,
        "cost": 0.01,
        "latency": 3.0,
        **change,
    }
    with pytest.raises(ValueError, match="method table is not usable"):
        checked_row(row)


@pytest.mark.parametrize(
    "change",
    [
        {"features": ["mood"]},
        {"intercept": "0"},
        {"terms": {"a": [1.0]}},
        {"onehot": {"verb=act": None}},
        {"threshold": None},
    ],
)
def test_a_model_this_version_cannot_use_is_refused(change: dict[str, Any]) -> None:
    data = {
        "features": ["verb"],
        "intercept": 0.0,
        "onehot": {},
        "terms": {"a": [1.0, 0.5]},
        "threshold": 0.5,
        **change,
    }
    with pytest.raises(ValueError, match="search-or-research model is not usable"):
        checked_stage2(data)


SHOP = "https://www.gamestop.com"
BROWSE_ASK = f"log in to {SHOP} and add a PS5 to the cart"


def test_a_budget_holds_a_browse_tier_to_its_90th_percentile_cost_not_its_mean() -> None:
    """$0.25 covers the top tier's mean ($0.19) but not its p90 ($0.33): the best tier that fits is the next one."""
    decision = DataDrivenRouter(browse=True).route(_req(BROWSE_ASK, budget=0.25, urls=(SHOP,)))
    assert decision.tools and decision.tools[0] == "browse"
    assert decision.attempts and decision.attempts[0] == "browse:browser-use"


def test_the_half_budget_check_counts_a_browse_tiers_90th_percentile_cost() -> None:
    """$0.15: the cheapest tier's mean ($0.049) is under half of it, its p90 ($0.095) is not, so browse is turned
    down for extract."""
    decision = DataDrivenRouter(browse=True).route(_req(BROWSE_ASK, budget=0.15, urls=(SHOP,)))
    assert decision.tools and decision.tools[0] == "extract" and "browse" not in decision.tools


@pytest.mark.parametrize(
    ("method", "p90"),
    [("browse", None), ("browse", 0.01), ("browse", float("inf")), ("research", 0.5)],
    ids=["browse-without", "browse-below-mean", "browse-infinite", "research-with"],
)
def test_a_cost_p90_is_required_for_browse_rows_at_or_above_the_mean_and_refused_elsewhere(
    method: str, p90: float | None
) -> None:
    row = {"arm": "x.y@z", "method": method, "provider": "x", "effort": None, "mode": None}
    row |= {"quality": 0.5, "cost": 0.05, "latency": 10.0, "cost_p90": p90}
    with pytest.raises(ValueError):
        checked_row(row)


def test_every_shipped_browse_tier_is_priced_at_the_delivered_90th_percentile_cost() -> None:
    """Against the shipped file itself: each browse tier's measured cost is its delivered ``cost_p90``, over its mean,
    each search row's and each research effort's its mean, and no other method is priced by the router."""
    raw = json.loads(SHIPPED.joinpath("method_table.json").read_bytes())["rows"]
    delivered = {("browse", row["provider"], row["mode"]): row for row in raw if row["method"] == "browse"}
    searched = {("search", row["provider"], row["mode"]): row for row in raw if row["method"] == "search"}
    researched = {("research", row["provider"], row["effort"]): row for row in raw if row["method"] == "research"}
    costs = shipped_methods().measured_costs
    assert delivered and researched and set(costs) == set(delivered) | set(searched) | set(researched)
    assert all(costs[key] == row["cost_p90"] > row["cost"] for key, row in delivered.items())
    assert all(costs[key] == row["cost"] for key, row in (*searched.items(), *researched.items()))


@pytest.mark.parametrize("provider", ["perplexity", "you"])
def test_a_research_backend_the_list_cannot_price_is_priced_at_its_measured_effort(provider: str) -> None:
    """Perplexity's research bills by token and You.com's lists no price, so under a cost cap they were dropped and
    the cheapest research left could be over any small budget."""
    attempt = Attempt(tool="research", provider=provider, request=ResearchRequest(query="q", effort="low"))
    measured = shipped_methods().measured_costs
    assert attempt_cost(attempt) is None
    with measured_costs(measured):
        assert attempt_cost(attempt) == measured[("research", provider, "low")] > 0


def test_two_rows_for_one_browse_tier_are_refused() -> None:
    """Otherwise the tier would be priced by whichever row came last."""
    row = {"method": "browse", "provider": "x", "effort": None, "mode": "m", "quality": 0.5, "cost": 0.05}
    row |= {"latency": 10.0, "cost_p90": 0.1}
    with pytest.raises(ValueError, match=r"browse:x:m.*more than one row"):
        checked_rows([{**row, "arm": "x.m@a"}, {**row, "arm": "x.m@b", "cost_p90": 0.2}])


def test_two_rows_for_one_browse_tier_are_refused_when_only_their_effort_differs() -> None:
    """Browse is priced by backend and mode, so a second row at another effort would still reprice the tier."""
    row = {"method": "browse", "provider": "x", "mode": "m", "quality": 0.5, "cost": 0.05, "latency": 10.0}
    row |= {"cost_p90": 0.1}
    rows = [{**row, "arm": "x.m@a", "effort": None}, {**row, "arm": "x.m@b", "effort": "medium", "cost_p90": 1.0}]
    for order in (rows, rows[::-1]):
        with pytest.raises(ValueError, match=r"browse:x:m.*more than one row"):
            checked_rows(order)


def test_two_rows_for_one_search_tier_are_refused_when_only_their_effort_differs() -> None:
    """Search runs a candidate by backend and mode, so a second row at another effort would rank one run twice."""
    row = {"method": "search", "provider": "x", "mode": "m", "quality": 0.5, "cost": 0.05, "latency": 10.0}
    rows = [{**row, "arm": "x.m@a", "effort": None}, {**row, "arm": "x.m@b", "effort": "medium", "quality": 0.9}]
    for order in (rows, rows[::-1]):
        with pytest.raises(ValueError, match=r"search:x:m.*more than one row"):
            checked_rows(order)


def test_two_research_rows_at_different_efforts_are_two_runs() -> None:
    row = {"method": "research", "provider": "x", "mode": None, "quality": 0.5, "cost": 0.05, "latency": 10.0}
    checked = checked_rows([{**row, "arm": "x@low", "effort": "low"}, {**row, "arm": "x@high", "effort": "high"}])
    assert [r.effort for r in checked] == ["low", "high"]
