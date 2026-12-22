"""List-price pricing of each MCP call: Nimble's priced from its arguments, WebRouter's from its result."""

from collections.abc import Mapping
from typing import Any

import pytest

from tests.harness_fakes import NIMBLE_PRICES
from webench.harness.proxy.pricing import NimblePricer, Price, webrouter_price


class FakeEstimate:
    """WebRouter's price list as a dict; records each (provider, method, mode) it is asked."""

    def __init__(self, prices: Mapping[tuple[str, str, str | None], float]) -> None:
        self.prices = dict(prices)
        self.calls: list[tuple[str, str, str | None]] = []

    def __call__(self, provider: str, method: str, mode: str | None) -> float | None:
        self.calls.append((provider, method, mode))
        return self.prices.get((provider, method, mode))


def _usd(price: Price) -> float | None:
    return None if price.usd is None else round(price.usd, 9)


def _usd_and_flag(price: Price) -> tuple[float | None, bool]:
    return _usd(price), price.flagged


def test_nimble_search_prices_by_depth_and_result_count() -> None:
    priced = FakeEstimate({("nimble", "search", "fast"): 0.004, ("nimble", "search", "lite"): 0.0007})
    pricer = NimblePricer(priced, NIMBLE_PRICES)
    cases: list[tuple[dict[str, object], float]] = [
        ({"query": "q", "full_content": True}, 0.007),
        ({"query": "q", "search_depth": "deep"}, 0.007),
        ({"query": "q", "search_depth": "deep", "max_results": 7}, 0.011),
        ({"query": "q", "search_depth": "DEEP", "max_results": 7}, 0.011),
        ({"query": "q", "full_content": True, "search_depth": "lite", "max_results": 7}, 0.011),
        ({"query": "q", "search_depth": "lite"}, 0.0007),
        ({"query": "q", "search_depth": "Lite", "max_results": 7}, 0.0007),
        ({"query": "q", "search_depth": "standard", "max_results": 7}, 0.004),
        ({"query": "q", "full_content": False}, 0.004),
        ({"query": "q", "search_depth": None}, 0.004),
        ({"query": "q"}, 0.004),
    ]
    assert cases
    for args, usd in cases:
        price = pricer.price("nimble_search", args)
        assert price.usd == pytest.approx(usd), args
        assert price.flagged is False, args
    assert ("nimble", "search", "fast") in priced.calls
    assert ("nimble", "search", "lite") in priced.calls

    fallback = NimblePricer(FakeEstimate({}), NIMBLE_PRICES)
    unpriced_cases: list[tuple[dict[str, object], float]] = [
        ({"query": "q", "full_content": True}, 0.008),
        ({"query": "q", "search_depth": "deep", "max_results": 7}, 0.012),
        ({"query": "q", "search_depth": "lite"}, 0.0011),
        ({"query": "q"}, 0.005),
    ]
    assert unpriced_cases
    for args, usd in unpriced_cases:
        price = fallback.price("nimble_search", args)
        assert price.usd == pytest.approx(usd), args
        assert price.flagged is False, args


def test_nimble_extract_and_template_prices() -> None:
    priced = FakeEstimate({("nimble", "extract", "nimble-max"): 0.002, ("nimble", "extract", None): 0.0008})
    pricer = NimblePricer(priced, NIMBLE_PRICES)
    for tool in ("nimble_extract", "nimble_extract_async"):
        assert _usd_and_flag(pricer.price(tool, {"url": "https://a.example"})) == (0.0008, False)
        assert _usd_and_flag(pricer.price(tool, {"url": "https://a.example", "driver": ""})) == (0.0008, False)
        assert _usd_and_flag(pricer.price(tool, {"url": "https://a.example", "driver": "vx8"})) == (0.002, True)
    assert ("nimble", "extract", "nimble-max") in priced.calls
    assert ("nimble", "extract", None) in priced.calls

    fallback = NimblePricer(FakeEstimate({}), NIMBLE_PRICES)
    for tool in ("nimble_extract", "nimble_extract_async"):
        assert _usd_and_flag(fallback.price(tool, {"url": "https://a.example"})) == (0.001, False)
        assert _usd_and_flag(fallback.price(tool, {"url": "https://a.example", "driver": "vx10"})) == (0.0025, True)

    for tool in ("nimble_extract_templates_run", "nimble_extract_templates_run_async"):
        assert _usd_and_flag(pricer.price(tool, {"template": "t", "params": {}})) == (0.003, False)
        assert _usd_and_flag(fallback.price(tool, {"template": "t"})) == (0.003, False)


def test_nimble_agent_runs_are_priced_by_effort_including_the_remembered_one() -> None:
    priced = FakeEstimate(
        {
            ("nimble", "research", "low"): 0.03,
            ("nimble", "research", "medium"): 0.07,
            ("nimble", "research", "high"): 0.30,
        }
    )
    pricer = NimblePricer(priced, NIMBLE_PRICES)
    assert pricer.price("nimble_agents_create", {"name": "a1", "effort": "LOW"}).usd == 0.0
    assert pricer.price("nimble_agents_create", {"name": "big", "effort": "X-High"}).usd == 0.0
    assert pricer.price("nimble_agents_create", {"name": "plain"}).usd == 0.0

    remembered = pricer.price("nimble_agents_run", {"agent_name": "a1", "input": "x"})
    assert remembered.usd == pytest.approx(0.03)
    assert remembered.mode == "low"
    assert pricer.price("nimble_agents_run", {"name": "a1"}).usd == pytest.approx(0.03)
    assert pricer.price("nimble_agents_run", {"agent_name": "a1", "effort": "medium"}).usd == pytest.approx(0.07)
    assert pricer.price("nimble_agents_run", {"agent_name": "big"}).usd == pytest.approx(2.00)
    assert pricer.price("nimble_agents_run", {"agent_name": "plain"}).usd == pytest.approx(0.30)
    assert pricer.price("nimble_agents_run", {"agent_name": "never-created"}).usd == pytest.approx(0.30)

    explicit = [("low", 0.03, "low"), ("Medium", 0.07, "medium"), ("HIGH", 0.30, "high")]
    assert explicit
    for effort, usd, mode in explicit:
        price = pricer.price("nimble_agents_run", {"effort": effort})
        assert price.usd == pytest.approx(usd), effort
        assert price.mode == mode, effort
    assert ("nimble", "research", "medium") in priced.calls

    top = ["x-high", "xhigh", "max", "MAX"]
    assert top
    for effort in top:
        price = pricer.price("nimble_agents_run", {"effort": effort})
        assert price.usd == pytest.approx(2.00), effort
        assert price.mode == "max", effort

    assert pricer.price("nimble_agents_run", {}).usd == pytest.approx(0.30)
    assert pricer.price("nimble_agents_run", {"effort": "turbo"}).usd == pytest.approx(0.30)

    fallback = NimblePricer(FakeEstimate({}), NIMBLE_PRICES)
    fallback.price("nimble_agents_create", {"name": "m1", "effort": "medium"})
    assert fallback.price("nimble_agents_run", {"agent_name": "m1"}).usd == pytest.approx(0.10)
    assert fallback.price("nimble_agents_run", {"effort": "low"}).usd == pytest.approx(0.10)
    assert fallback.price("nimble_agents_run", {"effort": "high"}).usd == pytest.approx(0.10)
    assert fallback.price("nimble_agents_run", {"effort": "xhigh"}).usd == pytest.approx(2.00)
    assert fallback.price("nimble_agents_run", {}).usd == pytest.approx(0.50)


@pytest.mark.parametrize("count", ["7", 7.5, True, [7], {"n": 7}])
def test_a_result_count_or_page_limit_that_is_not_an_int_is_priced_at_the_default(count: object) -> None:
    pricer = NimblePricer(FakeEstimate({("nimble", "search", "fast"): 0.004}), NIMBLE_PRICES)

    search = pricer.price("nimble_search", {"query": "q", "search_depth": "deep", "max_results": count})
    crawl = pricer.price("nimble_crawl_run", {"url": "https://a.example", "limit": count})

    assert search.usd == pytest.approx(0.007)
    assert crawl.usd == pytest.approx(0.10)


def test_nimble_flagged_stand_ins_and_free_tools() -> None:
    pricer = NimblePricer(
        FakeEstimate({("nimble", "search", "fast"): 0.004, ("nimble", "extract", None): 0.0008}), NIMBLE_PRICES
    )
    assert _usd_and_flag(pricer.price("nimble_map", {"url": "https://a.example"})) == (0.001, True)
    assert _usd_and_flag(pricer.price("nimble_crawl_run", {"url": "https://a.example", "limit": 30})) == (0.03, True)
    assert _usd_and_flag(pricer.price("nimble_crawl_run", {"url": "https://a.example"})) == (0.10, True)
    assert _usd_and_flag(pricer.price("nimble_extract_templates_generate", {"url": "https://a.example"})) == (0.0, True)
    assert _usd_and_flag(pricer.price("nimble_usage", {})) == (0.0, False)
    assert _usd_and_flag(pricer.price("nimble_agents_run_status", {"run_id": "r1"})) == (0.0, False)


def test_webrouter_price_reads_a_stated_cost_or_prices_a_started_job() -> None:
    stated = webrouter_price("web_search", {"cost_usd": 0.012, "provider": "exa", "tool": "search"}, FakeEstimate({}))
    assert (_usd(stated), stated.how, stated.provider, stated.method) == (0.012, "cost_usd", "exa", "search")
    whole = webrouter_price("web_extract", {"cost_usd": 1}, FakeEstimate({}))
    assert whole.usd == 1.0
    assert isinstance(whole.usd, float)
    assert (whole.method, whole.provider) == ("web_extract", None)
    with_job = webrouter_price(
        "web_research",
        {"cost_usd": 0.02, "job_id": "exa:1", "state": "running", "decision": {"params": {"effort": "pro"}}},
        FakeEstimate({("exa", "web_research", "pro"): 0.25}),
    )
    assert (_usd(with_job), with_job.how) == (0.02, "cost_usd")

    poll = webrouter_price("web_research_status", {"job_id": "exa:1", "state": "running"}, FakeEstimate({}))
    assert _usd_and_flag(poll) == (0.0, False)

    priced = FakeEstimate({("exa", "research", "pro"): 0.25})
    started = webrouter_price(
        "web_research",
        {"job_id": "exa:abc:def", "state": "running", "tool": "research", "decision": {"params": {"effort": "pro"}}},
        priced,
    )
    assert (_usd(started), started.flagged, started.provider, started.method, started.mode, started.job_id) == (
        0.25,
        False,
        "exa",
        "research",
        "pro",
        "exa:abc:def",
    )
    assert priced.calls == [("exa", "research", "pro")]

    states: list[str | None] = ["pending", "queued", None]
    assert states
    for state in states:
        by_mode = FakeEstimate({("parallel", "web_browse", "ultra"): 0.4})
        result: dict[str, object] = {"job_id": "parallel:9", "decision": {"params": {"mode": "ultra"}}}
        if state is not None:
            result["state"] = state
        price = webrouter_price("web_browse", result, by_mode)
        assert (_usd(price), price.flagged, price.mode) == (0.4, False, "ultra"), state
        assert by_mode.calls == [("parallel", "web_browse", "ultra")], state

    stated_estimate = webrouter_price(
        "web_research",
        {"job_id": "tavily:7", "state": "running", "decision": {"params": {}, "estimated_cost_usd": 0.33}},
        FakeEstimate({}),
    )
    assert _usd_and_flag(stated_estimate) == (0.33, False)

    asked = FakeEstimate({})
    unknown = webrouter_price("web_research", {"job_id": "tavily:8"}, asked)
    assert _usd_and_flag(unknown) == (None, True)
    assert (unknown.provider, unknown.method, unknown.mode, unknown.job_id) == (
        "tavily",
        "web_research",
        None,
        "tavily:8",
    )
    assert asked.calls == [("tavily", "web_research", None)]

    finished_estimate = FakeEstimate({("exa", "web_research", None): 0.25})
    finished = webrouter_price("web_research", {"job_id": "exa:1", "state": "completed"}, finished_estimate)
    assert _usd_and_flag(finished) == (0.0, False)
    no_job = webrouter_price("web_search", {"results": []}, FakeEstimate({}))
    assert _usd_and_flag(no_job) == (0.0, False)
    no_colon = webrouter_price("web_research", {"job_id": "abc123", "state": "running"}, FakeEstimate({}))
    assert _usd_and_flag(no_colon) == (0.0, False)


@pytest.mark.parametrize("key", ["agent_name", "name"])
def test_a_created_agents_effort_is_remembered_by_its_name(key: str) -> None:
    pricer = NimblePricer(FakeEstimate({("nimble", "research", "low"): 0.03}), NIMBLE_PRICES)

    pricer.price("nimble_agents_create", {key: "a1", "effort": "low"})
    run = pricer.price("nimble_agents_run", {"agent_name": "a1", "input": "x"})

    assert run.usd == pytest.approx(0.03)
    assert run.mode == "low"


def test_the_shipped_nimble_prices_are_the_published_list_prices() -> None:
    assert NIMBLE_PRICES.model_dump() == {
        "search_fast_usd": 0.005,
        "search_lite_usd": 0.0011,
        "search_per_result_usd": 0.001,
        "search_default_results": 3,
        "extract_usd": 0.001,
        "extract_driver_usd": 0.0025,
        "template_run_usd": 0.003,
        "agent_run_tier_usd": 0.10,
        "agent_run_unknown_usd": 0.50,
        "max_run_usd": 2.00,
        "map_usd": 0.001,
        "crawl_page_usd": 0.001,
        "crawl_default_limit": 100,
    }


def test_webrouter_pending_job_is_priced_at_start_and_its_status_polls_are_free() -> None:
    estimate = FakeEstimate({("parallel", "research", "pro"): 0.1, ("exa", "research", "pro"): 0.05})
    started = {
        "tool": "research",
        "handle": "h1",
        "job_id": "trun_8f2a",
        "provider": "parallel",
        "state": "running",
        "decision": {"params": {"effort": "pro"}},
    }
    price = webrouter_price("web_run", started, estimate)
    assert (price.provider, price.method, price.mode, price.job_id) == ("parallel", "research", "pro", "trun_8f2a")
    assert price.usd == pytest.approx(0.1)

    prefixed = {key: value for key, value in started.items() if key != "provider"} | {"job_id": "exa:abc"}
    by_prefix = webrouter_price("web_run", prefixed, estimate)
    assert (by_prefix.provider, by_prefix.method, by_prefix.mode, by_prefix.job_id) == (
        "exa",
        "research",
        "pro",
        "exa:abc",
    )
    assert by_prefix.usd == pytest.approx(0.05)

    done = {"tool": "research", "handle": "h1", "state": "completed", "provider": "parallel", "cost_usd": 0.3}
    assert webrouter_price("research_status", done, estimate).usd == 0.0
    assert webrouter_price("web_status", done, estimate).usd == 0.0
    assert webrouter_price("web_status", started, estimate).usd == 0.0


def test_every_nimble_call_names_nimble_as_its_provider() -> None:
    pricer = NimblePricer(FakeEstimate({}), NIMBLE_PRICES)
    calls: list[tuple[str, dict[str, Any]]] = [
        ("nimble_search", {"query": "q"}),
        ("nimble_extract", {"url": "https://example.com"}),
        ("nimble_agents_run", {"agent_name": "a", "input": {}}),
        ("nimble_map", {"url": "https://example.com"}),
        ("nimble_crawl_run", {"url": "https://example.com", "limit": 5}),
        ("nimble_task_results", {"task_id": "t1"}),
        ("nimble_something_new", {}),
    ]
    assert calls
    for tool, args in calls:
        assert pricer.price(tool, args).provider == "nimble", tool
