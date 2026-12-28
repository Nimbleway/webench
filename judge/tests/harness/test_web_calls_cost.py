"""``web_calls_cost_usd``, the public price of a fact-check's web calls, and which list each price comes from."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import web_evals
from fakes import JUDGE_MODEL, MODEL_ARGS, JudgeFakes, answers_file, prices_file, read_rows
from web_evals import cli
from web_evals.harness import costs

WebRouterLists = Callable[[float | None], None]
SEARCH = 'web_search:{"query": "a"}'
PAGE = 'fetch_page:{"url": "https://a.example"}'
# Names no web tool has, each close to a real one or naming one in its input.
MADE_UP = [
    'web_serach:{"query": "a"}',
    'web_search_news:{"query": "a"}',
    'fetch_pages:{"url": "https://a.example"}',
    'calculator:{"text": "web_search:fetch_page:"}',
]


@pytest.fixture
def webrouter_lists(monkeypatch: pytest.MonkeyPatch) -> WebRouterLists:
    """``webrouter_lists(usd)``: WebRouter's list gives ``usd`` for a parallel search (None: no price), its own price
    for everything else."""
    real = costs.web_router_prices.estimate

    def lists(usd: float | None) -> None:
        def estimate(provider: str, method: str, *mode: Any, **options: Any) -> float | None:
            return usd if (provider, method) == ("parallel", "search") else real(provider, method, *mode, **options)

        monkeypatch.setattr(costs.web_router_prices, "estimate", estimate)

    return lists


@pytest.mark.parametrize(
    ("provider", "search", "page", "three_searches_two_pages"),
    [("nimble", 0.005, 0.001, 0.017), ("exa", 0.017, 0.001, 0.053), ("parallel", 0.001, 0.001, 0.005)],
)
def test_each_search_and_page_read_costs_the_providers_own_price(
    provider: str, search: float, page: float, three_searches_two_pages: float
) -> None:
    assert web_evals.web_calls_cost_usd([SEARCH], provider) == search
    assert web_evals.web_calls_cost_usd([PAGE], provider) == page
    # The same call made again is billed again. Exact, since a caller adds these up to a spend cap.
    assert web_evals.web_calls_cost_usd([SEARCH, PAGE, SEARCH, PAGE, SEARCH], provider) == three_searches_two_pages


def test_a_call_is_priced_by_its_tool_not_by_what_its_input_says() -> None:
    assert web_evals.web_calls_cost_usd(['web_search:{"query": "fetch_page: how does it work"}'], "exa") == 0.017
    assert web_evals.web_calls_cost_usd(['fetch_page:{"url": "https://a.example/web_search:1"}'], "exa") == 0.001


def test_calls_given_as_a_generator_are_all_counted() -> None:
    assert web_evals.web_calls_cost_usd((call for call in (SEARCH, PAGE)), "nimble") == 0.006


@pytest.mark.parametrize("provider", ["nimble", "custom", None])
@pytest.mark.parametrize("calls", [[], MADE_UP], ids=["no-call", "made-up-tools"])
def test_calls_that_reached_no_provider_cost_nothing_whoever_it_is(calls: list[str], provider: str | None) -> None:
    assert web_evals.web_calls_cost_usd(calls, provider) == 0.0


def test_made_up_tools_beside_real_calls_change_nothing() -> None:
    assert web_evals.web_calls_cost_usd([MADE_UP[0], SEARCH, *MADE_UP[1:], PAGE], "nimble") == 0.006


@pytest.mark.parametrize("provider", ["custom", None])
@pytest.mark.parametrize("calls", [[SEARCH], [PAGE], [MADE_UP[0], SEARCH]], ids=["search", "page", "with-made-up"])
def test_a_call_on_a_provider_no_list_knows_has_an_unknown_cost(calls: list[str], provider: str | None) -> None:
    assert web_evals.web_calls_cost_usd(calls, provider) is None


def test_one_call_without_a_price_makes_the_whole_cost_unknown() -> None:
    # Firecrawl's page reads have a list price, its searches none.
    assert web_evals.web_calls_cost_usd([PAGE, PAGE], "firecrawl") == 0.01
    assert web_evals.web_calls_cost_usd([PAGE, SEARCH, PAGE], "firecrawl") is None


def test_a_prices_files_figure_is_every_real_call_to_that_provider(tmp_path: Path) -> None:
    prices = costs.load_prices(prices_file(tmp_path, {"web_calls": {"exa": 0.25, "custom": 0.5, "parallel": 0}}))
    assert web_evals.web_calls_cost_usd([SEARCH, PAGE, SEARCH], "exa", prices) == 0.75
    assert web_evals.web_calls_cost_usd([SEARCH, PAGE], "custom", prices) == 1.0
    assert web_evals.web_calls_cost_usd([SEARCH, PAGE], "parallel", prices) == 0.0  # free is a price
    assert web_evals.web_calls_cost_usd([SEARCH, PAGE], "nimble", prices) == 0.006  # not in the file: the list price
    assert web_evals.web_calls_cost_usd(MADE_UP, "exa", prices) == 0.0


def test_parallels_searches_and_page_reads_are_priced_in_an_answers_cost() -> None:
    cost = costs.answer_cost([], {"web_search": 3, "fetch_page": 2}, "parallel", costs.Prices())
    assert (cost.web_calls_usd, cost.total_usd, cost.unpriced) == (0.005, 0.005, [])


@pytest.mark.parametrize(("listed", "expected"), [(None, 0.001), (0.5, 0.5), (0.0, 0.0)])
def test_the_shipped_search_price_only_fills_a_gap_in_webrouters_list(
    webrouter_lists: WebRouterLists, listed: float | None, expected: float
) -> None:
    webrouter_lists(listed)
    assert web_evals.web_calls_cost_usd([SEARCH], "parallel") == expected
    assert costs.answer_cost([], {"web_search": 1}, "parallel", costs.Prices()).web_calls_usd == expected


@pytest.mark.parametrize("listed", [None, 0.5])
def test_a_callers_price_wins_over_webrouters_and_the_shipped_one(
    webrouter_lists: WebRouterLists, listed: float | None
) -> None:
    webrouter_lists(listed)
    prices = costs.Prices(web_calls={"parallel": 0.02})
    assert web_evals.web_calls_cost_usd([SEARCH, PAGE], "parallel", prices) == 0.04
    assert costs.answer_cost([], {"web_search": 1, "fetch_page": 1}, "parallel", prices).web_calls_usd == 0.04


def test_only_a_provider_in_no_list_has_a_missing_price() -> None:
    providers = ["nimble", "exa", "parallel"]
    assert costs.missing_prices([JUDGE_MODEL], providers, costs.Prices()) == []
    assert costs.missing_prices([JUDGE_MODEL], [*providers, "custom"], costs.Prices()) == ["web_calls:custom"]


@pytest.mark.parametrize("pinned", [["--evidence", "parallel"], []], ids=["parallel", "every-provider"])
def test_a_cost_cap_needs_no_prices_file(tmp_path: Path, fake_judge: JudgeFakes, pinned: list[str]) -> None:
    out = tmp_path / "scores.jsonl"
    answers = answers_file(tmp_path, {"id": "q1", "question": "q1", "answer": "x"})
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out), "--max-cost-usd", "1", *pinned]) == 0
    [row] = read_rows(out)
    assert row["cost"]["unpriced"] == [] and row["cost"]["total_usd"] is not None
    if pinned:  # the faked fact-check makes one search and one page read
        assert row["cost"]["web_calls_usd"] == 0.002
