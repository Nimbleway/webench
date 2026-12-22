"""What a model or table builder outside web-router imports to split text and name modes exactly as routing does."""

from __future__ import annotations

from typing import Any

import pytest
from web_router import WebRouter
from web_router.providers._pinning import pinned_request
from web_router.providers.base import SearchProvider
from web_router.registry import available_providers, get_provider_class
from web_router.routing.budget import Budget
from web_router.routing.candidates import build_candidates
from web_router.routing.data_driven import stage2 as built_in_stage2
from web_router.routing.pricing import measured_costs
from web_router.types import SearchRequest, SearchResponse

from scripts import release_providers
from scripts.modes import MEASURED, MEASURED_DEPTH, measured_body, measured_mode
from tests.helpers import WireRouter as DataDrivenRouter
from tests.helpers import built_in_reads_this_release
from webrouter_data_driven.constants import DATA_DRIVEN_MANIFEST_FILE
from webrouter_data_driven.stage2 import shipped_stage2, words_and_pairs
from webrouter_data_driven.table import read_release

SCORED_TEXTS = ("Who won the 2022 World Cup? who won",)

MEASURED_MODE = {
    # What the script named before the helper moved into the package, except Linkup: its tier at a depth sets a
    # ``search_depth`` Linkup refuses, so the tier alone, which sends the same body, is the mode a router can run.
    "brave.search@base": (True, None),
    "exa.search@low": (True, "exa-lite+fast"),
    "exa.search@high": (True, "exa-deep-lite+fast"),
    "keenable.search@low": (True, "keenable-realtime+fast"),
    "keenable.search@high": (True, "keenable-pro+fast"),
    "nimble.search@base": (True, "fast"),
    "parallel.search@low": (True, "parallel-turbo+fast"),
    "parallel.search@high": (True, "parallel-advanced+fast"),
    "tavily.search@base": (True, "fast"),
    "you.search@base": (True, "fast"),
    "linkup.search@low": (True, "linkup-flash"),
    "linkup.search@high": (True, "linkup-standard"),
    "perplexity.search@low": (True, "perplexity-fast+fast"),
    "perplexity.search@high": (True, "fast"),
    "firecrawl.search@base": (True, None),
    "jina.search@base": (True, None),
    "oxylabs.search@base": (True, None),
}


def test_words_and_pairs_are_the_lowercased_words_then_each_adjacent_pair_in_order() -> None:
    assert words_and_pairs("Who won the World Cup? Who won") == [
        "who",
        "won",
        "the",
        "world",
        "cup",
        "who",
        "won",
        "who won",
        "won the",
        "the world",
        "world cup",
        "cup who",
        "who won",
    ]


def test_words_and_pairs_of_text_with_no_words_is_empty() -> None:
    assert words_and_pairs(" ?! ") == []


@pytest.mark.usefixtures(built_in_reads_this_release.__name__)
@pytest.mark.parametrize("text", SCORED_TEXTS)
def test_the_exported_splitter_scores_as_web_routers_own_on_the_same_model(text: str) -> None:
    model, theirs = shipped_stage2(), built_in_stage2.shipped_stage2()
    assert model is not None and theirs is not None
    assert model.p_research(text) == pytest.approx(theirs.p_research(text), abs=1e-12)


def _shipped_search_rows() -> list[dict[str, Any]]:
    named = read_release(DATA_DRIVEN_MANIFEST_FILE)["method_table"]
    rows = read_release(named["file"], sha256=named["sha256"])["rows"]
    return [row for row in rows if row["method"] == "search" and row["provider"] in available_providers()]


def test_every_shipped_search_row_that_web_router_can_run_is_covered() -> None:
    assert sorted(row["arm"] for row in _shipped_search_rows()) == sorted(MEASURED_MODE)


@pytest.mark.parametrize("row", _shipped_search_rows(), ids=lambda row: row["arm"])
def test_measured_mode_names_the_mode_each_shipped_row_was_measured_in(row: dict[str, Any]) -> None:
    tier = row["arm"].rsplit("@", 1)[1]
    effort = None if tier == release_providers.SINGLE_TIER else tier
    credentials = {"username": "unused"} if row["provider"] == "oxylabs" else {}  # Oxylabs signs in with a username too
    provider = get_provider_class(row["provider"])(api_key="unused", **credentials)
    assert measured_mode(provider, effort, MEASURED_DEPTH) == MEASURED_MODE[row["arm"]]


@pytest.mark.parametrize("row", _shipped_search_rows(), ids=lambda row: row["arm"])
def test_each_shipped_search_row_runs_in_the_mode_it_was_measured_in(row: dict[str, Any]) -> None:
    assert row["mode"] == MEASURED_MODE[row["arm"]][1]


@pytest.mark.parametrize(("effort", "tier"), [("low", "linkup-flash"), ("high", "linkup-standard")])
def test_linkup_measured_at_a_depth_it_ignores_ships_under_its_tier_alone(effort: str, tier: str) -> None:
    linkup = get_provider_class("linkup")(api_key="unused")
    assert measured_mode(linkup, effort, MEASURED_DEPTH) == (True, tier)
    assert measured_mode(linkup, effort, None) == (True, tier)  # WeBench measures Linkup with no search_depth


class _SdkOnlySearch(SearchProvider):
    """A backend built the documented SDK way: ``_search`` and ``_asearch``, no payload builder."""

    name = "sdk-only"
    supported_parameters = frozenset({"max_results", "search_depth", "effort"})

    def _search(self, request: SearchRequest) -> SearchResponse:
        raise NotImplementedError

    async def _asearch(self, request: SearchRequest) -> SearchResponse:
        raise NotImplementedError


def test_a_backend_with_no_payload_builder_has_no_measured_mode_rather_than_raising() -> None:
    provider = _SdkOnlySearch(api_key="unused")
    assert measured_body(provider, MEASURED_DEPTH, "low") is None
    assert measured_mode(provider, "low") == (False, None)


# What WeBench sent for Perplexity search: max_results=10, search_depth="fast", effort=<tier>, through WebRouter
# 0.14.0, whose Perplexity backend wrote these bodies.
PERPLEXITY_MEASURED_REQUEST = {
    "low": {"query": "q", "max_results": 10, "max_tokens_per_page": 1024, "search_type": "fast"},
    "high": {"query": "q", "max_results": 10, "max_tokens_per_page": 1024},
}


@pytest.mark.parametrize(("effort", "sent"), PERPLEXITY_MEASURED_REQUEST.items())
def test_perplexitys_measured_mode_sends_the_request_webench_measured(effort: str, sent: dict[str, Any]) -> None:
    perplexity = get_provider_class("perplexity")(api_key="unused")
    found, mode = measured_mode(perplexity, effort, MEASURED_DEPTH)
    assert found
    request = SearchRequest(**MEASURED)
    assert perplexity._build_payload(pinned_request(perplexity, request, mode) if mode else request) == sent


def test_a_cost_cap_keeps_perplexitys_cheap_measured_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    """The price list has no price for the measured modes, so the router's measured cost prices them under a cap."""
    monkeypatch.setenv("PERPLEXITY_API_KEY", "unused")
    router = DataDrivenRouter()
    with measured_costs(router.measured_costs):
        found = build_candidates(
            WebRouter(),
            {"search": SearchRequest(query="q")},
            budget=Budget(max_cost_usd=0.002),
            extra_modes=router.extra_modes,
        )
    kept = {c.id: c.est_cost_usd for c in found.candidates if c.provider == "perplexity"}
    assert kept == {"search:perplexity:perplexity-fast+fast": 0.001}


def test_effort_pin_can_reproduce_a_measurement_without_vendor_tiers() -> None:
    provider = get_provider_class("exa-mcp")(api_key="unused")
    assert measured_mode(provider, "low", None) == (True, "low")


def test_a_rejected_measured_effort_cannot_match_the_default_payload() -> None:
    provider = get_provider_class("brave")(api_key="unused")
    assert measured_mode(provider, "low", "lite") == (False, None)


def test_named_sdk_candidate_requires_a_comparable_payload() -> None:
    provider = _SdkOnlySearch(api_key="unused")
    why = release_providers.claimed_id(provider, "sdk-only", "search:sdk-only", None, MEASURED_DEPTH)
    assert why == release_providers.WHY_ID_DIFFERS.format(id="search:sdk-only")


def test_existing_vendor_pin_offers_only_the_chain_entry_itself() -> None:
    provider = get_provider_class("exa:exa-instant")(api_key="unused")
    body = measured_body(provider, "fast", None)
    assert body is not None and body["type"] == "instant"
    assert measured_mode(provider, None, "fast") == (False, None)
    assert measured_mode(provider, None, None) == (True, None)
