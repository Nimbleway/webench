"""A page search with nothing to look for: it is no web call, and leaves the fact-check as if it was never made."""

from __future__ import annotations

from typing import Any

import pytest

from fakes import COMP, REQ, WHOLE_PAGES, FakeTools, gather, tool_reply
from web_evals.scoring.evidence.evidence_report import EvidenceReport

URL = "https://stats.example/table"
VERIFIED = {
    "claims": [{"id": "c1", "claim": "the total is 47,312", "verdict": "supported", "evidence_url": URL}],
    "citation_checks": [{"url": URL, "claim": "the total is 47,312", "supports": True}],
    "summary": "ok",
}


def _find(text: str) -> dict[str, Any]:
    return tool_reply("find_in_page", {"url": URL, "text": text})


def _fact_check(*turns: dict[str, Any], tools: FakeTools) -> EvidenceReport:
    """The report of a fact-check whose verifier takes ``turns`` and then reports ``VERIFIED``."""
    attempts = [*turns, VERIFIED] * 3  # made again, up to twice, when every web call failed
    report, sent = gather(
        [REQ, COMP, *attempts], answer=f"The total is 47,312, see {URL}.", tools=tools, version=WHOLE_PAGES
    )
    assert len(sent) == 2 + len(turns) + 1  # made once
    return report


@pytest.mark.usefixtures("no_backoff")
@pytest.mark.parametrize("text", ["", "  \n", "?!", '"..."', "—", "___", "、。"])
def test_a_page_search_with_nothing_to_look_for_is_no_web_call(text: str) -> None:
    tools = FakeTools(page="Total: 47,312")
    report = _fact_check(_find(text), tools=tools)
    assert tools.calls == [] and report.tool_calls == [] and report.tool_errors == 0
    [claim], [citation] = report.verification.claims, report.verification.citation_checks
    assert (claim.verdict, claim.verifier_verdict) == ("unverifiable", "supported")
    assert (citation.supports, citation.verifier_supports, citation.unopened) == (None, True, True)


@pytest.mark.usefixtures("no_backoff")
@pytest.mark.parametrize("searches", [1, 3])
def test_a_fact_check_that_looked_for_nothing_ends_as_one_that_never_searched(searches: int) -> None:
    never_searched = _fact_check(tools=FakeTools())
    assert never_searched.tool_calls == []
    assert _fact_check(*[_find("?!")] * searches, tools=FakeTools(page="Total: 47,312")) == never_searched


def test_a_page_search_with_a_text_to_look_for_is_a_web_call() -> None:
    tools = FakeTools(page="Total: 47,312")
    report = _fact_check(_find("?!"), _find("47,312"), tools=tools)
    assert [(kind, asked) for kind, asked, _ in tools.calls] == [("fetch", URL)]
    assert len(report.tool_calls) == 1 and "47,312" in report.tool_calls[0]
    [claim], [citation] = report.verification.claims, report.verification.citation_checks
    assert (claim.verdict, citation.supports) == ("supported", True)
