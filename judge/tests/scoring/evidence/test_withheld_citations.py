"""Withheld citations: for a version whose ``evidence.report_text.citations_withheld`` is set, the scoring prompts read
that sentence, not "No cited URLs were opened ...", when every citation of the answer that was checked was withheld."""

from __future__ import annotations

from typing import Any

import pytest

from fakes import COMP, REQ, V1, gather, tool_reply, with_evidence
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.evidence.report_text import render_evidence
from web_evals.scoring.judge_version import JudgeVersion, load_version

JOINED = load_version("exp-web-evals-joined")
IR = "https://ir.nvidia.com"
BLOCKED = "https://huggingface.co/datasets/cais/hle"
OTHER_BLOCKED = "https://github.com/openai/simple-evals"
NONE_OPENED = "No cited URLs were opened (budget exhausted or none cited)."

CLAIM = {"claim": "revenue $130.5B", "verdict": "supported", "evidence_url": IR}
WITHHELD = {"url": BLOCKED, "claim": "the year is 1999", "supports": False}
ALL_WITHHELD = {"claims": [CLAIM], "blocked_citations": [WITHHELD]}


def _saying(sentence: str) -> JudgeVersion:
    """v1.0 with a sentence for withheld citations, which it doesn't have itself."""
    text = V1.evidence.report_text.model_copy(update={"citations_withheld": sentence})
    return with_evidence(V1, report_text=text)


SAYS_SO = _saying("Every page it cites is withheld.")


def _text(verification: dict[str, Any], *sections: str, version: JudgeVersion = SAYS_SO, **report: Any) -> str:
    """The report's ``sections`` as the scoring prompts read them."""
    evidence = EvidenceReport.model_validate({"verification": verification, **report})
    return render_evidence(evidence, list(sections), version.evidence)


@pytest.mark.parametrize(
    "verification",
    [
        {"blocked_citations": [WITHHELD]},
        {"blocked_citations": [WITHHELD, {"url": OTHER_BLOCKED, "claim": "c", "supports": None}]},
        {"blocked_citations": [WITHHELD], "independent_checks": [{"url": IR, "claim": "c", "supports": True}]},
    ],
    ids=["one", "two", "one-and-a-page-the-answer-does-not-cite"],
)
def test_the_versions_sentence_says_that_all_checked_citations_were_withheld(verification: dict[str, Any]) -> None:
    assert _text(verification, "citation_checks_all") == "Every page it cites is withheld."


def test_the_joined_versions_own_sentence_stands_where_todays_stood() -> None:
    sentence = JOINED.evidence.report_text.citations_withheld
    assert sentence
    text = _text(ALL_WITHHELD, *JOINED.evidence.metric_sections["sources_cited"], version=JOINED)
    assert text == f"Checked claims:\n- [supported] revenue $130.5B — https://ir.nvidia.com\n{sentence}"


def test_a_section_that_never_said_that_no_page_was_opened_does_not_say_they_were_withheld() -> None:
    text = _text(ALL_WITHHELD, "claims", "citation_checks")
    assert text == "Checked claims:\n- [supported] revenue $130.5B — https://ir.nvidia.com"


@pytest.mark.parametrize(
    ("other", "line"),
    [
        ({"supports": True}, "- [supports] margin 75% — https://x.example"),
        ({"supports": False}, "- [does NOT support] margin 75% — https://x.example"),
        ({"unopened": True}, "- [unclear] margin 75% — https://x.example (the fact-checker never opened this page)"),
    ],
    ids=["supports", "does-not-support", "never-opened"],
)
def test_with_one_other_check_left_the_list_is_shown(other: dict[str, Any], line: str) -> None:
    check = {"url": "https://x.example", "claim": "margin 75%", **other}
    text = _text({"blocked_citations": [WITHHELD], "citation_checks": [check]}, "citation_checks_all")
    assert text == f"Cited URLs the fact-checker checked:\n{line}"


@pytest.mark.parametrize(
    ("verification", "report"),
    [
        ({}, {}),
        ({}, {"blocked_urls": 3}),
        ({"blocked_hallucinations": [{"what": f"cites {BLOCKED}"}], "blocked_missed_items": ["gold"]}, {}),
    ],
    ids=["nothing", "only-search-results-withheld", "only-other-findings-withheld"],
)
def test_with_no_citation_checked_or_withheld_todays_sentence_stays(
    verification: dict[str, Any], report: dict[str, Any]
) -> None:
    assert _text(verification, "citation_checks_all", **report) == NONE_OPENED


def test_v1_says_that_no_cited_url_was_opened_when_all_were_withheld() -> None:
    assert _text(ALL_WITHHELD, "citation_checks_all", version=V1) == NONE_OPENED


def test_an_answer_whose_only_cited_page_is_blocked_reads_as_withheld() -> None:
    evidence = SAYS_SO.evidence.model_copy(update={"claim_list_prompt": None})
    version = SAYS_SO.model_copy(update={"evidence": evidence})
    final = {"claims": [CLAIM], "citation_checks": [WITHHELD], "summary": "ok"}
    replies = [REQ, COMP, tool_reply("web_search", {"query": "q"}), tool_reply("fetch_page", {"url": BLOCKED}), final]
    report, _ = gather(replies, answer=f"$130.5B, see {BLOCKED}.", version=version)
    text = render_evidence(report, ["citation_checks_all", "claims"], version.evidence)
    assert text == (
        "Checked claims:\n- [supported] revenue $130.5B — https://ir.nvidia.com\nEvery page it cites is withheld."
    )
