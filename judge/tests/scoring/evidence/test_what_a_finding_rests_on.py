"""What a finding of the fact-checker's report rests on: its evidence link, or the pages its text names. Offline."""

from __future__ import annotations

from typing import Any

import pytest

from web_evals.scoring.evidence.evidence_report import ReportVerification
from web_evals.scoring.evidence.verdicts import withhold_blocked

BLOCKED_PAGE = "https://huggingface.co/datasets/callanwu/WebWalkerQA"
ESCAPED_BLOCKED_PAGE = r"https:\/\/huggingface.co\/datasets\/callanwu\/WebWalkerQA"
ESCAPED_BLOCKED_PAGE_NO_SCHEME = r"huggingface.co\/datasets\/callanwu\/WebWalkerQA"
ESCAPED_ALLOWED_PAGE = r"https:\/\/a.example\/x"

TEXT_FIELDS = [("hallucinations", "what"), ("missed_items", "item"), ("wrongly_included_items", "item")]


def stays_and_withheld(key: str, findings: list[Any]) -> tuple[list[Any], list[Any]]:
    """What is under ``key`` and under ``blocked_<key>`` afterwards, without the fields the report leaves empty."""
    report = withhold_blocked(ReportVerification.model_validate({key: findings})).model_dump(exclude_none=True)
    return report[key], report[f"blocked_{key}"]


@pytest.mark.parametrize("no_link", ["n/a", "none found", "-", "not available", " ", "N/A", "n.a.", "no page shows it"])
@pytest.mark.parametrize(("key", "text_field"), TEXT_FIELDS)
def test_text_without_a_link_as_evidence_leaves_a_finding_resting_on_the_blocked_page_it_names(
    key: str, text_field: str, no_link: str
) -> None:
    names_it = {text_field: f"gold, {BLOCKED_PAGE} lists 680 rows", "evidence_url": no_link}
    names_no_page = {text_field: "made-up quote", "evidence_url": no_link}
    stays, withheld = stays_and_withheld(key, [names_it, names_no_page])
    assert withheld == [names_it]
    assert stays == [names_no_page]


@pytest.mark.parametrize("page", [ESCAPED_BLOCKED_PAGE, ESCAPED_BLOCKED_PAGE_NO_SCHEME])
@pytest.mark.parametrize(
    ("key", "template"),
    [
        ("hallucinations", {"what": "see PAGE"}),
        ("hallucinations", {"what": "see PAGE", "evidence_url": "n/a"}),
        ("missed_items", "PAGE lists gold"),
        ("missed_items", {"item": "gold", "note": "by PAGE"}),
        ("wrongly_included_items", "PAGE lists gold"),
        ("wrongly_included_items", {"item": "gold", "note": "by PAGE"}),
    ],
)
def test_a_finding_whose_text_names_a_blocked_page_with_escaped_slashes_is_withheld(
    key: str, template: str | dict[str, str], page: str
) -> None:
    if isinstance(template, str):
        finding: Any = template.replace("PAGE", page)
        other: Any = r"https:\/\/a.example\/x lists silver"
    else:
        finding = {field: text.replace("PAGE", page) for field, text in template.items()}
        other = {field: text.replace("PAGE", ESCAPED_ALLOWED_PAGE) for field, text in template.items()}
    stays, withheld = stays_and_withheld(key, [finding, other])
    assert withheld == [finding]
    assert stays == [other]


@pytest.mark.parametrize("page", [ESCAPED_BLOCKED_PAGE, ESCAPED_BLOCKED_PAGE_NO_SCHEME])
@pytest.mark.parametrize(("key", "text_field"), TEXT_FIELDS)
def test_a_blocked_evidence_link_with_escaped_slashes_withholds_the_finding(
    key: str, text_field: str, page: str
) -> None:
    on_blocked = {text_field: "made-up quote", "evidence_url": page}
    on_allowed = {text_field: "made-up quote", "evidence_url": ESCAPED_ALLOWED_PAGE}
    stays, withheld = stays_and_withheld(key, [on_blocked, on_allowed])
    assert withheld == [on_blocked]
    assert stays == [on_allowed]


@pytest.mark.parametrize(
    "summary",
    [
        r"By https:\/\/huggingface.co\/datasets\/callanwu\/WebWalkerQA the answer is gold.",
        r"By huggingface.co\/datasets\/callanwu\/WebWalkerQA the answer is gold.",
    ],
)
def test_a_summary_naming_a_blocked_page_with_escaped_slashes_is_withheld_as_given(summary: str) -> None:
    report = withhold_blocked(ReportVerification.model_validate({"summary": summary}))
    assert report.blocked_summary == summary
    assert report.summary is None


@pytest.mark.parametrize(
    ("key", "given"),
    [
        ("missed_items", [f"gold: {BLOCKED_PAGE}; checked at https://a.example/x"]),
        ("wrongly_included_items", [f"gold: {BLOCKED_PAGE}; checked at https://a.example/x"]),
        ("summary", f"Part came from {BLOCKED_PAGE}; the checked part came from https://a.example/x."),
    ],
)
def test_a_finding_or_summary_with_allowed_and_blocked_links_stays(key: str, given: str | list[str]) -> None:
    report = withhold_blocked(ReportVerification.model_validate({key: given}))
    assert report.model_dump(exclude_none=True)[key] == given
    assert not getattr(report, f"blocked_{key}")


@pytest.mark.parametrize(
    ("key", "given"),
    [
        ("hallucinations", [{"what": "made-up quote", "evidence_url": "n/a"}]),
        ("missed_items", [{"item": "gold", "evidence_url": "none found"}]),
        ("wrongly_included_items", [{"item": "gold", "evidence_url": " "}]),
        ("hallucinations", [{"what": f"{BLOCKED_PAGE} lists 680 rows", "evidence_url": "https://a.example/x"}]),
        ("hallucinations", [{"what": f"{BLOCKED_PAGE} lists 680 rows", "evidence_url": "a.example/x"}]),
        ("hallucinations", [{"what": f"{BLOCKED_PAGE} lists 680 rows", "evidence_url": ESCAPED_ALLOWED_PAGE}]),
        ("hallucinations", [{"what": f"{BLOCKED_PAGE} lists 680 rows", "evidence_url": "see https://a.example/x"}]),
        ("hallucinations", [{"what": f"{BLOCKED_PAGE} lists 680 rows", "evidence_url": "shown on a.example/x."}]),
        ("missed_items", [{"item": f"gold, by {BLOCKED_PAGE}", "evidence_url": "https://a.example/x"}]),
        ("missed_items", [{"item": f"gold, by {BLOCKED_PAGE}", "evidence_url": "a.example/x"}]),
        ("missed_items", [{"item": f"gold, by {BLOCKED_PAGE}", "evidence_url": ESCAPED_ALLOWED_PAGE}]),
        ("wrongly_included_items", [{"item": f"gold, by {BLOCKED_PAGE}", "evidence_url": "https://a.example/x"}]),
        ("wrongly_included_items", [{"item": f"gold, by {BLOCKED_PAGE}", "evidence_url": "a.example/x"}]),
        ("wrongly_included_items", [{"item": f"gold, by {BLOCKED_PAGE}", "evidence_url": ESCAPED_ALLOWED_PAGE}]),
        ("summary", r"By https:\/\/a.example\/x it holds."),
    ],
)
def test_what_does_not_rest_on_a_blocked_page_stays_as_given(key: str, given: str | list[dict[str, str]]) -> None:
    report = withhold_blocked(ReportVerification.model_validate({key: given}))
    assert report.model_dump(exclude_none=True)[key] == given
    assert not getattr(report, f"blocked_{key}")


@pytest.mark.parametrize("evidence", ["results.json", "none.Page was withheld"])
def test_evidence_url_text_that_is_not_a_link_leaves_the_finding_resting_on_its_text(evidence: str) -> None:
    given = [{"what": f"{BLOCKED_PAGE} lists 680 rows", "evidence_url": evidence}]
    stays, withheld = stays_and_withheld("hallucinations", given)
    assert stays == []
    assert withheld == given


@pytest.mark.parametrize("word", ["Node.js", "ASP.NET", "index.html", "results.pdf"])
def test_a_word_that_looks_like_a_host_does_not_make_a_blocked_finding_count(word: str) -> None:
    given = [{"what": f"The answer omits the {word} release shown on {BLOCKED_PAGE}"}]
    stays, withheld = stays_and_withheld("hallucinations", given)
    assert stays == []
    assert withheld == given
