"""Judge answer formatting is part of the judge version."""

from __future__ import annotations

import pytest

from fakes import V1
from web_evals import Citation
from web_evals.scoring.answer_format import format_answer_for_judge
from web_evals.scoring.judge_version import AnswerFormat

CITATION = Citation(url="https://example.com/company-info", title="Corporate Info")


def test_v1_uses_compact_citations_and_a_100k_limit() -> None:
    text = format_answer_for_judge("x" * 99_000, [CITATION], version_file=V1)
    assert "[truncated for judge" not in text
    assert text.endswith("[1] Corporate Info — https://example.com/company-info")
    assert "[truncated for judge; original_chars=100001]" in format_answer_for_judge("x" * 100_001, version_file=V1)


def test_the_version_sets_the_format() -> None:
    version_file = V1
    plain = version_file.model_copy(update={"answer_format": AnswerFormat(max_chars=999, compact_citations=False)})
    assert format_answer_for_judge("answer", [CITATION], version_file=plain).endswith(
        "- {'index': 1, 'title': 'Corporate Info', 'url': 'https://example.com/company-info'}"
    )
    short = version_file.model_copy(update={"answer_format": AnswerFormat(max_chars=10, compact_citations=True)})
    truncated = format_answer_for_judge("x" * 50, version_file=short)
    assert truncated.startswith("x" * 10 + "\n…[truncated for judge")


def test_compact_citation_without_a_title() -> None:
    text = format_answer_for_judge("a", [Citation(url="https://x.io")], version_file=V1)
    assert text.endswith("[1] https://x.io")


@pytest.mark.parametrize(
    ("citation", "compact"),
    [
        (Citation(url="", title='It\'s "quoted"'), True),  # compact, but no URL to show
        (Citation(url="", title=None), True),
        (Citation(url="https://x.io/é", title="line\nbreak"), False),
    ],
)
def test_a_citation_shown_in_full_reads_as_it_always_has(citation: Citation, compact: bool) -> None:
    version_file = V1.model_copy(update={"answer_format": AnswerFormat(max_chars=999, compact_citations=compact)})
    frozen = {"index": 1, "title": citation.title, "url": citation.url}  # once printed as this dict
    assert format_answer_for_judge("a", [citation], version_file=version_file).endswith(f"- {frozen}")


def test_truncation_cuts_the_answer_and_keeps_its_sources() -> None:
    text = format_answer_for_judge("x" * 100_500, [CITATION], version_file=V1)
    assert text.endswith("Sources:\n[1] Corporate Info — https://example.com/company-info")
    assert "[truncated for judge; original_chars=" in text
    assert len(text) < 100_100


def test_sources_past_half_the_limit_are_cut_too_so_the_answer_keeps_its_share() -> None:
    # 2,000 citations once made a 262k-char prompt against a 100k limit, with no room left for the answer.
    citations = [Citation(url=f"https://example.com/{'p' * 100}/{n}", title="Page") for n in range(2_000)]
    text = format_answer_for_judge("x" * 60_000, citations, version_file=V1)
    assert len(text) < 100_200
    assert text.startswith("x" * 49_000) and "[truncated for judge; original_chars=" in text
    assert "[1] Page — https://example.com/" in text and "more sources cut for judge]" in text
    assert "[2000] Page" not in text


def test_many_sources_with_a_short_answer_keep_the_whole_answer() -> None:
    citations = [Citation(url=f"https://example.com/{'p' * 100}/{n}", title="Page") for n in range(2_000)]
    text = format_answer_for_judge("the answer", citations, version_file=V1)
    assert text.startswith("the answer\n\nSources:\n[1] Page") and "[truncated for judge" not in text
    assert len(text) < 100_200 and "more sources cut for judge]" in text
