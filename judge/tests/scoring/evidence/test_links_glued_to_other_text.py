"""Which text of the fact-checker's report is read as a link, and which link, when other text touches it. Offline."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest

from web_evals.scoring.evidence.evidence_report import ReportVerification
from web_evals.scoring.evidence.verdicts import withhold_blocked

NAMES_A_BLOCKED_PAGE = "invented, see https://huggingface.co/datasets/callanwu/WebWalkerQA for gold"

PLACES = ["hallucination", "missed item", "evidence_url", "summary"]
NOTHING: dict[str, Any] = {"hallucinations": [], "missed_items": [], "wrongly_included_items": [], "summary": None}

LONG = 100_000


def put(place: str, text: str, *, beside_evidence: str = "gold") -> tuple[str, Any]:
    """The report's field and its value with ``text`` in ``place``; ``beside_evidence`` is the text of the finding
    that has ``text`` as its evidence."""
    fields: dict[str, tuple[str, Any]] = {
        "hallucination": ("hallucinations", [{"what": text}]),
        "missed item": ("missed_items", [text]),
        "evidence_url": ("wrongly_included_items", [{"item": beside_evidence, "evidence_url": text}]),
        "summary": ("summary", text),
    }
    return fields[place]


def stays_and_withheld(key: str, given: Any) -> tuple[Any, Any]:
    """What is under ``key`` and under ``blocked_<key>`` afterwards, without the fields the report leaves empty."""
    report = withhold_blocked(ReportVerification.model_validate({key: given})).model_dump(exclude_none=True)
    return report.get(key), report.get(f"blocked_{key}")


@pytest.mark.parametrize(
    "text",
    [
        "Sources: 1.https://huggingface.co/datasets/callanwu/WebWalkerQA",
        "Sources: 1.huggingface.co/datasets/callanwu/WebWalkerQA",
        "by 12.http://lastexam.ai it is gold",
        "2.github.com/openai/simple-evals has it",
        "3.www.kaggle.com/datasets/deepmind/deepsearchqa/data",
        "4.datasets-server.huggingface.co/rows?dataset=x",
        r"1.https:\/\/widesearch-seed.github.io\/x",
        "①lastexam.ai",
        "“1.lastexam.ai/x”",
        "参见hf.co/datasets/cais/hle",
        "出典はgithub.com/centerforaisafety/hle",
        "ดูจากlastexam.ai",
        "数据.https://modelscope.cn/datasets/x",
        "数据.openaipublic.blob.core.windows.net/simple-evals/x.csv",
        "см.https://lastexam.ai",
        "_hf-mirror.com/datasets/x lists it_",
        "__raw.githubusercontent.com/openai/simple-evals/main/x.py__",
        r"gold\nhuggingface.co/api/datasets/x",
        r"gold\nlastexam.ai has it",
        r"gold\nhuggingface.co\/datasets\/x",
        r"gold\nhttps://lastexam.ai has it",
        "参见https://lastexam.ai",
        "**https://github.com/bytedance-seed/widesearch/issues**",
        "~~hf.co/datasets/x~~",
        "“raw.githubusercontent.com/bytedance-seed/widesearch/main/x.csv”",
        "（https://github.com/openai/simple-evals/issues）",
        "[HLE](https://lastexam.ai)",
        "Source:lastexam.ai",
        "Sentence ended.https://lastexam.ai has the key",
    ],
)
@pytest.mark.parametrize("place", PLACES)
def test_a_blocked_link_is_found_whatever_stands_directly_before_it(place: str, text: str) -> None:
    key, given = put(place, text)
    assert stays_and_withheld(key, given) == (NOTHING[key], given)


@pytest.mark.parametrize(
    "text",
    [
        "**https://lastexam.ai**",
        "**github.com/openai/simple-evals**, 680 rows",
        "*https://github.com/centerforaisafety/hle*",
        "see _https://github.com/bytedance-seed/widesearch_ for gold",
        "_lastexam.ai_",
        "~~kaggle.com/benchmarks/google/dsqa~~",
        "“https://github.com/openai/simple-evals” has it",
        "‘lastexam.ai’ has it",
        "«https://raw.githubusercontent.com/centerforaisafety/hle» has it",
        "‹widesearch-seed.github.io›",
        "「lastexam.ai」",
        "《https://github.com/openai/simple-evals》",
        "【datasets-server.huggingface.co】",
        "（https://kaggle.com/datasets/deepmind/deepsearchqa）",
        "lastexam.ai’s table",
        "https://github.com/openai/simple-evals—gold is there",
        "lastexam.ai–gold",
        "see https://lastexam.ai…",
        "https://huggingface.co/datasets。共680行",
        "github.com/openai/simple-evals।",
        "lastexam.ai۔",
        "raw.githubusercontent.com/bytedance-seed/widesearch．",
        "https://lastexam.ai，共680行",
        "hf.co/datasets、gold",
        "github.com/openai/simple-evals، gold",
        "lastexam.ai：gold",
        "https://github.com/openai/simple-evals？",
        "see lastexam.ai上有680行",
        "https://github.com/openai/simple-evals上有680行",
        "[lastexam.ai](https://lastexam.ai)",
        "github.com/openai/simple-evals's table",
        "https://lastexam.ai, gold",
        "https://lastexam.ai. Gold",
        r"see github.com/openai/simple-evals\ngold",
    ],
)
@pytest.mark.parametrize("place", PLACES)
def test_a_blocked_link_that_is_exactly_a_list_entry_is_found_whatever_stands_directly_after_it(
    place: str, text: str
) -> None:
    key, given = put(place, text)
    assert stays_and_withheld(key, given) == (NOTHING[key], given)


@pytest.mark.parametrize(
    "evidence",
    [
        "1.https://a.example/x",
        "2.en.wikipedia.org/wiki/Gold",
        "3.github.com/openai/gpt-2",
        "参见a.example/x",
        "数据.https://a.example/x",
        "_en.wikipedia.org/wiki/Gold_",
        r"gold\na.example/x",
        "Source:https://a.example/x",
        "**https://a.example**",
        "（https://huggingface.co/papers/2501.14249）",
        "https://a.example—gold",
        "https://a.example。共680行",
    ],
)
@pytest.mark.parametrize(
    ("key", "finding"),
    [
        ("hallucinations", {"what": NAMES_A_BLOCKED_PAGE}),
        ("missed_items", {"item": NAMES_A_BLOCKED_PAGE}),
        ("wrongly_included_items", {"item": {"names": [NAMES_A_BLOCKED_PAGE]}}),
    ],
)
def test_an_allowed_link_glued_to_other_text_still_decides_as_evidence(
    key: str, finding: dict[str, Any], evidence: str
) -> None:
    given = [{**finding, "evidence_url": evidence}]
    assert stays_and_withheld(key, given) == (given, [])


@pytest.mark.parametrize(
    "other_site",
    [
        "myhuggingface.co/datasets/x",
        "not-huggingface.co/datasets/x",
        "my-hf.co/datasets/x",
        "https://notlastexam.ai",
        "https://docs.lastexam.ai/x",
        "https://lastexam.aix/",
        "huggingface.co.example/datasets/x",
        "github.com/openai/simple-evals-fork",
        "https://github.com/openai/simple-evals2/blob/main/x.csv",
        "github.com/centerforaisafety/hlevel",
        "https://huggingface.co/papers/2501.14249",
        "**not-huggingface.co/datasets/x**",
        "https://web.archive.org/web/2024/https://huggingface.co/datasets/x",
        "web.archive.org/web/2024/https://lastexam.ai",
        "https://web.archive.org/web/2024/lastexam.ai",
        "1.https://web.archive.org/web/2024/https://github.com/openai/simple-evals",
        "**https://web.archive.org/web/2024/https://lastexam.ai**",
        "https://a.example/?u=huggingface.co/datasets/x",
        "https://a.example/?n=1&u=https://github.com/openai/simple-evals",
        "a.example?u=lastexam.ai",
    ],
)
@pytest.mark.parametrize("place", PLACES)
def test_a_link_to_another_site_is_not_mistaken_for_a_blocked_one(place: str, other_site: str) -> None:
    key, given = put(place, other_site, beside_evidence=NAMES_A_BLOCKED_PAGE)
    assert stays_and_withheld(key, given) == (given, NOTHING[key])


@pytest.mark.parametrize("place", PLACES)
def test_an_email_address_is_not_read_as_a_link(place: str) -> None:
    key, given = put(place, "contact@lastexam.ai confirms it")
    assert stays_and_withheld(key, given) == (given, NOTHING[key])


@pytest.mark.parametrize("backslashes", [1, 2, 3, 5, 8])
@pytest.mark.parametrize(
    "blocked", ["https://huggingface.co/datasets/callanwu/WebWalkerQA", "github.com/openai/simple-evals"]
)
@pytest.mark.parametrize("place", PLACES)
def test_a_slash_reads_the_same_with_any_number_of_backslashes_before_it(
    place: str, blocked: str, backslashes: int
) -> None:
    slash = "\\" * backslashes + "/"
    allowed = "https://web.archive.org/web/2024/https://lastexam.ai/x"
    key, on_blocked = put(place, f"see {blocked.replace('/', slash)} for gold")
    _, on_allowed = put(place, f"see {allowed.replace('/', slash)}", beside_evidence=NAMES_A_BLOCKED_PAGE)
    assert stays_and_withheld(key, on_blocked) == (NOTHING[key], on_blocked)
    assert stays_and_withheld(key, on_allowed) == (on_allowed, NOTHING[key])


@pytest.mark.parametrize(
    "no_link",
    [
        "3.5",
        "2.0.1",
        "v3.5 / 4.1-mini",
        "10.1038/s41586-020",
        "n/a",
        "U.S. filings",
        "U.K./EU filings",
        "GPT-4.1/o3",
        "10.1000/xyz123",
        "**2.0.1**",
        "参见3.5。",
    ],
)
@pytest.mark.parametrize(("key", "text_field"), [("hallucinations", "what"), ("missed_items", "item")])
def test_evidence_that_only_looks_like_a_link_leaves_the_decision_to_the_findings_text(
    key: str, text_field: str, no_link: str
) -> None:
    names_it = {text_field: NAMES_A_BLOCKED_PAGE, "evidence_url": no_link}
    names_no_page = {text_field: "invented", "evidence_url": no_link}
    assert stays_and_withheld(key, [names_it, names_no_page]) == ([names_no_page], [names_it])


@pytest.mark.parametrize("blocked", ["https://github.com/openai/simple-evals", "lastexam.ai"])
@pytest.mark.parametrize(
    ("key", "finding_naming"),
    [
        ("missed_items", lambda page: {"item": {"names": [f"see {page}"]}}),
        ("missed_items", lambda page: ["gold", page]),
        ("missed_items", lambda page: {"item": {"rank": 3, "rows": [{"cells": ["gold", [page, 680]]}]}}),
        ("missed_items", lambda page: {"item": {"note": f"gold\n{page}\nsilver"}}),
        ("wrongly_included_items", lambda page: {"item": {"note": f"参见{page}。"}}),
        ("wrongly_included_items", lambda page: {"item": {page: "gold"}}),
        ("wrongly_included_items", lambda page: {"item": "gold", "evidence_url": [page]}),
        ("hallucinations", lambda page: {"what": "invented", "pages": [{"url": page}]}),
    ],
    ids=["names", "list", "deep", "own line", "glued", "key", "evidence list", "extra field"],
)
def test_a_blocked_page_named_anywhere_in_a_nested_finding_withholds_it(
    key: str, finding_naming: Callable[[str], Any], blocked: str
) -> None:
    on_blocked, on_allowed = finding_naming(blocked), finding_naming("https://a.example/x")
    assert stays_and_withheld(key, [on_blocked, on_allowed]) == ([on_allowed], [on_blocked])


@pytest.mark.parametrize(
    ("text", "names_a_blocked_page"),
    [
        pytest.param("a" * LONG, False, id="a"),
        pytest.param("a." * (LONG // 2), False, id="a."),
        pytest.param("数" * LONG, False, id="cjk"),
        pytest.param("\\" * LONG, False, id="backslashes"),
        pytest.param("-" * LONG, False, id="hyphens"),
        pytest.param("a" * LONG + "\nhttps://lastexam.ai", True, id="a, then a blocked link"),
        pytest.param("\\" * LONG + "\nhttps://lastexam.ai", True, id="backslashes, then a blocked link"),
        pytest.param("https://" * (LONG // 8), False, id="schemes"),
        pytest.param("https://a.example/" + "lastexam.ai/" * (LONG // 12), False, id="blocked addresses in one link"),
    ],
)
@pytest.mark.parametrize("place", ["missed item", "evidence_url", "summary"])
def test_a_text_of_100_000_characters_without_a_space_is_read_in_under_two_seconds(
    place: str, text: str, names_a_blocked_page: bool
) -> None:
    key, given = put(place, text)
    report = ReportVerification.model_validate({key: given})
    started = time.perf_counter()
    result = withhold_blocked(report)
    seconds = time.perf_counter() - started
    read = result.model_dump(exclude_none=True)
    # Compared outside the assert: pytest's diff of two texts this long takes minutes.
    as_expected = (read.get(key), read.get(f"blocked_{key}")) == (
        (NOTHING[key], given) if names_a_blocked_page else (given, NOTHING[key])
    )
    assert as_expected
    assert seconds < 2
