"""Whole pages: a version whose budgets set ``whole_page_chars`` reads all of a page once and shows its first part, and
a page that would not open is never evidence. web-evals-v1.0 does none of it.

The pages are made up, in lines of 100 characters that name their number (``L0012 ...``)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from fakes import COMP, REQ, V1, WHOLE_PAGES, FakeHTTP, FakeResponse, FakeTools, RouterEvidence, gather, with_evidence
from web_evals import JudgeError
from web_evals.errors import PageNotOpened
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.judge_version import JudgeVersion

URL = "https://stats.example/table"
OTHER = "https://other.example/report"
APP = "https://app.example/"
BLOCKED = "https://huggingface.co/datasets/cais/hle"
SHUT = f"could not open {URL}: CRAWL_TIMEOUT (HTTP 408)"
NO_TEXT = f"Fetched {URL} but it had no readable text."
OPENED_WITHOUT_TEXT = (
    "https://stats.example/table opened, but no text could be read from it. "
    "That says nothing about what the page states."
)


# --------------------------------------------------------------------------- made-up pages


def _lines(first: int, stop: int, says: dict[int, str] | None = None) -> str:
    """Lines ``first`` to ``stop - 1`` of a page, 100 characters each; line ``n`` says ``says[n]``."""
    told = says or {}
    return "".join(
        f"L{n:04d} {told.get(n, '')} {'lorem ipsum dolor sit amet ' * 4}"[:99] + "|" for n in range(first, stop)
    )


LONG = _lines(0, 840)
FIRST_PART = _lines(0, 80)
SHOWN = f"{FIRST_PART}\n\n[Only the first 8,000 of 84,000 characters are shown.]"
TOTAL = "Total: 47,312."
SHOWS_TOTAL = "Total: 47,312.\n\n[End of the page: all of it is shown.]"


def test_the_made_up_pages_have_the_lengths_the_tests_state() -> None:
    assert (len(LONG), len(FIRST_PART)) == (84_000, 8_000)
    assert LONG.startswith(FIRST_PART + "L0080 ")


# --------------------------------------------------------------------------- a fact-check that reads pages


def _fetch(url: str = URL) -> tuple[str, dict[str, Any]]:
    return "fetch_page", {"url": url}


def _turn(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """The verifier's turn asking for ``calls`` at once."""
    content = [{"toolUse": {"toolUseId": f"t{i}", "name": name, "input": args}} for i, (name, args) in enumerate(calls)]
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "usage": {"inputTokens": 1, "outputTokens": 1},
    }


SEARCH = _turn(("web_search", {"query": "q"}))


def _verified(url: str = URL, *, supports: bool = True) -> dict[str, Any]:
    """The verifier's report: one claim and one citation check, both resting on ``url``."""
    return {
        "claims": [{"claim": "c", "verdict": "supported", "evidence_url": url}],
        "citation_checks": [{"url": url, "claim": "c", "supports": supports}],
        "summary": "ok",
    }


def _fact_check(
    turns: list[dict[str, Any]],
    tools: Any,
    *,
    version: JudgeVersion = WHOLE_PAGES,
    verified: dict[str, Any] | None = None,
    attempts: int = 1,
) -> tuple[EvidenceReport, list[str]]:
    """A fact-check whose verifier takes ``turns`` and then reports ``verified``: its report, and the tool results the
    verifier was sent. ``attempts``: how often the verifier would do so, for a fact-check made again."""
    verify = [*turns, verified or _verified()]
    report, sent = gather([REQ, COMP, *verify * attempts], answer=f"A, see {URL}.", tools=tools, version=version)
    blocks = [block for message in sent[-1]["messages"] for block in message["content"]]
    results = [block["toolResult"]["content"][0]["text"] for block in blocks if "toolResult" in block]
    return report, [text.removeprefix("<tool_result>\n").removesuffix("\n</tool_result>") for text in results]


def _ask(
    *calls: tuple[str, dict[str, Any]],
    tools: FakeTools,
    version: JudgeVersion = WHOLE_PAGES,
    verified: dict[str, Any] | None = None,
) -> tuple[EvidenceReport, list[str]]:
    """A fact-check whose verifier searches the web, then makes ``calls`` one a turn: its report and their results."""
    turns = [SEARCH, *(_turn(call) for call in calls)]
    report, [_, *results] = _fact_check(turns, tools, version=version, verified=verified)
    assert len(results) == len(calls)
    return report, results


def _reads(tools: FakeTools) -> list[str]:
    """The URL of each page the provider was asked for."""
    return [asked for kind, asked, _ in tools.calls if kind == "fetch"]


def _pages(answers: dict[str, str | Exception]) -> Callable[[str], str]:
    def page(url: str) -> str:
        answer = answers[url]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return page


def _in_turn(*answers: str | Exception) -> Callable[[str], str]:
    """A page that answers each read with the next of ``answers``."""
    left = list(answers)

    def page(url: str) -> str:
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return page


def _verdicts(report: EvidenceReport) -> tuple[str | None, bool | None]:
    """What the report makes of the claim and of the citation check that rest on the page."""
    [claim], [citation] = report.verification.claims, report.verification.citation_checks
    return claim.verdict, citation.supports


def _no_search(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"results": []})


# --------------------------------------------------------------------------- web-evals-v1.0 stays as it is


def test_v1_shows_a_long_pages_first_8000_characters_and_nothing_else(
    http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, {"status": "success", "status_code": 200, "data": {"markdown": LONG}}))
    report, results = _fact_check([_turn(_fetch())], router_evidence("nimble", _no_search), version=V1)
    assert results == [FIRST_PART]
    assert report.pages is None


def test_v1_reads_the_page_of_every_call_by_the_url_as_given() -> None:
    tools = FakeTools(page=TOTAL)
    turns = [_turn(_fetch(f"{URL}#totals")), _turn(_fetch(f"{URL}#notes")), _turn(_fetch())]
    report, results = _fact_check(turns, tools, version=V1)
    assert _reads(tools) == [f"{URL}#totals", f"{URL}#notes", URL]
    assert results == [TOTAL] * 3 and report.pages is None


# --------------------------------------------------------------------------- reading a page


@pytest.mark.parametrize(
    ("page", "chars", "shown"),
    [
        (
            LONG,
            84_000,
            f"{FIRST_PART}\n\n[Only the first 8,000 of 84,000 characters are shown.]",
        ),
        (
            FIRST_PART + "X",
            8_001,
            f"{FIRST_PART}\n\n[Only the first 8,000 of 8,001 characters are shown.]",
        ),
        (FIRST_PART, 8_000, f"{FIRST_PART}\n\n[End of the page: all of it is shown.]"),
        ("Total: 47,312.", 14, "Total: 47,312.\n\n[End of the page: all of it is shown.]"),
        (
            _lines(0, 10_000)[:999_999],
            999_999,
            f"{FIRST_PART}\n\n[Only the first 8,000 of 999,999 characters are shown.]",
        ),
        (
            _lines(0, 10_000),
            1_000_000,
            f"{FIRST_PART}\n\n[Only the first 8,000 of 1,000,000 characters, and the page goes on beyond them "
            "are shown.]",
        ),
    ],
    ids=["long", "one-over", "exactly-the-first-part", "short", "one-under-the-whole-length", "the-whole-length"],
)
def test_a_page_read_shows_its_first_part_and_says_how_much_there_is(page: str, chars: int, shown: str) -> None:
    assert len(page) == chars
    tools = FakeTools(page=page)
    _, [result] = _ask(_fetch(), tools=tools)
    assert result == shown
    assert tools.calls[1:] == [("fetch", URL, {"page_chars": 1_000_000})]


def test_the_lengths_are_the_versions_own() -> None:
    page = _lines(0, 50)
    assert len(page) == 5_000
    tools = FakeTools(page=page)
    _, [result] = _ask(
        _fetch(), tools=tools, version=with_evidence(V1, budgets={"page_chars": 200, "whole_page_chars": 5_000})
    )
    assert result == (
        f"{_lines(0, 2)}\n\n[Only the first 200 of 5,000 characters, and the page goes on beyond them are shown.]"
    )
    assert tools.calls[1:] == [("fetch", URL, {"page_chars": 5_000})]


def test_a_page_without_text_says_that_this_shows_nothing() -> None:
    report, [result] = _ask(_fetch(), tools=FakeTools(page=NO_TEXT))
    assert result == OPENED_WITHOUT_TEXT
    assert report.tool_errors == 0


@pytest.mark.parametrize(
    ("provider", "reply", "body"),
    [
        (
            "exa",
            {"results": [{"text": LONG}], "statuses": [{"status": "success"}]},
            {"urls": [URL], "text": {"maxCharacters": 1000000}},
        ),
        (
            "parallel",
            {"results": [{"full_content": LONG, "excerpts": ["lorem"]}], "errors": []},
            {"urls": [URL], "advanced_settings": {"full_content": {"max_chars_per_result": 1000000}}},
        ),
        (
            "nimble",
            {"status": "success", "status_code": 200, "data": {"markdown": LONG}},
            {"url": URL, "formats": ["markdown"], "markdown_backend": "main_content"},
        ),
    ],
    ids=["exa", "parallel", "nimble"],
)
def test_each_provider_is_asked_once_for_the_whole_page(
    provider: str, reply: dict[str, Any], body: dict[str, Any], http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, reply))
    _, results = _fact_check([_turn(_fetch())] * 2, router_evidence(provider, _no_search))
    assert results == [SHOWN] * 2
    assert [post["json"] for post in http.posts] == [body]


# --------------------------------------------------------------------------- one read per page


def test_one_turns_calls_for_one_page_read_it_once() -> None:
    all_started = threading.Barrier(3)

    def page(url: str) -> str:
        with contextlib.suppress(threading.BrokenBarrierError):  # the other calls wait for this read
            all_started.wait(timeout=1)
        return LONG

    tools = FakeTools(page=page)
    together = _turn(_fetch(), _fetch(f"{URL}#totals"), _fetch())
    report, [_, *results] = _fact_check([SEARCH, together], tools)
    assert len(_reads(tools)) == 1 and results == [SHOWN] * 3
    assert report.tool_errors == 0


def test_two_pages_asked_for_in_one_turn_are_read_at_the_same_time() -> None:
    both_started = threading.Barrier(2, timeout=5)

    def page(url: str) -> str:
        both_started.wait()
        return LONG

    report, [_, *results] = _fact_check([SEARCH, _turn(_fetch(), _fetch(OTHER))], FakeTools(page=page))
    assert results == [SHOWN] * 2 and report.tool_errors == 0


def test_a_page_without_text_is_not_read_again() -> None:
    tools = FakeTools(page=NO_TEXT)
    _, results = _ask(_fetch(), _fetch(), tools=tools)
    assert _reads(tools) == [URL] and results == [OPENED_WITHOUT_TEXT] * 2


def test_urls_that_differ_before_the_fragment_are_different_pages() -> None:
    second = f"{URL}?page=2"
    tools = FakeTools(page=_pages({URL: "Total: 1", second: TOTAL}))
    _, [first_page, second_page] = _ask(_fetch(), _fetch(second), tools=tools)
    assert _reads(tools) == [URL, second]
    assert first_page.startswith("Total: 1\n") and second_page == SHOWS_TOTAL


def test_another_fact_check_reads_the_page_itself() -> None:
    tools = FakeTools(page=_in_turn("Total: 1", TOTAL))
    _, [before] = _ask(_fetch(), tools=tools)
    _, [after] = _ask(_fetch(), tools=tools)
    assert before.startswith("Total: 1\n") and after == SHOWS_TOTAL


@pytest.mark.parametrize("failure", [PageNotOpened(SHUT), RuntimeError("502")], ids=["not-opened", "failed"])
def test_a_page_whose_read_failed_is_read_again_by_the_next_call(failure: Exception) -> None:
    tools = FakeTools(page=_in_turn(failure, LONG))
    report, [failed, *shown] = _ask(_fetch(f"{URL}#totals"), _fetch(f"{URL}#notes"), _fetch(), tools=tools)
    assert _reads(tools) == [f"{URL}#totals", f"{URL}#notes"]  # each by the URL of its own call
    assert str(failure) in failed and shown == [SHOWN] * 2
    assert _verdicts(report) == ("supported", True)


# --------------------------------------------------------------------------- a page asked for with a "#..."


def _reported(report: EvidenceReport) -> list[tuple[str, str]]:
    """The URL and outcome of each page read the report lists."""
    assert report.pages is not None
    return [(page.url, page.status) for page in report.pages]


@pytest.mark.parametrize(
    ("provider", "reply", "body"),
    [
        (
            "exa",
            {"results": [{"text": "Total: 47,312."}], "statuses": [{"status": "success"}]},
            {"urls": ["https://stats.example/table#totals"], "text": {"maxCharacters": 1000000}},
        ),
        (
            "parallel",
            {"results": [{"full_content": "Total: 47,312.", "excerpts": ["Total"]}], "errors": []},
            {
                "urls": ["https://stats.example/table#totals"],
                "advanced_settings": {"full_content": {"max_chars_per_result": 1000000}},
            },
        ),
        (
            "nimble",
            {"status": "success", "status_code": 200, "data": {"markdown": "Total: 47,312."}},
            {
                "url": "https://stats.example/table#totals",
                "formats": ["markdown"],
                "markdown_backend": "main_content",
            },
        ),
    ],
    ids=["exa", "parallel", "nimble"],
)
def test_each_provider_is_asked_for_the_url_with_its_fragment(
    provider: str, reply: dict[str, Any], body: dict[str, Any], http: FakeHTTP, router_evidence: RouterEvidence
) -> None:
    http.replies.append(FakeResponse(200, reply))
    turns = [_turn(_fetch(f"{URL}#totals")), _turn(_fetch(f"{URL}#notes"))]
    report, results = _fact_check(turns, router_evidence(provider, _no_search))
    assert [post["json"] for post in http.posts] == [body]
    assert results == [SHOWS_TOTAL] * 2 and _reported(report) == [("https://stats.example/table#totals", "read")]


@pytest.mark.parametrize(
    ("calls", "first"),
    [
        ([_fetch(f"{URL}#totals"), _fetch(f"{URL}#notes"), _fetch()], "https://stats.example/table#totals"),
        ([_fetch(), _fetch(f"{URL}#totals"), _fetch(f"{URL}#notes")], "https://stats.example/table"),
    ],
    ids=["read-with-a-fragment", "without-a-fragment"],
)
def test_a_page_is_read_once_by_the_url_it_was_first_asked_for_with(
    calls: list[tuple[str, dict[str, Any]]], first: str
) -> None:
    tools = FakeTools(page=TOTAL)
    report, results = _fact_check([_turn(call) for call in calls], tools)
    assert _reads(tools) == [first] and _reported(report) == [(first, "read")]
    assert results == [SHOWS_TOTAL] * 3


@pytest.mark.parametrize("mark", ["#/", "#!/"])
def test_an_apps_routes_after_the_fragment_mark_are_different_pages(mark: str) -> None:
    urls = [APP, f"{APP}{mark}reports/2024", f"{APP}{mark}reports/2025"]
    tools = FakeTools(page=_pages({url: f"Total: {n}" for n, url in enumerate(urls)}))
    calls = [_turn(_fetch(url)) for url in (*urls, urls[1])]
    report, results = _fact_check(calls, tools)
    assert _reads(tools) == urls and _reported(report) == [(url, "read") for url in urls]
    assert [result.partition("\n")[0] for result in results] == ["Total: 0", "Total: 1", "Total: 2", "Total: 1"]


def test_one_turns_calls_for_a_page_read_it_once_by_one_of_their_urls() -> None:
    # They run at the same time, so any of them may come first.
    calls = [_fetch(f"{URL}#totals"), _fetch(f"{URL}#notes"), _fetch(f"{URL}#sources")]
    tools = FakeTools(page=TOTAL)
    report, results = _fact_check([_turn(*calls)], tools)
    reads = _reads(tools)
    assert len(reads) == 1 and reads[0] in [args["url"] for _, args in calls]
    assert _reported(report) == [(reads[0], "read")] and results == [SHOWS_TOTAL] * 3


# --------------------------------------------------------------------------- a page that could not be opened


@pytest.mark.usefixtures("no_backoff")
@pytest.mark.parametrize("supports", [True, False])
def test_a_fact_check_whose_only_page_would_not_open_finishes_without_it(supports: bool) -> None:
    tools = FakeTools(page=_pages({URL: PageNotOpened(SHUT)}))
    report, [result] = _fact_check([_turn(_fetch())], tools, verified=_verified(supports=supports), attempts=3)
    assert result.startswith("The page was not read: ") and SHUT in result
    assert _reads(tools) == [URL] and report.tool_errors == 0
    [claim], [citation] = report.verification.claims, report.verification.citation_checks
    assert (claim.verdict, claim.verifier_verdict) == ("unverifiable", "supported")
    assert (citation.supports, citation.verifier_supports) == (None, supports)


def test_a_claim_stands_on_a_page_a_search_showed_though_it_would_not_open() -> None:
    tools = FakeTools(results=f"- Table | {URL}\n  total 47,312", page=_pages({URL: PageNotOpened(SHUT)}))
    report, [result] = _ask(_fetch(), tools=tools)
    assert result.startswith("The page was not read: ") and report.tool_errors == 0
    assert [claim.verdict for claim in report.verification.claims] == ["supported"]


def test_the_verifier_is_told_the_providers_reason(http: FakeHTTP, router_evidence: RouterEvidence) -> None:
    timeout = {"status": "error", "error": {"tag": "CRAWL_TIMEOUT", "httpStatusCode": 408}}
    http.replies.append(FakeResponse(200, {"results": [], "statuses": [timeout]}))
    report, [result] = _fact_check([_turn(_fetch())], router_evidence("exa", _no_search))
    assert result.startswith("The page was not read: ")
    assert "could not open https://stats.example/table: CRAWL_TIMEOUT (HTTP 408)" in result
    assert report.tool_errors == 0 and _verdicts(report) == ("unverifiable", None)


def test_any_other_failed_page_read_is_a_tool_error() -> None:
    report, [result] = _ask(_fetch(), tools=FakeTools(page=_pages({URL: RuntimeError("502 bad gateway")})))
    assert result.startswith("Tool error") and "502 bad gateway" in result
    assert report.tool_errors == 1 and _verdicts(report) == ("unverifiable", None)


@pytest.mark.usefixtures("no_backoff")
def test_a_fact_check_whose_every_page_read_failed_otherwise_is_an_error() -> None:
    tools = FakeTools(page=_pages({URL: RuntimeError("502")}))
    with pytest.raises(JudgeError, match="no web results"):
        _fact_check([_turn(_fetch())], tools, attempts=3)
    assert _reads(tools) == [URL, URL, URL]


@pytest.mark.usefixtures("no_backoff")
def test_a_page_that_would_not_open_keeps_the_fact_check_from_failing_on_other_errors() -> None:
    tools = FakeTools(page=_pages({URL: PageNotOpened(SHUT), OTHER: RuntimeError("502")}))
    report, results = _fact_check([_turn(_fetch(OTHER)), _turn(_fetch())], tools, attempts=3)
    assert len(results) == 2 and results[0].startswith("Tool error")
    assert _reads(tools) == [OTHER, URL] and report.tool_errors == 1


# --------------------------------------------------------------------------- what the report lists


def test_a_blocked_page_is_refused_and_not_listed() -> None:
    tools = FakeTools(page=LONG)
    report, [refused] = _ask(_fetch(BLOCKED), tools=tools)
    assert refused.startswith(f"Page withheld: {BLOCKED}")
    assert _reads(tools) == [] and report.pages == []


def test_the_report_lists_each_page_read_in_order() -> None:
    empty, shut, huge = "https://empty.example", "https://shut.example", "https://huge.example"
    whole_length = _lines(0, 10_000)
    assert len(whole_length) == 1_000_000
    error = f"could not open {shut}: blocked (HTTP 403)"
    pages = {
        huge: whole_length,
        empty: f"Fetched {empty} but it had no readable text.",
        URL: LONG,
        shut: PageNotOpened(error),
    }
    calls = [_fetch(url) for url in (URL, URL, empty, shut, huge, URL)]
    report, _ = _ask(*calls, tools=FakeTools(page=_pages(pages)))
    assert report.pages is not None
    assert [(page.url, page.status) for page in report.pages] == [
        (URL, "read"), (empty, "empty"), (shut, "not_opened"), (huge, "read"),
    ]  # fmt: skip
    read, _, failed, cut = report.pages
    assert (read.chars, read.whole, read.error) == (84_000, True, None)
    assert (cut.chars, cut.whole, cut.error) == (1_000_000, False, None)
    assert failed.error is not None and error in failed.error


def test_the_report_knows_a_page_one_character_short_of_the_whole_length_ended() -> None:
    page = _lines(0, 10_000)[:999_999]
    assert len(page) == 999_999
    report, _ = _ask(_fetch(), tools=FakeTools(page=page))
    assert report.pages is not None
    assert [(read.chars, read.whole) for read in report.pages] == [(999_999, True)]


@pytest.mark.parametrize("failure", [PageNotOpened(SHUT), RuntimeError("502")], ids=["not-opened", "failed"])
def test_the_report_lists_a_failed_read_and_the_one_that_followed(failure: Exception) -> None:
    report, _ = _ask(_fetch(), _fetch(), tools=FakeTools(page=_in_turn(failure, LONG)))
    assert report.pages is not None
    assert [(page.url, page.status, page.chars) for page in report.pages] == [
        (URL, "not_opened", None),
        (URL, "read", 84_000),
    ]
    assert str(failure) in (report.pages[0].error or "")
