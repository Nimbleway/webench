"""Whole pages: a version whose budgets set ``whole_page_chars`` reads all of a page once, shows its first part, and
searches the rest with ``find_in_page``; a page that would not open is never evidence. web-evals-v1.0 does none of it.

The pages are made up, in lines of 100 characters that name their number (``L0012 ...``). A passage is 1,500 characters
and starts 1,200 after the one before, so the first is lines 0 to 14, the second lines 12 to 26, and so on."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from fakes import COMP, REQ, V1, WHOLE_PAGES, FakeHTTP, FakeResponse, FakeTools, RouterEvidence, gather, with_evidence
from web_evals import JudgeError
from web_evals.errors import EvidenceAuthError, PageNotOpened
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.evidence.verifier import check_tools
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


def _put(page: str, at: int, text: str) -> str:
    """``page`` with ``text`` written over it from character ``at``."""
    return page[:at] + text + page[at + len(text) :]


LONG = _lines(0, 840)
FIRST_PART = _lines(0, 80)
SHOWN = (
    f"{FIRST_PART}\n\n[Only the first 8,000 of 84,000 characters are shown. Use find_in_page to search the whole page.]"
)
TOTAL = "Total: 47,312."
SHOWS_TOTAL = "Total: 47,312.\n\n[End of the page: all of it is shown.]"


def test_the_made_up_pages_have_the_lengths_the_tests_state() -> None:
    assert (len(LONG), len(FIRST_PART), len(_lines(696, 711))) == (84_000, 8_000, 1_500)
    assert LONG.startswith(FIRST_PART + "L0080 ")


# --------------------------------------------------------------------------- a fact-check that reads pages


def _fetch(url: str = URL) -> tuple[str, dict[str, Any]]:
    return "fetch_page", {"url": url}


def _find(text: str, url: str = URL) -> tuple[str, dict[str, Any]]:
    return "find_in_page", {"url": url, "text": text}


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


def test_v1_offers_only_the_search_and_the_page_read() -> None:
    _, sent = gather([REQ, COMP, _turn(_fetch()), _verified()], answer=f"A, see {URL}.")
    assert [tool["toolSpec"]["name"] for tool in sent[-1]["toolConfig"]["tools"]] == ["web_search", "fetch_page"]


def test_v1_knows_no_find_in_page() -> None:
    tools = FakeTools(page=LONG)
    _, [result] = _ask(_find("lorem"), tools=tools, version=V1)
    assert result == "Unknown tool find_in_page" and _reads(tools) == []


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
            f"{FIRST_PART}\n\n[Only the first 8,000 of 84,000 characters are shown. "
            "Use find_in_page to search the whole page.]",
        ),
        (
            FIRST_PART + "X",
            8_001,
            f"{FIRST_PART}\n\n[Only the first 8,000 of 8,001 characters are shown. "
            "Use find_in_page to search the whole page.]",
        ),
        (FIRST_PART, 8_000, f"{FIRST_PART}\n\n[End of the page: all of it is shown.]"),
        ("Total: 47,312.", 14, "Total: 47,312.\n\n[End of the page: all of it is shown.]"),
        (
            _lines(0, 10_000)[:999_999],
            999_999,
            f"{FIRST_PART}\n\n[Only the first 8,000 of 999,999 characters are shown. "
            "Use find_in_page to search the whole page.]",
        ),
        (
            _lines(0, 10_000),
            1_000_000,
            f"{FIRST_PART}\n\n[Only the first 8,000 of 1,000,000 characters, and the page goes on beyond them "
            "are shown. Use find_in_page to search the whole page.]",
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
    )  # this version doesn't offer find_in_page, so it isn't named
    assert tools.calls[1:] == [("fetch", URL, {"page_chars": 5_000})]


@pytest.mark.parametrize("call", [_fetch(), _find("no readable text")], ids=["fetch_page", "find_in_page"])
def test_a_page_without_text_says_that_this_shows_nothing(call: tuple[str, dict[str, Any]]) -> None:
    report, [result] = _ask(call, tools=FakeTools(page=NO_TEXT))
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
    _, [shown, found] = _fact_check([_turn(_fetch()), _turn(_find("L0835"))], router_evidence(provider, _no_search))
    assert shown == SHOWN
    assert found == f"Found in 1 passage(s) of 84,000 characters.\n\n[...] {_lines(828, 840)} [...]"
    assert [post["json"] for post in http.posts] == [body]


# --------------------------------------------------------------------------- searching a page: found


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("Net income of 47,312 crore", "Net income of 47,312 crore"),
        ("47312", "Net income of 47,312 crore"),
        ("47,312", "Net income of 47312 crore"),
        ("1234567", "a total of 1,234,567, up from last year"),
        ("NET INCOME", "Net income of 47,312 crore"),
        ("net income 47,312", "| Net income | 47,312 |"),
        ("fiscal year end", "at (fiscal) Year-end"),
        ("3.5", "grew 3.5% in a year"),
        ("売上高", "売上高 47,312"),
    ],
)
def test_a_value_beyond_the_part_shown_is_found(text: str, on_page: str) -> None:
    says = {700: on_page}
    page = _lines(0, 840, says)
    assert len(page) == 84_000 and page.index(on_page) == 70_006
    tools = FakeTools(page=page)
    _, [shown, found] = _ask(_fetch(), _find(text), tools=tools)
    assert on_page not in shown
    assert found == f"Found in 1 passage(s) of 84,000 characters.\n\n[...] {_lines(696, 711, says)} [...]"
    assert _reads(tools) == [URL]


@pytest.mark.parametrize(
    ("at", "start", "stop"),
    [(1_195, 0, 1_500), (1_495, 1_200, 2_700)],
    ids=["where-the-second-starts", "where-the-first-ends"],
)
def test_a_value_on_the_border_of_two_passages_is_found_whole(at: int, start: int, stop: int) -> None:
    page = _put(_lines(0, 30), at - 1, " 48,516,092 ")
    assert len(page) == 3_000 and page.index("48,516,092") == at
    _, [found] = _ask(_find("48516092"), tools=FakeTools(page=page))
    assert found == f"Found in 1 passage(s) of 3,000 characters.\n\n[...] {page[start:stop]} [...]"


def test_a_value_that_two_passages_share_is_found_in_both() -> None:
    says = {13: "Net income 47,312"}
    page = _lines(0, 30, says)
    assert len(page) == 3_000
    _, [found] = _ask(_find("net income"), tools=FakeTools(page=page))
    assert found == (
        f"Found in 2 passage(s) of 3,000 characters.\n\n[...] {_lines(0, 15, says)} [...]"
        f"\n\n[...] {_lines(12, 27, says)} [...]"
    )


@pytest.mark.parametrize(
    ("says", "count"),
    [
        (dict.fromkeys((5, 101, 317, 319, 509), "Net income 47,312"), 4),
        (dict.fromkeys((5, 101, 317, 319, 509, 700), "Net income 47,312"), 5),
    ],
    ids=["four", "five"],
)
def test_the_first_four_passages_that_hold_the_text_are_shown(says: dict[int, str], count: int) -> None:
    page = _lines(0, 840, says)
    assert len(page) == 84_000
    _, [found] = _ask(_find("net income 47312"), tools=FakeTools(page=page))
    assert found == (
        f"Found in {count} passage(s) of 84,000 characters."
        f"\n\n[...] {_lines(0, 15, says)} [...]"
        f"\n\n[...] {_lines(96, 111, says)} [...]"
        f"\n\n[...] {_lines(312, 327, says)} [...]"
        f"\n\n[...] {_lines(504, 519, says)} [...]"
    )


# --------------------------------------------------------------------------- searching a page: not found


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("2024", "order 120245 shipped"),
        ("35", "grew 3.5 percent"),
        ("312", "a total of 47,312 units"),
        ("47312", "a total of 147,312 units"),
        ("port", "two airports"),
        ("rich", "the city of Zürich"),
    ],
)
def test_a_part_of_a_longer_word_or_number_is_not_a_match(text: str, on_page: str) -> None:
    page = _lines(0, 10, {4: on_page})
    assert len(page) == 1_000 and on_page in page
    _, [found] = _ask(_find(text), tools=FakeTools(page=page))
    assert found == "Not found word for word in 1,000 characters."


@pytest.mark.parametrize(("at", "number"), [(1_198, "312024"), (1_496, "202431")], ids=["start", "end"])
def test_a_number_cut_by_a_passages_border_is_not_a_match_for_its_part(at: int, number: str) -> None:
    page = _put(_lines(0, 30), at - 1, f" {number} ")
    assert len(page) == 3_000 and "2024" in (page[1_200:1_204], page[1_496:1_500])
    _, [found] = _ask(_find("2024"), tools=FakeTools(page=page))
    assert found == "Not found word for word in 3,000 characters."


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("Rotterdam harbour crane tonnage", "the harbour of Rotterdam"),
        ("Rotterdam harbour crane", "the harbour of Rotterdam"),
        ("Rotterdam tonnage", "the harbour of ROTTERDAM"),
        ("harbour harbour harbour Rotterdam crane tonnage", "the harbour of Rotterdam"),
    ],
    ids=["two-of-four", "two-of-three", "one-of-two", "two-of-four-different-words"],
)
def test_the_closest_passage_is_shown_when_it_holds_half_of_the_words(text: str, on_page: str) -> None:
    says = {317: on_page}
    page = _lines(0, 840, says)
    assert len(page) == 84_000
    _, [found] = _ask(_find(text), tools=FakeTools(page=page))
    assert found == (
        f"Not found word for word in 84,000 characters; the closest passages.\n\n[...] {_lines(312, 327, says)} [...]"
    )


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("Rotterdam harbour crane tonnage", {317: "the port of Rotterdam"}),
        ("Rotterdam harbour crane", {317: "the port of Rotterdam"}),
        ("harbour harbour harbour Rotterdam crane tonnage", {317: "the harbour of Antwerp"}),
        ("Rotterdam harbour crane tonnage", {317: "harbour by harbour, one harbour after another"}),
        ("Rotterdam harbour crane tonnage", {5: "Rotterdam", 101: "harbour", 317: "crane", 509: "tonnage"}),
        ("Rotterdam harbour crane tonnage", {}),
    ],
    ids=["one-of-four", "one-of-three", "asked-thrice", "there-thrice", "spread-over-the-page", "none"],
)
def test_no_passage_is_shown_when_none_holds_half_of_the_words(text: str, says: dict[int, str]) -> None:
    page = _lines(0, 840, says)
    assert len(page) == 84_000
    _, [found] = _ask(_find(text), tools=FakeTools(page=page))
    assert found == "Not found word for word in 84,000 characters."


def test_the_four_passages_with_the_most_of_the_words_are_the_closest() -> None:
    says = {5: "harbour of Rotterdam", **dict.fromkeys((101, 317, 509, 700), "a crane in the harbour of Rotterdam")}
    page = _lines(0, 840, says)
    assert len(page) == 84_000
    _, [found] = _ask(_find("Rotterdam harbour crane tonnage"), tools=FakeTools(page=page))
    assert found == (
        "Not found word for word in 84,000 characters; the closest passages."
        f"\n\n[...] {_lines(96, 111, says)} [...]"
        f"\n\n[...] {_lines(312, 327, says)} [...]"
        f"\n\n[...] {_lines(504, 519, says)} [...]"
        f"\n\n[...] {_lines(696, 711, says)} [...]"
    )


def test_the_closest_passages_stand_in_the_pages_order() -> None:
    says = {101: "harbour of Rotterdam", 509: "a crane in the harbour of Rotterdam"}
    page = _lines(0, 840, says)
    assert len(page) == 84_000
    _, [found] = _ask(_find("Rotterdam harbour crane tonnage"), tools=FakeTools(page=page))
    assert found == (
        "Not found word for word in 84,000 characters; the closest passages."
        f"\n\n[...] {_lines(96, 111, says)} [...]"
        f"\n\n[...] {_lines(504, 519, says)} [...]"
    )


@pytest.mark.parametrize("text", ["", "  ", "?!", '"..."', "—"])
def test_with_nothing_to_look_for_no_page_is_read(text: str) -> None:
    tools = FakeTools(page=LONG)
    report, [result] = _ask(_find(text), tools=tools)
    assert result == "Give the text to look for."
    assert _reads(tools) == [] and report.pages == []
    assert _verdicts(report) == ("unverifiable", None)


# --------------------------------------------------------------------------- searching a page that goes on


SAYS = {9004: "the harbour of Rotterdam"}
PASSAGE = f"\n\n[...] {_lines(9000, 9015, SAYS)} [...]"


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("harbour of Rotterdam", "Found in 1 passage(s) of {length}." + PASSAGE),
        ("Rotterdam crane tonnage berth", "Not found word for word in {length}."),
        ("Rotterdam harbour crane tonnage", "Not found word for word in {length}; the closest passages." + PASSAGE),
    ],
    ids=["found", "not-found", "closest"],
)
@pytest.mark.parametrize(
    ("chars", "length"),
    [(1_000_000, "1,000,000 characters, and the page goes on beyond them"), (999_999, "999,999 characters")],
    ids=["the-whole-length", "one-under"],
)
def test_a_search_says_when_the_page_goes_on_beyond_what_was_read(
    chars: int, length: str, text: str, says: str
) -> None:
    page = _lines(0, 10_000, SAYS)[:chars]
    assert len(page) == chars
    _, [found] = _fact_check([_turn(_find(text))], FakeTools(page=page))
    assert found == says.format(length=length)


@pytest.mark.parametrize(
    ("whole_page_chars", "chars", "length"),
    [
        (5_000, 5_000, "5,000 characters, and the page goes on beyond them"),
        (5_000, 4_999, "4,999 characters"),
        (2_000_000, 1_000_000, "1,000,000 characters"),
    ],
    ids=["all-of-5000", "one-under-5000", "half-of-2000000"],
)
def test_where_a_page_is_cut_is_the_versions_own(whole_page_chars: int, chars: int, length: str) -> None:
    page = _lines(0, 10_000, {})[:chars]
    assert len(page) == chars
    _, [found] = _fact_check(
        [_turn(_find("Rotterdam"))],
        FakeTools(page=page),
        version=with_evidence(WHOLE_PAGES, budgets={"whole_page_chars": whole_page_chars}),
    )
    assert found == f"Not found word for word in {length}."


# --------------------------------------------------------------------------- one read per page


def test_one_turns_calls_for_one_page_read_it_once() -> None:
    all_started = threading.Barrier(4)

    def page(url: str) -> str:
        with contextlib.suppress(threading.BrokenBarrierError):  # the other calls wait for this read
            all_started.wait(timeout=1)
        return LONG

    tools = FakeTools(page=page)
    together = _turn(_fetch(), _find("L0835"), _fetch(f"{URL}#totals"), _find("L0835", f"{URL}#notes"))
    report, [_, *results] = _fact_check([SEARCH, together], tools)
    assert len(_reads(tools)) == 1
    shown = f"{FIRST_PART}\n\n[Only the first 8,000 of 84,000 characters are shown. "
    found = "Found in 1 passage(s) of 84,000 characters."
    assert [text.startswith(start) for text, start in zip(results, [shown, found] * 2, strict=True)] == [True] * 4
    assert report.tool_errors == 0


def test_two_pages_asked_for_in_one_turn_are_read_at_the_same_time() -> None:
    both_started = threading.Barrier(2, timeout=5)

    def page(url: str) -> str:
        both_started.wait()
        return LONG

    report, [_, shown, found] = _fact_check([SEARCH, _turn(_fetch(), _find("L0835", OTHER))], FakeTools(page=page))
    assert shown.startswith(FIRST_PART) and found.startswith("Found in 1 passage(s)")
    assert report.tool_errors == 0


@pytest.mark.parametrize(
    "calls",
    [
        [_fetch(), _find("L0835"), _fetch(), _find("L0700")],
        [_find("L0835"), _fetch()],
        [_fetch(f"{URL}#totals"), _find("L0835", f"{URL}#notes"), _fetch()],
    ],
    ids=["read-first", "searched-first", "other-fragments"],
)
def test_a_page_asked_for_again_later_is_not_read_again(calls: list[tuple[str, dict[str, Any]]]) -> None:
    tools = FakeTools(page=LONG)
    report, results = _ask(*calls, tools=tools)
    assert len(_reads(tools)) == 1 and report.tool_errors == 0
    assert all(text.startswith((FIRST_PART, "Found in 1 passage(s)")) for text in results)


def test_a_page_without_text_is_not_read_again() -> None:
    tools = FakeTools(page=NO_TEXT)
    _, results = _ask(_fetch(), _find("47,312"), _fetch(), tools=tools)
    assert _reads(tools) == [URL] and results == [OPENED_WITHOUT_TEXT] * 3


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
@pytest.mark.parametrize("call", [_fetch(), _find("47,312")], ids=["fetch_page", "find_in_page"])
def test_a_fact_check_whose_only_page_would_not_open_finishes_without_it(
    call: tuple[str, dict[str, Any]], supports: bool
) -> None:
    tools = FakeTools(page=_pages({URL: PageNotOpened(SHUT)}))
    report, [result] = _fact_check([_turn(call)], tools, verified=_verified(supports=supports), attempts=3)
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


@pytest.mark.parametrize("call", [_fetch(), _find("47,312")], ids=["fetch_page", "find_in_page"])
def test_any_other_failed_page_read_is_a_tool_error(call: tuple[str, dict[str, Any]]) -> None:
    report, [result] = _ask(call, tools=FakeTools(page=_pages({URL: RuntimeError("502 bad gateway")})))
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


@pytest.mark.usefixtures("no_backoff")
def test_a_search_in_a_page_without_credit_ends_the_fact_check() -> None:
    tools = FakeTools(page=_pages({URL: EvidenceAuthError("402 quota")}))
    with pytest.raises(EvidenceAuthError, match="402 quota"):
        _fact_check([_turn(_find("47,312"))], tools, attempts=3)


# --------------------------------------------------------------------------- a search in a blocked page


def test_a_search_in_a_blocked_page_is_refused_as_its_read_is() -> None:
    tools = FakeTools(page=LONG)
    _, [read] = _ask(_fetch(BLOCKED), tools=tools)
    report, [searched] = _ask(_find("L0835", BLOCKED), tools=tools)
    assert searched == read and searched.startswith(f"Page withheld: {BLOCKED}")
    assert _reads(tools) == [] and report.pages == []
    assert report.blocked_urls == 1 and report.tool_errors == 0
    assert report.tool_calls == ['web_search:{"query": "q"}']


def test_a_search_in_a_blocked_page_uses_up_a_tool_call() -> None:
    tools = FakeTools(page=LONG)
    calls = [_find("L0835", BLOCKED), _fetch()]
    _, [refused, late] = _ask(*calls, tools=tools, version=with_evidence(WHOLE_PAGES, budgets={"max_tool_calls": 2}))
    assert refused.startswith("Page withheld: ") and "budget used up" in late
    assert _reads(tools) == []


# --------------------------------------------------------------------------- a page only searched counts as opened


@pytest.mark.parametrize(
    ("page", "says"),
    [
        (LONG, "Found in 1 passage(s) of 84,000 characters."),
        ("Total: 47,312", "Not found word for word in 13 characters."),
        (NO_TEXT, OPENED_WITHOUT_TEXT),
    ],
    ids=["found", "not-found", "no-text"],
)
def test_a_page_only_searched_backs_the_claim_and_the_citation(page: str, says: str) -> None:
    report, [result] = _ask(_find("L0835"), tools=FakeTools(page=page))
    assert result.startswith(says)
    assert _verdicts(report) == ("supported", True)


def test_a_page_already_read_backs_the_url_it_is_asked_for_by() -> None:
    cited = f"{URL}#notes"
    tools = FakeTools(page=LONG)
    calls = [_fetch(f"{URL}#totals"), _find("L0835", cited)]
    report, [_, found] = _ask(*calls, tools=tools, verified=_verified(cited))
    assert len(_reads(tools)) == 1 and found.startswith("Found in 1 passage(s)")
    assert [claim.verdict for claim in report.verification.claims] == ["supported"]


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
    calls = [_fetch(URL), _find("L0835"), _find("47,312", empty), _fetch(shut), _find("L0835", huge), _fetch(URL)]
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


# --------------------------------------------------------------------------- find_in_page needs whole_page_chars


@pytest.mark.parametrize(
    "version",
    [
        with_evidence(WHOLE_PAGES, budgets={"whole_page_chars": None}),
        with_evidence(V1, tools=WHOLE_PAGES.evidence.tools),
    ],
    ids=["without-the-length", "v1.0-with-the-tool"],
)
def test_a_version_that_offers_find_in_page_without_the_whole_length_is_refused(version: JudgeVersion) -> None:
    with pytest.raises(ValueError, match="find_in_page") as refused:
        check_tools(version.evidence)
    assert "whole_page_chars" in str(refused.value)


@pytest.mark.parametrize(
    "version",
    [WHOLE_PAGES, V1, with_evidence(V1, budgets={"whole_page_chars": 1_000_000})],
    ids=["both", "v1.0", "the-length-without-the-tool"],
)
def test_a_version_that_offers_find_in_page_with_the_whole_length_or_not_at_all_is_accepted(
    version: JudgeVersion,
) -> None:
    check_tools(version.evidence)
