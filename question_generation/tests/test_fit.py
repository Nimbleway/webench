"""The research-fit filter: two model families estimate pages; a Research question stays only if both say 3 or more."""

import asyncio
import json
from pathlib import Path

import pytest

from question_generation import fit

GOLDEN_PROMPT = """You estimate how much browsing a web question needs, for a benchmark that separates deep web RESEARCH agents from one-shot web SEARCH.

Count the distinct web pages a careful person must read to answer it COMPLETELY and correctly (every item of a list, every hop of a chain). If one page (e.g. a press release, a team page, a recall notice) already holds the full answer, that is 1.

Question: {q}

Reply with JSON only: {{"pages": <integer>, "why": "<12 words>"}}"""


class PagesLLM:
    """Replies with a page count per family; a family mapped to None raises on every call."""

    def __init__(self, pages: dict[str, int | None]) -> None:
        self.pages = pages
        self.calls: list[tuple[str, str, str, str, int]] = []

    async def ask_once(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        self.calls.append((family, model, prompt, stage, max_tokens))
        n = self.pages[family]
        if n is None:
            raise RuntimeError("API down")
        return f'Sure. {{"pages": {n}, "why": "invented reason"}}'


def research_row(
    rid: str = "v2:research:aaa", query: str = "Which invented widgets shipped this week?"
) -> dict[str, str]:
    return {"id": rid, "tool": "research", "category": "shopping", "query": query}


def run_fit(llm: PagesLLM, rows: list[dict[str, str]]) -> list[fit.FitRow]:
    return asyncio.run(fit.fit_rows(llm, rows, wait_s=0))


def test_prompt_is_the_source_prompt_byte_for_byte() -> None:
    assert fit.PROMPT == GOLDEN_PROMPT


def test_both_families_at_three_or_more_pages_is_fit() -> None:
    llm = PagesLLM({"anthropic": 4, "openai": 3})
    [row] = run_fit(llm, [research_row()])
    assert row["research_fit"] is True
    assert row["claude"]["pages"] == 4
    assert row["gpt"]["pages"] == 3
    assert {c[0] for c in llm.calls} == {"anthropic", "openai"}
    assert {c[1] for c in llm.calls} == {"claude-sonnet-5-5", "gpt-6.1-sol"}
    assert all(c[2] == GOLDEN_PROMPT.format(q=research_row()["query"]) for c in llm.calls)
    assert all(c[3] == "fit" for c in llm.calls)


def test_one_family_under_three_pages_is_not_fit() -> None:
    [row] = run_fit(PagesLLM({"anthropic": 4, "openai": 2}), [research_row()])
    assert row["research_fit"] is False


def test_a_family_that_fails_three_times_counts_as_zero_pages_and_says_why() -> None:
    llm = PagesLLM({"anthropic": None, "openai": 9})
    [row] = run_fit(llm, [research_row()])
    assert row["research_fit"] is False
    assert row["claude"]["pages"] is None
    assert "API down" in row["claude"]["error"]
    assert sum(1 for c in llm.calls if c[0] == "anthropic") == fit.ATTEMPTS == 3


def test_a_reply_without_json_is_retried_then_recorded() -> None:
    class Prose(PagesLLM):
        async def ask_once(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
            self.calls.append((family, model, prompt, stage, max_tokens))
            return "about four pages" if family == "openai" else '{"pages": 5, "why": "x"}'

    [row] = run_fit(Prose({}), [research_row()])
    assert row["research_fit"] is False
    assert "no JSON" in row["gpt"]["error"]


def test_only_research_rows_are_estimated() -> None:
    rows = [research_row(), {"id": "v2:search:bbb", "tool": "search", "category": "people", "query": "Who?"}]
    out = run_fit(PagesLLM({"anthropic": 3, "openai": 3}), rows)
    assert [r["id"] for r in out] == ["v2:research:aaa"]


def test_fit_run_writes_the_fit_file_beside_kept(tmp_path: Path) -> None:
    (tmp_path / "kept.jsonl").write_text(json.dumps(research_row()) + "\n")
    out = asyncio.run(fit.fit_run(PagesLLM({"anthropic": 3, "openai": 7}), tmp_path, tmp_path, wait_s=0))
    assert out == tmp_path / fit.FIT_FILE
    [row] = [json.loads(line) for line in out.read_text().splitlines()]
    assert row["research_fit"] is True


def test_fit_run_without_research_rows_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "kept.jsonl").write_text(
        json.dumps({"id": "s", "tool": "search", "category": "c", "query": "q"}) + "\n"
    )
    with pytest.raises(fit.NoResearchRows):
        asyncio.run(fit.fit_run(PagesLLM({}), tmp_path, tmp_path, wait_s=0))


@pytest.mark.parametrize(
    "reply", ['{"why": "no count"}', '{"pages": "four", "why": "x"}', '{"pages": true, "why": "x"}']
)
def test_a_reply_without_a_whole_page_count_is_retried_then_recorded(reply: str) -> None:
    class NoCount(PagesLLM):
        async def ask_once(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
            self.calls.append((family, model, prompt, stage, max_tokens))
            return reply if family == "openai" else '{"pages": 5, "why": "x"}'

    llm = NoCount({})
    [row] = run_fit(llm, [research_row()])
    assert row["research_fit"] is False
    assert row["gpt"]["pages"] is None
    assert "pages" in row["gpt"]["error"]
    assert sum(1 for c in llm.calls if c[0] == "openai") == fit.ATTEMPTS


def test_a_negative_page_count_is_a_failed_attempt() -> None:
    [row] = run_fit(PagesLLM({"anthropic": -2, "openai": 5}), [research_row()])
    assert row["claude"]["pages"] is None
    assert "pages" in row["claude"]["error"]


def failed_estimates(pages: dict[str, int | None], rows: list[dict[str, str]]) -> int:
    return fit.failed([dict(f) for f in run_fit(PagesLLM(pages), rows)])


def test_failed_counts_each_estimate_that_ended_in_an_error() -> None:
    rows = [research_row("v2:research:aaa"), research_row("v2:research:bbb", "Which invented gadgets shipped?")]
    assert failed_estimates({"anthropic": 4, "openai": 3}, rows) == 0
    assert failed_estimates({"anthropic": None, "openai": 3}, rows) == 2
    assert failed_estimates({"anthropic": None, "openai": None}, rows) == 4
