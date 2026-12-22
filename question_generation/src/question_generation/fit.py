"""Research fit: keep a Research question only if it needs several pages, by two model families.

Each family estimates the distinct pages a complete, correct answer needs. A question is research-fit only when both
say 3 or more; one page that already holds the answer makes it a Search question. No provider or model answer is used.
"""

import asyncio
import json
from pathlib import Path
from typing import TypedDict

from question_generation.llm import OnceAsker, parse_json
from question_generation.records import Json
from question_generation.selection import read_jsonl

PROMPT = """You estimate how much browsing a web question needs, for a benchmark that separates deep web RESEARCH agents from one-shot web SEARCH.

Count the distinct web pages a careful person must read to answer it COMPLETELY and correctly (every item of a list, every hop of a chain). If one page (e.g. a press release, a team page, a recall notice) already holds the full answer, that is 1.

Question: {q}

Reply with JSON only: {{"pages": <integer>, "why": "<12 words>"}}"""
"""The source's prompt, byte for byte."""
ESTIMATORS = {"claude": ("anthropic", "claude-sonnet-5-5"), "gpt": ("openai", "gpt-6.1-sol")}
"""Record key: (family, model). Both must say MIN_PAGES or more."""
MIN_PAGES = 3
ATTEMPTS = 3
"""Model calls per family, a reply without JSON or a page count included; after the last, the family counts as 0 pages.

Each is one request (`ask_once`, the client's own retries off), as in the source: those retries would multiply them."""
RETRY_WAIT_S = 5
MAX_TOKENS = 2000
ERROR_CHARS = 100
FIT_FILE = "research_fit.jsonl"
"""Written in the run folder, beside kept.jsonl, where `merge` reads it."""


class FitRow(TypedDict):
    """One Research question's estimates and verdict."""

    id: str
    category: str
    claude: Json
    gpt: Json
    research_fit: bool


class NoResearchRows(ValueError):
    """The run has no Research rows to estimate."""


def counted(reply: Json) -> Json:
    """The reply, if it gives a whole number of pages, 0 or more; anything else is a failed attempt, not a silent 0."""
    n = reply.get("pages")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"no whole number of pages, 0 or more, in reply: {json.dumps(reply)}")
    return reply


async def estimate(llm: OnceAsker, family: str, model: str, query: str, wait_s: float) -> Json:
    """`{"pages", "why"}` from one model, or `{"pages": None, "error"}` after ATTEMPTS failures."""
    error = ""
    for attempt in range(ATTEMPTS):
        try:
            return counted(parse_json(await llm.ask_once(family, model, PROMPT.format(q=query), "fit", MAX_TOKENS)))
        except Exception as ex:  # API errors and unusable replies alike: the source retried both
            error = str(ex)[:ERROR_CHARS]
            if attempt < ATTEMPTS - 1:
                await asyncio.sleep(wait_s)
    return {"pages": None, "error": error}


def pages(estimate: Json) -> int:
    """The estimate's page count; a failed one counts as 0."""
    return estimate["pages"] or 0


def failed(fits: list[Json]) -> int:
    """How many estimates, of two per question, ended in an error and so count as 0 pages; rows as read from FIT_FILE."""
    return sum(f[name]["pages"] is None for f in fits for name in ESTIMATORS)


async def fit_one(llm: OnceAsker, row: Json, wait_s: float) -> FitRow:
    """Both families' estimates for one question, asked at once."""
    claude, gpt = await asyncio.gather(
        *(estimate(llm, family, model, row["query"], wait_s) for family, model in ESTIMATORS.values())
    )
    fit = min(pages(claude), pages(gpt)) >= MIN_PAGES
    return {"id": row["id"], "category": row["category"], "claude": claude, "gpt": gpt, "research_fit": fit}


async def fit_rows(llm: OnceAsker, rows: list[Json], wait_s: float = RETRY_WAIT_S) -> list[FitRow]:
    """Estimates for every Research row, in input order; other tools' rows are left out."""
    return list(await asyncio.gather(*(fit_one(llm, r, wait_s) for r in rows if r.get("tool") == "research")))


async def fit_run(llm: OnceAsker, run: Path, out: Path, wait_s: float = RETRY_WAIT_S) -> Path:
    """Estimate the run's kept Research rows and write `<out>/research_fit.jsonl`."""
    rows = read_jsonl(run / "kept.jsonl")
    if not any(r.get("tool") == "research" for r in rows):
        raise NoResearchRows(f"{run}/kept.jsonl has no Research rows")
    fits = await fit_rows(llm, rows, wait_s)
    out.mkdir(parents=True, exist_ok=True)
    path = out / FIT_FILE
    path.write_text("".join(json.dumps(f) + "\n" for f in fits))
    return path
