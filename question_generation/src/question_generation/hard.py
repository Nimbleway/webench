"""The hard filter: keep a question only if two assistants' own web searches each leave part of its answer unfound.

An assistant that settles a question alone does as well with any search provider behind it, so such a question can't
show a difference between providers. The rule is the same for every question, and no benchmarked provider's or router's
result is read: choosing by those would choose the questions one side wins.

A small assistant with a few searches looks first, because most easy questions don't need more to be settled. It can
only drop a question. One it can't settle isn't hard yet: that takes both full searches.
"""

import asyncio
import json
import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, TypedDict

from question_generation.assistants import SMALL_CLAUDE, Searcher, UnfinishedAnswer
from question_generation.checking import OTHER
from question_generation.fit import FIT_FILE
from question_generation.llm import Asker, parse_json
from question_generation.pages import MIN_PAGE_CHARS
from question_generation.records import Json
from question_generation.selection import read_jsonl
from question_generation.writing import WRITERS


@dataclass(frozen=True)
class Assistant:
    """A model that tries a question with its vendor's own web search."""

    family: str
    model: str


FIRST_LOOK = Assistant("anthropic", SMALL_CLAUDE)
"""The cheap try before the full ones."""
SOLVERS = tuple(Assistant(family, WRITERS[family]) for family in ("anthropic", "openai"))
"""The assistants a hard question must beat, in this order: each one only when those before it left part unfound."""
FOUND = 0.8
"""An assistant that finds this share of the answer or more has settled the question."""
HARD_FILE = "hard.jsonl"
"""One verdict per question tried, written in the output folder as soon as it is known."""
OPEN = frozenset({"error", "no_page"})
"""The reasons that settle nothing: the same command tries these questions again."""
ERROR_CHARS = 120
MARK_MAX_TOKENS = 3000

SOLVE_PROMPT = """Answer this question. Search the web as much as you need. Today is {reference_date}.
Give the complete answer: every item, figure, name and date it asks for.

{query}"""

MARK_PROMPT = """You check how much of a question's answer an assistant found. The key is the page the question was
written from.

Question (asked as of {reference_date}): {query}

The page ({url}):
<<<
{page}
>>>

The assistant answered:
<<<
{answer}
>>>

List every separate item the question asks for: each figure, name, date, or entry of a list. Mark each one:
- right: the answer gives it and it matches the page. Rounding or wording that means the same is fine.
- wrong: the answer gives something else than the page.
- missing: the page gives it and the answer doesn't, or the answer says it couldn't be found.
- unclear: the page doesn't settle it, whatever the answer says.
Judge by the page only, never by what you know.

Reply with JSON only: {{"items": [{{"item": "at most 8 words", "mark": "right|wrong|missing|unclear"}}]}}"""

MARKS = ("right", "wrong", "missing", "unclear")


class Try(TypedDict):
    """One assistant's try: the share of the answer it found, of the items the page settles."""

    family: str
    model: str
    searches: int
    found_share: float | None
    items: list[Json]


class HardRow(TypedDict):
    """One question's verdict. `reason` says why it isn't kept: found, not_checkable, no_page, error, or unfinished (an
    assistant ran out of room, as it would again)."""

    id: str
    tool: str
    category: str
    hard: bool
    reason: str | None
    tries: list[Try]
    error: NotRequired[str]


def found_share(items: list[Json]) -> float | None:
    """The share of items marked right, of those the page settles; None when it settles none."""
    if unknown := [i for i in items if i.get("mark") not in MARKS]:
        raise ValueError(f"no mark in {json.dumps(unknown[0])}")
    settled = [i for i in items if i["mark"] != "unclear"]
    return sum(i["mark"] == "right" for i in settled) / len(settled) if settled else None


async def try_one(assistants: Searcher, llm: Asker, solver: Assistant, row: Json, page: str) -> Try:
    """One assistant answers with its own search; the other family marks the answer against the source page."""
    asked = {"reference_date": row["reference_date"], "query": row["query"]}
    answer = await assistants.answer(solver.family, solver.model, SOLVE_PROMPT.format(**asked))
    prompt = MARK_PROMPT.format(**asked, url=row["source_url"], page=page, answer=answer.text)
    marker = OTHER[solver.family]
    items = parse_json(await llm.ask(marker, WRITERS[marker], prompt, "mark", MARK_MAX_TOKENS))["items"]
    return {
        "family": solver.family,
        "model": solver.model,
        "searches": answer.searches,
        "found_share": found_share(items),
        "items": items,
    }


async def judge(assistants: Searcher, llm: Asker, row: Json, page: str, earlier: Sequence[Try] = ()) -> HardRow:
    """The question's verdict; it stops at the first assistant that settles it. `earlier`: the tries already paid for,
    each of which left part of the answer unfound."""
    named = {k: row[k] for k in ("id", "tool", "category")}
    out: HardRow = named | {"hard": False, "reason": None, "tries": list(earlier)}  # type: ignore[assignment]
    if len(page) < MIN_PAGE_CHARS:
        return out | {"reason": "no_page"}
    tried_before = {t["model"] for t in earlier}
    left = [solver for solver in SOLVERS if solver.model not in tried_before]
    for solver in left if earlier else [FIRST_LOOK, *left]:
        try:
            tried = await try_one(assistants, llm, solver, row, page)
        except UnfinishedAnswer:
            if solver == FIRST_LOOK:
                continue  # a look that ran out settles nothing, so the full searches decide
            return out | {"reason": "unfinished"}
        except Exception as ex:  # a failed or unparsable call leaves this question out, not the run
            return out | {"reason": "error", "error": str(ex)[:ERROR_CHARS]}
        out["tries"].append(tried)
        if tried["found_share"] is None:
            return out | {"reason": "not_checkable"}
        if tried["found_share"] >= FOUND:
            return out | {"reason": "found"}
    return out | {"hard": True}


def fit_ids(run: Path) -> set[str] | None:
    """The Research questions the fit filter kept, or None when it hasn't run."""
    path = run / FIT_FILE
    return {r["id"] for r in read_jsonl(path) if r["research_fit"]} if path.exists() else None


def to_try(run: Path) -> list[Json]:
    """The run's kept questions, without the Research ones the fit filter already turned down."""
    fit = fit_ids(run)
    return [r for r in read_jsonl(run / "kept.jsonl") if r["tool"] != "research" or fit is None or r["id"] in fit]


def read_verdicts(path: Path) -> dict[str, HardRow]:
    """The verdicts written so far, by question. A crash can leave half a line at the end: it is cut off."""
    path.touch()
    written = path.read_bytes()
    whole = written[: written.rfind(b"\n") + 1]
    os.truncate(path, len(whole))
    return {verdict["id"]: verdict for verdict in map(json.loads, whole.splitlines())}


async def filter_run(
    assistants: Searcher,
    llm: Asker,
    run: Path,
    out: Path,
    pages: dict[str, str],
    *,
    concurrency: int,
    may_spend: Callable[[], bool],
) -> list[HardRow]:
    """Try every question that has no verdict yet, then write the hard ones as a run folder `merge` reads.

    A verdict is written when it is known, so a run that stops keeps what it paid for; the same command goes on.
    A question whose page didn't open or whose call failed is tried again, by the assistants that haven't answered.
    FileExistsError when `out` holds a build: its kept questions would be replaced.
    """
    path = out / HARD_FILE
    if (out / "kept.jsonl").exists() and not path.exists():
        raise FileExistsError(f"{out} holds a build's questions: give --out a folder of its own")
    out.mkdir(parents=True, exist_ok=True)
    done = read_verdicts(path)
    rows = to_try(run)
    sem = asyncio.Semaphore(concurrency)

    async def one(row: Json) -> None:
        async with sem:
            if not may_spend():
                return
            earlier = done[row["id"]]["tries"] if row["id"] in done else ()
            verdict = await judge(assistants, llm, row, pages.get(row["source_url"], ""), earlier)
            done[row["id"]] = verdict
            with path.open("a") as f:
                f.write(json.dumps(verdict) + "\n")

    await asyncio.gather(*(one(r) for r in rows if r["id"] not in done or done[r["id"]]["reason"] in OPEN))
    kept = [r | {"found_share": best(done[r["id"]])} for r in rows if r["id"] in done and done[r["id"]]["hard"]]
    (out / "kept.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    if (run / FIT_FILE).exists():
        shutil.copyfile(run / FIT_FILE, out / FIT_FILE)
    return [done[r["id"]] for r in rows if r["id"] in done]


def best(verdict: HardRow) -> float:
    """The larger share found, over the assistants that tried."""
    return max(t["found_share"] or 0.0 for t in verdict["tries"])
