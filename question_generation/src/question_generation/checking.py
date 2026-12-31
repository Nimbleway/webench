"""Step 4: a no-web answer from a cheap model, then one checker call from the writer's other family."""

from collections.abc import Callable

from question_generation.llm import Asker, parse_json
from question_generation.modes import CATEGORIES
from question_generation.records import Candidate, Json
from question_generation.writing import WRITERS

NOWEB_FAMILY, NOWEB_MODEL = "openai", "gpt-6.1-terra"
OTHER = {"anthropic": "openai", "openai": "anthropic"}
"""The checker's family for each writer family."""
NOWEB_MAX_TOKENS = 400
NOWEB_CHARS = 1500
"""How much of the no-web answer the checker sees."""
MIN_SMART = 3
"""The lowest checker rating (1-5) a kept question may have."""

NOWEB_PROMPT = """Answer from your own knowledge only; you have no web access. If you don't know, say "I don't know".
Be brief. Today is {reference_date}.

{query}"""

CHECK_PROMPT = """You check one question written for WebBench, a benchmark of web search and research tools.
Questions must be challenging but smart: realistic, needing the live web, and rewarding more effort.

Question ({tool}, asked as of {reference_date}): {query}
Intended category: {category}. Intended freshness: {freshness}. Intended difficulty: {difficulty}.
Categories: {categories}.

A model with NO web access answered: <<<{noweb}>>>

The source page it was written from ({url}):
<<<
{page}
>>>

Judge, strictly:
- grounded: every factual premise in the question is true per the page, and the page supports at least the key part of the answer.
- gives_away: the question states or clearly implies its own answer.
- makes_sense: unambiguous and answerable as of the reference date.
- category: the single best category from the list.
- real_person: a real person (consumer, analyst, engineer, journalist...) would plausibly ask this.
- smart: 1-5. 5 = a sharp, realistic question that needs the live web and rewards effort. 3 = fine but ordinary.
  1 = trivial, contrived or nonsensical.
- noweb_correct: the no-web answer gives the same key fact as the page (not "I don't know", not an outdated value).

Reply with JSON only: {{"grounded": true, "gives_away": false, "makes_sense": true, "category": "...", "real_person": true,
"smart": 4, "noweb_correct": false, "notes": "one sentence"}}"""

DEEP_RECIPES = ("full_text", "joined")
"""Recipes whose source text must hold the whole answer, below what a search result shows."""
DEEP_CHECK = """

Put two more judgements in the same JSON, as "settled" and "buried", each true or false:
- settled: the source text gives every entry and figure the question asks for, and no other document could add one.
- buried: none of the answer's figures stands in the title, abstract or summary of the source. If the source holds several
  documents, each under its address, the answer also needs at least two of them."""

type Gate = Callable[[Candidate, Json, Json], bool]

GATES: list[tuple[Gate, str]] = [
    (lambda c, w, chk: bool(chk.get("grounded")), "not_grounded"),
    (lambda c, w, chk: not chk.get("gives_away"), "gives_away"),
    (lambda c, w, chk: bool(chk.get("makes_sense")), "does_not_make_sense"),
    (lambda c, w, chk: chk.get("category") == c["category"], "wrong_category"),
    (lambda c, w, chk: bool(chk.get("real_person")), "not_realistic"),
    (lambda c, w, chk: (chk.get("smart") or 0) >= MIN_SMART, "not_smart"),
    (lambda c, w, chk: not (chk.get("noweb_correct") and fresh_or_hard(w)), "memorised"),
    (lambda c, w, chk: c["recipe"] not in DEEP_RECIPES or bool(chk.get("settled")), "not_settled"),
    (lambda c, w, chk: c["recipe"] not in DEEP_RECIPES or bool(chk.get("buried")), "not_buried"),
]
"""The checks a question must pass, in order, and the drop reason when it fails one."""


def fresh_or_hard(w: Json) -> bool:
    """Whether the writer called the question fresh or hard: then a correct no-web answer means it is memorised."""
    return w.get("freshness") == "fresh" or w.get("difficulty") == "hard"


async def noweb(llm: Asker, cand: Candidate, query: str) -> str:
    """The cheap model's answer with no web access."""
    prompt = NOWEB_PROMPT.format(reference_date=cand["reference_date"], query=query)
    return await llm.ask(NOWEB_FAMILY, NOWEB_MODEL, prompt, "noweb", NOWEB_MAX_TOKENS)


def check_prompt(cand: Candidate, w: Json, noweb_answer: str, page: str) -> str:
    """The checker prompt: the question, its intent as the writer labelled it, the no-web answer and the page."""
    prompt = CHECK_PROMPT + DEEP_CHECK if cand["recipe"] in DEEP_RECIPES else CHECK_PROMPT
    return prompt.format(
        tool=cand["tool"],
        reference_date=cand["reference_date"],
        query=w["query"],
        category=cand["category"],
        freshness=w.get("freshness", cand["freshness"]),
        difficulty=w.get("difficulty", cand["difficulty"]),
        categories=", ".join(CATEGORIES),
        noweb=noweb_answer[:NOWEB_CHARS],
        url=cand["event"]["url"],
        page=page,
    )


async def check(llm: Asker, cand: Candidate, w: Json, noweb_answer: str, page: str) -> Json:
    """The checker's parsed verdict, from the family that did not write the question."""
    family = OTHER[cand["writer_family"]]
    return parse_json(await llm.ask(family, WRITERS[family], check_prompt(cand, w, noweb_answer, page), "check"))


def drop_reason(cand: Candidate, w: Json, chk: Json) -> str | None:
    """The first gate the question fails, or None when it passes them all."""
    return next((reason for gate, reason in GATES if not gate(cand, w, chk)), None)
