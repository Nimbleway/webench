"""Read every question of a set against written reasons for leaving one out, with a reader from each model family.

The reasons are a TOML file (`review_rules.toml`, or the caller's), so a set is read by the same rules every time. Each
reading is appended to `readings.jsonl` as it comes: a second run asks only what is missing. No reader is told how any
search provider did on a question, so a set can't be picked by its winner.
"""

import asyncio
import hashlib
import json
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from question_generation.llm import Asker, parse_json
from question_generation.overlap import read_set
from question_generation.records import Json
from question_generation.writing import WRITERS

RULES_FILE = "review_rules.toml"
READINGS_FILE = "readings.jsonl"
KEPT_FILE = "questions.jsonl"
REPORT_FILE = "review_report.json"
KEEP = "keep"
READ_TOKENS = 600

PROMPT = """You read questions for a benchmark of web search and research tools, before any tool is asked them. A
good question is one a real person would ask and whose answer can be checked against sources. Long, hard, broad, badly
spelled or oddly specific questions are fine, and so are ones about recent events: today is {today}.

Leave a question out only for one of these reasons:
{reasons}

Question ({tool}): {query}

Judge its main request, not a side remark. That facts about its subject can be looked up is no reason to keep it: ask
whether they settle what it asks for.
Reply with JSON only: {{"why": "one short sentence", "reason": "{keep}" or one of: {names}}}"""


class ReviewError(ValueError):
    """The review can't start or finish; the message says what to change."""


@dataclass(frozen=True)
class Rules:
    """The reasons a question is left out for, and how many of the two readers have to name one."""

    readers_to_drop: int
    reasons: Mapping[str, str]
    sha256: str
    """Of the rules file and ``PROMPT``: a reading made with either changed is never reused."""


def load_rules(path: Path | None) -> Rules:
    """The rules of `path`, else the packaged ones. ReviewError for broken TOML, an unknown key or a wrong value."""
    data = path.read_bytes() if path else files("question_generation").joinpath(RULES_FILE).read_bytes()
    try:
        table = tomllib.loads(data.decode())
    except tomllib.TOMLDecodeError as ex:
        raise ReviewError(f"{path or RULES_FILE} isn't TOML: {ex}") from ex
    needed, reasons = table.get("readers_to_drop"), table.get("reasons")
    usable = (
        set(table) == {"readers_to_drop", "reasons"}
        and type(needed) is int
        and 1 <= needed <= len(WRITERS)
        and isinstance(reasons, dict)
        and reasons
        and KEEP not in reasons
        and all(isinstance(text, str) and text for text in reasons.values())
    )
    if not usable or not isinstance(needed, int) or not isinstance(reasons, dict):
        raise ReviewError(f"{path or RULES_FILE}: needs readers_to_drop (1 or 2) and a [reasons] table of texts")
    return Rules(needed, reasons, hashlib.sha256(data + PROMPT.encode()).hexdigest())


def load_labels(path: Path) -> dict[str, bool]:
    """A person's decisions, question id to whether they left it out. ReviewError for anything else."""
    try:
        labels = json.loads(path.read_text())
    except json.JSONDecodeError as ex:
        raise ReviewError(f"{path} isn't JSON: {ex}") from ex
    if not isinstance(labels, dict) or not all(isinstance(left_out, bool) for left_out in labels.values()):
        raise ReviewError(f"{path}: needs one object of question id to true (left out) or false (kept)")
    return labels


def prompt(question: Json, rules: Rules, today: str) -> str:
    """What one reader is asked about one question."""
    return PROMPT.format(
        today=today,
        reasons="\n".join(f"- {name}: {text}" for name, text in rules.reasons.items()),
        tool=question["tool"],
        query=question["query"],
        keep=KEEP,
        names=", ".join(rules.reasons),
    )


async def _read(llm: Asker, family: str, question: Json, rules: Rules, today: str) -> Json:
    """One reader's reading of one question."""
    reply = parse_json(await llm.ask(family, WRITERS[family], prompt(question, rules, today), "review", READ_TOKENS))
    reason = reply.get("reason")
    if reason != KEEP and reason not in rules.reasons:
        raise ValueError(f"{reason!r} is not one of the reasons")
    return {
        "id": question["id"],
        "reader": WRITERS[family],
        "reason": reason,
        "why": str(reply.get("why", "")),
        "rules_sha256": rules.sha256,
        "query_sha256": _query_sha256(question),
    }


def _query_sha256(question: Json) -> str:
    return hashlib.sha256(question["query"].encode()).hexdigest()


def _earlier(path: Path, questions: Sequence[Json], rules: Rules) -> dict[tuple[str, str], Json]:
    """The folder's readings of these questions by question and reader. ReviewError if made by other rules or texts.
    A last line cut off when an earlier run was stopped is removed, so the next reading starts on a line of its own."""
    if not path.exists():
        return {}
    text = path.read_text()
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        path.write_text(whole)
    texts = {question["id"]: _query_sha256(question) for question in questions}
    readings = [json.loads(line) for line in whole.splitlines()]
    if any(r["rules_sha256"] != rules.sha256 or texts.get(r["id"]) != r["query_sha256"] for r in readings):
        raise ReviewError(f"{path} was read by other rules or holds other questions; use another --out")
    return {(r["id"], r["reader"]): r for r in readings}


async def review(llm: Asker, source: Path, out: Path, rules: Rules, *, today: str) -> Json:
    """Read `source`'s questions, write the kept ones and the report to `out`, and return the report."""
    questions = read_set(source)
    if out.resolve().is_relative_to(source.resolve()) or source.resolve() == (out / KEPT_FILE).resolve():
        raise ReviewError("--out is in the set being read; use another folder")
    if missing := [str(q.get("id")) for q in questions if not all(q.get(key) for key in ("id", "tool", "query"))]:
        raise ReviewError(f"{len(missing)} questions lack an id, a tool or a query: {', '.join(missing[:5])}")
    if len({question["id"] for question in questions}) < len(questions):
        raise ReviewError(f"{source} holds a question id twice")
    out.mkdir(parents=True, exist_ok=True)
    path = out / READINGS_FILE
    readings = _earlier(path, questions, rules)
    asked = [(f, q) for q in questions for f in WRITERS if (q["id"], WRITERS[f]) not in readings]
    failed: Counter[str] = Counter()

    async def read(family: str, question: Json) -> None:
        try:
            reading = await _read(llm, family, question, rules, today)
        except Exception as ex:  # one unread question must not lose the others; the report counts it
            failed[f"{WRITERS[family]}: {type(ex).__name__}"] += 1
            return
        readings[question["id"], WRITERS[family]] = reading
        with path.open("a") as lines:
            lines.write(json.dumps(reading, ensure_ascii=False) + "\n")

    await asyncio.gather(*(read(family, question) for family, question in asked))
    report = summary(questions, readings, rules) | {"failed": dict(failed)}
    dropped = {row["id"] for row in report["left_out"]} | set(report["unread"])
    kept = [question for question in questions if question["id"] not in dropped]
    (out / KEPT_FILE).write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in kept))
    (out / REPORT_FILE).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    return report


def summary(questions: Sequence[Json], readings: Mapping[tuple[str, str], Json], rules: Rules) -> Json:
    """What was left out and why, how often the readers agree, and what is still unread."""
    unread, left_out, agree = [], [], 0
    for question in questions:
        read = [readings[question["id"], reader] for reader in WRITERS.values() if (question["id"], reader) in readings]
        if len(read) < len(WRITERS):
            unread.append(question["id"])
            continue
        against = [reading for reading in read if reading["reason"] != KEEP]
        agree += len(against) in (0, len(read))
        if len(against) >= rules.readers_to_drop:
            left_out.append({"id": question["id"], "reasons": {r["reader"]: r["reason"] for r in against}})
    n_read = len(questions) - len(unread)
    return {
        "questions": len(questions),
        "ids": [question["id"] for question in questions],
        "kept": n_read - len(left_out),
        "left_out": left_out,
        "reasons": dict(Counter(name for row in left_out for name in sorted(set(row["reasons"].values())))),
        "readers_agree": round(agree / n_read, 3) if n_read else None,
        "unread": unread,
        "rules_sha256": rules.sha256,
    }


def against_labels(report: Json, dropped: set[str], known: set[str]) -> Json:
    """The review set against a person's decisions: `dropped` of the `known` ids. Ids not in the set don't count."""
    known = known & set(report["ids"])
    left_out = {row["id"] for row in report["left_out"]} & known
    unread = set(report["unread"]) & known
    dropped, kept = dropped & known - unread, known - dropped - unread
    return {
        "labelled": len(dropped | kept),
        "caught": len(left_out & dropped),
        "of_dropped": len(dropped),
        "wrongly_left_out": len(left_out & kept),
        "of_kept": len(kept),
        "missed_ids": sorted(dropped - left_out),
        "wrongly_left_out_ids": sorted(left_out & kept),
    }
