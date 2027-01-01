"""Whether a finished set of questions may be used: five checks over the whole set.

What is missing fails: a set is ready because it was checked, not because nobody looked. A problem names ids, never a
question or an answer, so a closed set can be checked too. Difficulty names no id: a question dropped for being easy or
hard would bend the set to a wish. Change the way they are made instead.
"""

import json
import re
import statistics
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AliasChoices, ConfigDict, Field, JsonValue, field_validator, model_validator

from webench.errors import InvalidReadyLimits
from webench.hashing import sha256_hex
from webench.models import Record
from webench.questions.matching import MatchKind, repeated
from webench.questions.overlap import Match, OverlapReport
from webench.questions.register import Question, registered
from webench.toml_files import load_toml_model

Share = Annotated[float, Field(ge=0, le=1)]
CheckName = Literal["overlap", "agreement", "dates", "difficulty", "mix"]
MOVES = re.compile(
    r"\b(today|now|current(ly)?|latest|newest|most recent|upcoming|this (week|month|year)|so far|to date"
    r"|open positions?|in stock|available|price[sd]?|cost(s|ing)?|cheapest|fees?)\b",
    re.IGNORECASE,
)
"""Words of a question whose answer usually moves, so that "never" expires needs a second look."""


class FinishedQuestion(Question):
    """A question of a finished set. A field left out fails the check that needs it. Any other field, such as
    ``category``, is one the limits may ask shares of."""

    model_config = ConfigDict(frozen=True, extra="allow")

    answer: JsonValue = None
    written_by: str | None = Field(default=None, validation_alias=AliasChoices("written_by", "writer_model"))
    """The question generator calls it ``writer_model``."""
    checked_by: str | None = None
    verdict: str | None = None
    """``ok`` when the checker accepted question and answer, else why not."""
    checked_sha256: str | None = None
    """``content_sha256`` when it was checked."""
    found_share: Share | None = None
    """How much of the answer an independent helper found."""
    read_on: str | None = None
    """The day the answer was read from its sources."""
    expires: str | None = None
    """The first day the answer may no longer hold, or ``never``. Not needed with a ``reference_date``."""
    reference_date: str | None = None
    """The day the question is asked as of, which vendors and the judge are told: its answer can't move."""

    @property
    def content_sha256(self) -> str:
        return sha256_hex(json.dumps([self.query, self.answer], ensure_ascii=False).encode())


class OverlapLimits(Record):
    refuse: tuple[MatchKind, ...]
    """The matches with any earlier use that a set may not have. A question that is closed, or that built what is
    tested, is refused whatever this says."""


class DateLimits(Record):
    oldest_days: int = Field(ge=0)


class DifficultyLimits(Record):
    hard_below: Share
    """A question is hard when the helper found less than this share of its answer."""
    min_hard: Share
    max_unfound: Share
    """Of questions whose helper found nothing, which often means a wrong answer."""


class Trait(Record):
    pattern: str
    """A regular expression, searched in the question."""
    share: Share
    points: Share

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, pattern: str) -> str:
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f"not a regular expression ({error})") from error
        return pattern


class MixLimits(Record):
    points: Share
    """How far a share may be from real use's. A set may always miss by one question."""
    median_words: tuple[int, int]
    shares: dict[str, dict[str, Share]] = Field(default_factory=dict)
    """Per field of a question, each value's share in real use."""
    traits: dict[str, Trait] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _adds_up(self) -> Self:
        if self.median_words[0] > self.median_words[1]:
            raise ValueError("median_words needs the smaller number first")
        if off := [field for field, wanted in self.shares.items() if abs(sum(wanted.values()) - 1) > 0.005]:
            raise ValueError(f"the shares of {', '.join(off)} don't add up to 1")
        return self


class ReadyLimits(Record):
    overlap: OverlapLimits
    dates: DateLimits
    difficulty: DifficultyLimits
    mix: MixLimits


class ReadyCheck(Record):
    name: CheckName
    passed: bool
    summary: str
    problems: tuple[str, ...]


class ReadyReport(Record):
    schema_version: Literal[1] = 1
    questions_sha256: str
    register_sha256: str
    limits_sha256: str
    use_on: date
    questions: int
    passed: bool
    checks: tuple[ReadyCheck, ...]


def load_ready_limits(path: Path) -> ReadyLimits:
    return load_toml_model(
        path,
        ReadyLimits,
        lambda reason: InvalidReadyLimits(f"{path}: {reason}; AGENTS.md, 'Is a question set ready?', shows one"),
    )


def _check(name: CheckName, summary: str, problems: Sequence[str]) -> ReadyCheck:
    return ReadyCheck(name=name, passed=not problems, summary=summary, problems=tuple(problems))


def _refused_kind(match: Match, limits: OverlapLimits) -> MatchKind | None:
    """The strongest way of matching that refuses the question, if any does."""
    if match.verdict == "invalid":
        return match.kind
    return next((kind for kind in (match.kind, *match.also) if kind in limits.refuse), None)


def _overlap(rows: Sequence[FinishedQuestion], report: OverlapReport, limits: OverlapLimits) -> ReadyCheck:
    problems = {
        f"{match.question_id}: {kind} ({use.use} {', '.join(use.subjects)})"
        for use in report.overlaps
        for match in use.matches
        if (kind := _refused_kind(match, limits))
    }
    twins = repeated([registered(row) for row in rows])
    problems |= {f"{one} and {other}: the same question twice" for one, other in twins}
    summary = f"compared with each other and with {len(report.closed_sets)} closed sets and every other earlier use"
    return _check("overlap", summary, sorted(problems))


def _disagreement(row: FinishedQuestion) -> str | None:
    if not row.checked_by:
        return "nobody checked it"
    if not row.written_by or row.checked_by == row.written_by:
        return "not known to be checked by somebody else than its writer"
    if row.verdict != "ok":
        return "its checker didn't accept it"
    if row.checked_sha256 != row.content_sha256:
        return "not known to be unchanged since the check"
    return None


def _agreement(rows: Sequence[FinishedQuestion]) -> ReadyCheck:
    problems = [f"{row.id}: {problem}" for row in rows if (problem := _disagreement(row))]
    summary = f"{len(rows) - len(problems)} of {len(rows)} accepted by somebody who didn't write them"
    return _check("agreement", summary, problems)


def _day(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value or "")
    except ValueError:
        return None


def _date_problems(row: FinishedQuestion, use_on: date, limits: DateLimits) -> Iterator[str]:
    read, expires = _day(row.read_on), _day(row.expires)
    if read is None or read > use_on:
        yield "no usable date for when the answer was read"
    elif (use_on - read).days > limits.oldest_days:
        yield f"read {(use_on - read).days} days before use"
    if expires is None and row.expires != "never" and _day(row.reference_date) is None:
        yield "doesn't say until when the answer holds"
    if expires is not None and expires <= use_on:
        yield f"the answer expires on {expires}"
    if row.expires == "never" and (moving := MOVES.search(row.query)):
        yield f'"{moving[0].lower()}" moves, but the answer is said to hold for ever'


def _dates(rows: Sequence[FinishedQuestion], use_on: date, limits: DateLimits) -> ReadyCheck:
    problems = [f"{row.id}: {problem}" for row in rows for problem in _date_problems(row, use_on, limits)]
    return _check("dates", f"for use on {use_on}", problems)


def _difficulty(rows: Sequence[FinishedQuestion], limits: DifficultyLimits) -> ReadyCheck:
    found = [row.found_share for row in rows if row.found_share is not None]
    problems = [f"{len(rows) - len(found)} questions no helper tried"] if len(found) < len(rows) else []
    if not found:
        return _check("difficulty", "not known", problems)
    hard = statistics.fmean(share < limits.hard_below for share in found)
    unfound = statistics.fmean(share == 0 for share in found)
    if hard < limits.min_hard:
        problems.append(f"{hard:.0%} are hard, at least {limits.min_hard:.0%} needed")
    if unfound > limits.max_unfound:
        problems.append(f"{unfound:.0%} were found by nobody, at most {limits.max_unfound:.0%} allowed")
    summary = f"{hard:.0%} hard, {unfound:.0%} found by nobody, median share found {statistics.median(found):.0%}"
    return _check("difficulty", summary, problems)


def _mix(rows: Sequence[FinishedQuestion], limits: MixLimits) -> ReadyCheck:
    problems = []
    counted = []  # what, how many questions, real use's share, how far it may be
    for field, wanted in limits.shares.items():
        counts = Counter(str(value) for row in rows if (value := getattr(row, field, None)) is not None)
        if missing := len(rows) - counts.total():
            problems.append(f"{missing} questions without a {field}")
        counted += [
            (f"{field} {value}", counts[value], wanted.get(value, 0), limits.points)
            for value in sorted({*wanted, *counts})
        ]
    for name, trait in limits.traits.items():
        having = sum(re.search(trait.pattern, row.query) is not None for row in rows)
        counted.append((name, having, trait.share, trait.points))
    problems += [
        f"{what}: {count / len(rows):.0%}, real use {share:.0%}"
        for what, count, share, points in counted
        if abs(count - share * len(rows)) > max(1, points * len(rows)) + 1e-9
    ]
    words = statistics.median(len(row.query.split()) for row in rows)
    low, high = limits.median_words
    if not low <= words <= high:
        problems.append(f"median length {words:g} words, real use allows {low} to {high}")
    return _check("mix", f"median length {words:g} words", problems)


def ready_checks(
    rows: Sequence[FinishedQuestion], overlap: OverlapReport, limits: ReadyLimits, use_on: date
) -> tuple[ReadyCheck, ...]:
    """The five checks over ``rows``, of which ``overlap`` says how they match earlier uses."""
    return (
        _overlap(rows, overlap, limits.overlap),
        _agreement(rows),
        _dates(rows, use_on, limits.dates),
        _difficulty(rows, limits.difficulty),
        _mix(rows, limits.mix),
    )
