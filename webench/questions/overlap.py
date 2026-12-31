"""Whether questions were used before in a way that spoils what they are about to test.

A question can't confirm a choice it helped to make, and nobody may ask a closed one. Any other earlier use does no
harm, so a question spent for one part can still be fresh for another.
"""

from collections.abc import Collection, Iterable, Sequence
from datetime import date
from typing import Literal, get_args

from webench.errors import NothingBuiltTheSubject
from webench.models import Record
from webench.questions.matching import CLOSE, FEED_QUESTIONS, SAME_QUESTION, SIMILAR, Earlier, Known, MatchKind
from webench.questions.register import QuestionUse, RegisteredQuestion, Use

Verdict = Literal["invalid", "weaker", "harmless"]
"""What an overlap does to a result, worst first. ``invalid``: the question built what is tested, or is closed: leave it
out. ``weaker``: it only shares a source page or a topic with one that did: report with and without it."""


class Match(Record):
    """A question about to be used, and the earlier one it matches, by the strongest of ``MatchKind``."""

    question_id: str
    earlier_id: str
    kind: MatchKind
    also: tuple[MatchKind, ...] = ()
    """The weaker ways it matches the same use."""
    verdict: Verdict
    likeness: float | None = None


class UseOverlap(Record):
    """One earlier use that shares a question, a page or a topic with the questions checked."""

    use: Use
    subjects: tuple[str, ...]
    on: date
    questions: int
    matches: tuple[Match, ...]


class OverlapReport(Record):
    schema_version: Literal[1] = 1
    register_sha256: str
    tests: tuple[str, ...]
    question_ids: tuple[str, ...]
    closed_sets: tuple[str, ...]
    """The register's closed sets. With none, no question can be refused for being closed."""
    overlaps: tuple[UseOverlap, ...]
    page_unknown: int
    """Questions whose row names no page, so that a shared one can't be seen."""
    earlier_page_unknown: int
    """The register's questions of which the same is true."""
    feeds: int
    """Pages left out of the comparison as feeds (``FEED_QUESTIONS``)."""
    close_likeness: float = CLOSE
    similar_likeness: float = SIMILAR
    feed_questions: int = FEED_QUESTIONS

    def worst(self) -> dict[str, Verdict]:
        """Each matched question's worst verdict."""
        matches = [match for overlap in self.overlaps for match in overlap.matches]
        worst_last = sorted(matches, key=lambda match: get_args(Verdict).index(match.verdict), reverse=True)
        return {match.question_id: match.verdict for match in worst_last}


def _verdict(use: QuestionUse, kind: MatchKind, tests: Collection[str]) -> Verdict:
    spoils = use.use == "closed" or (use.use == "built" and not set(use.subjects).isdisjoint(tests))
    if not spoils:
        return "harmless"
    return "invalid" if kind in SAME_QUESTION else "weaker"


def _refuse_unknown_subjects(uses: Iterable[QuestionUse], tests: Collection[str]) -> None:
    built = {subject for use in uses if use.use == "built" for subject in use.subjects}
    if unknown := sorted(set(tests) - built):
        raise NothingBuiltTheSubject(
            f"the register doesn't say which questions built {', '.join(unknown)} (it knows: "
            f"{', '.join(sorted(built)) or 'nothing'}); record them, or why there are none (--none-because)"
        )


def overlap_report(
    questions: Sequence[RegisteredQuestion], uses: Sequence[QuestionUse], *, tests: Sequence[str], register_sha256: str
) -> OverlapReport:
    """``questions`` against every use in the register. ``tests``: the subjects they are about to test, none when they
    train, or are counted, instead. NothingBuiltTheSubject for one the register has no ``built`` use of."""
    _refuse_unknown_subjects(uses, tests)
    recorded = [question for use in uses for question in use.questions]
    known = Known(recorded)
    overlaps = []
    for use in uses:
        earlier = Earlier(use.questions, known)
        matches = tuple(
            Match(
                question_id=question.id,
                earlier_id=found[0].earlier_id,
                kind=found[0].kind,
                also=tuple(weaker.kind for weaker in found[1:]),
                verdict=_verdict(use, found[0].kind, tests),
                likeness=None if found[0].likeness is None else round(found[0].likeness, 3),
            )
            for question in questions
            if (found := earlier.find(question))
        )
        if matches:
            overlaps.append(
                UseOverlap(use=use.use, subjects=use.subjects, on=use.on, questions=len(use.questions), matches=matches)
            )
    return OverlapReport(
        register_sha256=register_sha256,
        tests=tuple(tests),
        question_ids=tuple(question.id for question in questions),
        closed_sets=tuple(subject for use in uses if use.use == "closed" for subject in use.subjects),
        overlaps=tuple(overlaps),
        page_unknown=sum(not question.page_sha256 for question in questions),
        earlier_page_unknown=len({question.id for question in recorded if not question.page_sha256}),
        feeds=len(known.feeds),
    )
