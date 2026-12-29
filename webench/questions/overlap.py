"""Whether questions were used before in a way that spoils what they are about to test.

A question can't confirm a choice it helped to make, and nobody may ask a closed one. Any other earlier use does no
harm, so a question spent for one part can still be fresh for another.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal, get_args

from webench.errors import NothingBuiltTheSubject
from webench.models import Record
from webench.questions.register import QuestionUse, RegisteredQuestion, Use

Verdict = Literal["invalid", "weaker", "harmless"]
"""What an overlap does to a result, worst first. ``invalid``: the question built what is tested, or is closed: leave it
out. ``weaker``: it only shares a source page or a topic with one that did: report with and without it."""
MatchKind = Literal["id", "same wording", "close wording", "source page", "similar wording"]
SAME_QUESTION: frozenset[MatchKind] = frozenset({"id", "same wording", "close wording"})

CLOSE = 0.6
SIMILAR = 0.45
"""How alike two wordings are, from 0 to 1 (``_Earlier.likenesses``), to count as the same question, or as the same
topic. Starting values: each match records its likeness, so a report shows how near the line it was."""
FEED_QUESTIONS = 30
"""A page that more of the register's questions than this were written from is a feed or a dataset's own page, not a
shared source."""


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

    def worst(self) -> dict[str, Verdict]:
        """Each matched question's worst verdict."""
        matches = [match for overlap in self.overlaps for match in overlap.matches]
        worst_last = sorted(matches, key=lambda match: get_args(Verdict).index(match.verdict), reverse=True)
        return {match.question_id: match.verdict for match in worst_last}


class _Known:
    """What the register's questions say of a word, how rare it is, and of a page, whether it's a feed. The questions
    checked have no say in it: the same question must get the same verdict in any batch."""

    def __init__(self, questions: Iterable[RegisteredQuestion]) -> None:
        distinct = {(question.id, question.wording_sha256): question for question in questions}
        wordings = {question.wording_sha256: question.words for question in distinct.values()}
        holding = Counter(word for words in wordings.values() for word in words)
        # 1 + n/count, not n/count: in a small register a word that every question holds would weigh nothing, and two
        # near-copies would look unlike.
        self.weights = {word: math.log(1 + len(wordings) / count) ** 2 for word, count in holding.items()}
        self.new_word = math.log(1 + len(wordings)) ** 2
        named = Counter(page for question in distinct.values() for page in question.page_sha256)
        self.feeds = frozenset(page for page, count in named.items() if count > FEED_QUESTIONS)

    def length(self, question: RegisteredQuestion) -> float:
        return math.sqrt(sum(self.weights.get(word, self.new_word) for word in question.words))


@dataclass(frozen=True)
class _Found:
    kind: MatchKind
    earlier_id: str
    likeness: float | None = None


class _Earlier:
    """The questions of one use, indexed by each thing a match is found by."""

    def __init__(self, questions: Sequence[RegisteredQuestion], known: _Known) -> None:
        self.questions = questions
        self.weights = known.weights
        self.lengths = [known.length(question) for question in questions]
        self.ids = {question.id for question in questions}
        self.by_wording = {wording: q.id for q in questions for wording in q.wording_sha256}
        self.by_page = {page: q.id for q in questions for page in q.page_sha256 if page not in known.feeds}
        self.by_word: defaultdict[str, list[int]] = defaultdict(list)
        for index, question in enumerate(questions):
            for word in question.words:
                self.by_word[word].append(index)

    def likenesses(self, question: RegisteredQuestion, length: float) -> dict[int, float]:
        """How alike each earlier question that shares a word is, by its place in ``questions``: the cosine of the two
        sets of words, a rarer word counting more. 1 for the same words."""
        shared: defaultdict[int, float] = defaultdict(float)
        for word in question.words:
            for index in self.by_word.get(word, ()):
                shared[index] += self.weights[word]
        return {index: weight / (length * self.lengths[index]) for index, weight in shared.items()}

    def find(self, question: RegisteredQuestion, length: float) -> list[_Found]:
        """Every way ``question`` matches, the strongest first."""
        found = []
        if question.id in self.ids:
            found.append(_Found("id", question.id))
        if same := next((sha for sha in question.wording_sha256 if sha in self.by_wording), None):
            found.append(_Found("same wording", self.by_wording[same]))
        alike = self.likenesses(question, length)
        nearest = max(alike, key=alike.__getitem__, default=-1)
        likeness = alike.get(nearest, 0)
        if likeness >= CLOSE:
            found.append(_Found("close wording", self.questions[nearest].id, likeness))
        if page := next((page for page in question.page_sha256 if page in self.by_page), None):
            found.append(_Found("source page", self.by_page[page]))
        if likeness >= SIMILAR:
            found.append(_Found("similar wording", self.questions[nearest].id, likeness))
        return found


def repeated(questions: Sequence[RegisteredQuestion]) -> list[tuple[str, str]]:
    """The ids of each two of ``questions`` that are the same one. How rare a word is comes from them alone."""
    known = _Known(questions)
    held = _Earlier(questions, known)
    pairs = []
    for place, question in enumerate(questions):
        alike = held.likenesses(question, known.length(question))
        pairs += [
            (other.id, question.id)
            for index, other in enumerate(questions[:place])
            if other.id == question.id
            or not set(other.wording_sha256).isdisjoint(question.wording_sha256)
            or alike.get(index, 0) >= CLOSE
        ]
    return pairs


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
    known = _Known(recorded)
    overlaps = []
    for use in uses:
        earlier = _Earlier(use.questions, known)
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
            if (found := earlier.find(question, known.length(question)))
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
