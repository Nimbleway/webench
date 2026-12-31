"""How a question is found among earlier ones: by its id, its wording, its words or a page it was written from."""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Literal

from webench.questions.register import RegisteredQuestion

MatchKind = Literal["id", "same wording", "close wording", "source page", "similar wording"]
SAME_QUESTION: frozenset[MatchKind] = frozenset({"id", "same wording", "close wording"})

CLOSE = 0.6
SIMILAR = 0.45
"""How alike two wordings are, from 0 to 1 (``Earlier.likenesses``), to count as the same question, or as the same
topic. On made-up pairs, most reworded copies reach CLOSE and nearly all reach SIMILAR; unrelated questions reach
neither. No limit tells a copy from a question on the same frame that asks for another name or period (Q1, Q2): many of
those reach CLOSE too, most of all in a small register, where no word is known to be common. Each match records its
likeness, so a report shows how near the line it was."""
FEED_QUESTIONS = 30
"""A page that more of the register's questions than this were written from is a feed or a dataset's own page, not a
shared source."""


class Known:
    """What the register's questions say of a word, how rare it is, and of a page, whether it's a feed. The questions
    checked have no say in it: the same question must get the same verdict in any batch."""

    def __init__(self, questions: Sequence[RegisteredQuestion]) -> None:
        wordings = {q.wording_sha256: {*q.words, *q.task_words} for q in questions}
        holding = Counter(word for words in wordings.values() for word in words)
        # 1 + n/count, not n/count: in a small register a word that every question holds would weigh nothing, and two
        # near-copies would look unlike.
        self.weights = {word: math.log(1 + len(wordings) / count) ** 2 for word, count in holding.items()}
        self.new_word = math.log(1 + len(wordings)) ** 2
        # By wording, not id: a check's planted copies of a question carry new ids.
        named = Counter(
            page
            for page, _ in {(page, question.wording_sha256) for question in questions for page in question.page_sha256}
        )
        self.feeds = frozenset(page for page, count in named.items() if count > FEED_QUESTIONS)

    def length(self, words: Iterable[str]) -> float:
        return math.sqrt(sum(self.weights.get(word, self.new_word) for word in words))


@dataclass(frozen=True)
class Found:
    kind: MatchKind
    earlier_id: str
    likeness: float | None = None


@dataclass(frozen=True)
class _Wording:
    """One set of words a question is compared by: all of its own, or those of a job's task."""

    words: tuple[str, ...]
    has_instructions: bool


def _wordings(question: RegisteredQuestion) -> list[_Wording]:
    whole = _Wording(question.words, has_instructions=bool(question.task_words))
    return [whole, _Wording(question.task_words, has_instructions=False)] if question.task_words else [whole]


@dataclass(frozen=True, eq=False)
class _Held:
    """An earlier question's wording: the question's place in its use, and the wording's length. Equal to itself alone:
    a job's two wordings can have one length."""

    place: int
    length: float


class Earlier:
    """The questions of one use, indexed by each thing a match is found by."""

    def __init__(self, questions: Sequence[RegisteredQuestion], known: Known) -> None:
        self.questions = questions
        self.known = known
        self.ids = {question.id for question in questions}
        self.by_wording = {wording: q.id for q in questions for wording in q.wording_sha256}
        self.by_page = {page: q.id for q in questions for page in q.page_sha256 if page not in known.feeds}
        self.by_word: defaultdict[str, list[_Held]] = defaultdict(list)
        self.by_word_with_instructions: defaultdict[str, list[_Held]] = defaultdict(list)
        for place, question in enumerate(questions):
            for wording in _wordings(question):
                held = _Held(place, known.length(wording.words))
                index = self.by_word_with_instructions if wording.has_instructions else self.by_word
                for word in wording.words:
                    index[word].append(held)

    def likenesses(self, question: RegisteredQuestion) -> dict[int, float]:
        """How alike each earlier question that shares a word is, by its place in ``questions``. The most alike of
        their wordings count."""
        alike: dict[int, float] = {}
        for wording in _wordings(question):
            for held, likeness in self._held_like(wording).items():
                alike[held.place] = max(alike.get(held.place, 0), likeness)
        return alike

    def _held_like(self, wording: _Wording) -> dict[_Held, float]:
        """The cosine of ``wording``'s words and each held wording's that shares one, a rarer word counting more: 1 for
        the same words. Never the whole of one job against the whole of another: they can share their instructions
        alone."""
        indexes = [self.by_word] if wording.has_instructions else [self.by_word, self.by_word_with_instructions]
        shared: defaultdict[_Held, float] = defaultdict(float)
        for word, index in product(wording.words, indexes):
            for held in index.get(word, ()):
                shared[held] += self.known.weights[word]
        length = self.known.length(wording.words)
        return {held: weight / (length * held.length) for held, weight in shared.items()}

    def find(self, question: RegisteredQuestion) -> list[Found]:
        """Every way ``question`` matches, the strongest first."""
        found = []
        if question.id in self.ids:
            found.append(Found("id", question.id))
        if same := next((sha for sha in question.wording_sha256 if sha in self.by_wording), None):
            found.append(Found("same wording", self.by_wording[same]))
        alike = self.likenesses(question)
        nearest = max(alike, key=alike.__getitem__, default=-1)
        likeness = alike.get(nearest, 0)
        if likeness >= CLOSE:
            found.append(Found("close wording", self.questions[nearest].id, likeness))
        if page := next((page for page in question.page_sha256 if page in self.by_page), None):
            found.append(Found("source page", self.by_page[page]))
        if likeness >= SIMILAR:
            found.append(Found("similar wording", self.questions[nearest].id, likeness))
        return found


def repeated(questions: Sequence[RegisteredQuestion]) -> list[tuple[str, str]]:
    """The ids of each two of ``questions`` that are the same one. How rare a word is comes from them alone."""
    held = Earlier(questions, Known(questions))
    pairs = []
    for place, question in enumerate(questions):
        alike = held.likenesses(question)
        pairs += [
            (other.id, question.id)
            for index, other in enumerate(questions[:place])
            if other.id == question.id
            or not set(other.wording_sha256).isdisjoint(question.wording_sha256)
            or alike.get(index, 0) >= CLOSE
        ]
    return pairs
