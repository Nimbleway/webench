"""One fact-check's pages, for a judge version that reads whole pages (``budgets.whole_page_chars``): the provider is
asked for each page once, ``Pages.show`` gives its first part and says how much there is, and ``Pages.find`` searches
all of it in passages."""

from __future__ import annotations

import re
import threading
import unicodedata
from bisect import bisect_left, bisect_right
from concurrent.futures import Future
from dataclasses import dataclass

from web_evals.clients.evidence.providers import PAGE_WITHOUT_TEXT
from web_evals.errors import result_error
from web_evals.scoring.evidence.evidence_report import PageRead
from web_evals.types import EvidenceTools

_PASSAGE_CHARS = 1_500
# Less than a passage, so a value on the border of two is whole in one of them.
_PASSAGE_STEP = 1_200
_MAX_PASSAGES = 4

_OPENED_WITHOUT_TEXT = "{url} opened, but no text could be read from it. That says nothing about what the page states."

# Lao, Thai, Burmese, Khmer, Japanese and Chinese put no spaces between words, so each of their letters is a word: a
# word of theirs is then found inside a sentence.
_UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3005-\u3007\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uf900-\ufaff\uff66-\uff9f\U00020000-\U000323af"
)
# Accents and vowel signs written as characters of their own, part of the letter before them. The variation selectors
# (U+FE00 to U+FE0F) only choose how a letter is drawn.
_MARKS = "".join(
    chr(code)
    for code in range(0x20000)
    if unicodedata.category(chr(code)).startswith("M") and not 0xFE00 <= code <= 0xFE0F
)

# A number with its thousands separators and decimal point, or a run of letters: "$130.5B" is two words, so the number
# is found without its unit. All patterns must take linear time on any page, hence the possessive ``++`` and ``*+``.
_NUMBER = r"\d+(?:(?:(?<!\d{4}),(?=\d{3}(?!\d))|\.(?=\d))\d+)*"
_WORD = re.compile(rf"{_NUMBER}|(?:[^\W\d_{_UNSPACED}]++[{_MARKS}]*+)++|[^\W\d_][{_MARKS}]*+")
# A date or a release number, whose dots are punctuation.
_DOTTED = re.compile(r"(?<!\d)\d++(?:\.\d++){2,}")
# A number, and its unit when one directly follows it (optional, so that a number without one is read only once).
_FIGURE = re.compile(rf"({_NUMBER})(?: ?([KMBT]|[BMT]N|thousand|million|billion|trillion)(?![^\W_]))?", re.IGNORECASE)


@dataclass(frozen=True)
class _Words:
    """A text's words as they are compared (``_compared``), and where each stands in the text."""

    words: list[str]
    starts: list[int]
    ends: list[int]


@dataclass(frozen=True)
class _Passage:
    """A part of a page, and the page's words that are whole in it: from ``first`` up to ``stop``."""

    text: str
    first: int
    stop: int


def _page_of(url: str) -> str:
    """``url`` without its fragment, which names a place in the page, unless it is a route (``#/reports``,
    ``#!/reports``): a single-page app shows another page for each."""
    page, _, fragment = url.partition("#")
    return url if fragment.startswith(("/", "!")) else page


class Pages:
    """The pages of one fact-check, read with ``tools``. Safe to call from several threads: calls for one page wait for
    its one read, and different pages are read at the same time. URLs of one page (``_page_of``) are
    read by the first of them asked for, as given."""

    def __init__(self, tools: EvidenceTools, *, shown_chars: int, whole_chars: int, searchable: bool) -> None:
        """``searchable``: the verifier is offered ``find_in_page``, so a page shown in part names it."""
        self._tools = tools
        self._shown_chars = shown_chars
        self._whole_chars = whole_chars
        self._search_hint = " Use find_in_page to search the whole page." if searchable else ""
        self._texts: dict[str, Future[str]] = {}
        self._lock = threading.Lock()
        self.reads: list[PageRead] = []  # every read, in the order they ended

    def show(self, url: str) -> str:
        """The first part of the page at ``url``, and how much of the page that is. Raises what its read raises."""
        text = self._text(url)
        if not text:
            return _OPENED_WITHOUT_TEXT.format(url=url)
        if len(text) <= self._shown_chars:
            return f"{text}\n\n[End of the page: all of it is shown.]"
        return (
            f"{text[: self._shown_chars]}\n\n[Only the first {self._shown_chars:,} of {self._length(text)} are shown."
            f"{self._search_hint}]"
        )

    def find(self, url: str, wanted: str) -> str:
        """The passages of the page at ``url`` that hold the words of ``wanted`` (``words_in``) one after the other,
        else those that hold most of them. Raises what the page's read raises."""
        text = self._text(url)
        return _search(text, wanted, self._length(text)) if text else _OPENED_WITHOUT_TEXT.format(url=url)

    def _length(self, text: str) -> str:
        """The length of a page as the verifier is told it. One as long as a page is read may go on."""
        beyond = ", and the page goes on beyond them" if len(text) >= self._whole_chars else ""
        return f"{len(text):,} characters{beyond}"

    def _text(self, url: str) -> str:
        """The page's text, empty when it has none. A read that failed is not kept, so the next call reads again."""
        page = _page_of(url)
        own: Future[str] = Future()
        with self._lock:
            read = self._texts.setdefault(page, own)
        if read is not own:
            return read.result()
        try:
            own.set_result(self._read(url))
        except BaseException as exc:  # whatever ended the read, the calls waiting for it must end too
            error = result_error(f"{type(exc).__name__}: {exc}")
            self.reads.append(PageRead(url=url, status="not_opened", error=error))
            with self._lock:
                del self._texts[page]
            own.set_exception(exc)
        return own.result()

    def _read(self, url: str) -> str:
        text = self._tools.fetch(url, page_chars=self._whole_chars)
        if text.strip() in ("", PAGE_WITHOUT_TEXT.format(url=url)):
            self.reads.append(PageRead(url=url, status="empty"))
            return ""
        self.reads.append(PageRead(url=url, status="read", chars=len(text), whole=len(text) < self._whole_chars))
        return text


def words_in(text: str) -> list[str]:
    """The words of ``text`` as a page is searched for them: none for a text of punctuation only."""
    return _words(text).words


def _compared(word: str) -> str:
    """``word`` in lowercase, without thousands separators, each accent joined to its letter where it can be."""
    return unicodedata.normalize("NFC", word.replace(",", "").casefold())


def _words(text: str) -> _Words:
    # The dots are replaced one for one, so the words' places are still the text's.
    found = list(_WORD.finditer(_DOTTED.sub(lambda dotted: dotted.group().replace(".", " "), text)))
    return _Words(
        words=[_compared(word.group()) for word in found],
        starts=[word.start() for word in found],
        ends=[word.end() for word in found],
    )


def _passages(text: str, page: _Words) -> list[_Passage]:
    starts = range(0, max(1, len(text) - _PASSAGE_CHARS + _PASSAGE_STEP), _PASSAGE_STEP)
    return [
        _Passage(
            text=text[start : start + _PASSAGE_CHARS],
            first=bisect_left(page.starts, start),
            stop=bisect_right(page.ends, start + _PASSAGE_CHARS),
        )
        for start in starts
    ]


def _search(text: str, wanted: str, length: str) -> str:
    page = _words(text)
    passages = _passages(text, page)
    words = words_in(wanted)
    phrase = f" {' '.join(words)} "

    def holding(*, words_beyond: int) -> list[_Passage]:
        return [p for p in passages if phrase in f" {' '.join(page.words[p.first : p.stop + words_beyond])} "]

    # A text longer than the passages' overlap may be whole in none of them: it is then found where it starts.
    if found := holding(words_beyond=0) or holding(words_beyond=len(words) - 1):
        heading = f"Found in {len(found)} passage(s) of {length}."
        shown = found[:_MAX_PASSAGES]
    else:
        figures = {number.replace(",", "") for number, unit in _FIGURE.findall(wanted) if unit}
        shown = _closest(passages, page.words, set(words), figures)
        heading = f"Not found word for word in {length}{'; the closest passages' if shown else ''}."
    return "\n\n".join([heading, *(f"[...] {passage.text} [...]" for passage in shown)])


def _closest(passages: list[_Passage], words: list[str], wanted: set[str], figures: set[str]) -> list[_Passage]:
    """The passages with the most of the ``wanted`` words, of those with at least half of them, in the page's order.
    Of passages with equally many, those with one of the ``figures`` are chosen first: a page may write its unit another
    way ("$130.5 billion" for "$130.5B")."""
    shared = [len(wanted.intersection(words[p.first : p.stop])) for p in passages]
    figure = [not figures.isdisjoint(words[p.first : p.stop]) for p in passages]
    most = sorted(range(len(passages)), key=lambda i: (shared[i], figure[i]), reverse=True)[:_MAX_PASSAGES]
    return [passages[i] for i in sorted(most) if shared[i] * 2 >= len(wanted)]
