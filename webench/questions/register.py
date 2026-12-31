"""The question register: a JSONL file, one line per use of a list of questions, kept outside this repo.

A question is held as its id and as hashes: of its wording, of each word in it (which close wording is found by) and
of the pages it was written from. A closed set can so be registered, and checked against, without showing a question
to whoever reads the register. The hashes don't stop someone who guesses words: keep a register of closed questions
as private as the questions.
"""

import re
import unicodedata
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import quote, unquote, unquote_to_bytes

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from webench.errors import CorruptRecord, RegisterMissing
from webench.hashing import sha256_hex
from webench.models import Record
from webench.store.files import parse_jsonl

Use = Literal["built", "tested", "read", "closed"]
"""What was done with the questions: they ``built`` a part of WebRouter or the judge (chose, fitted or tuned it),
``tested`` one, or their results were ``read``; or they are ``closed``: nobody may ask, count or tune on them."""
WORD_HASH_CHARS = 8  # 32 bits: two of a hundred thousand different words share a hash about once
_ADDRESS_START = re.compile(r"https?://(?=[\w\[])", re.IGNORECASE)
# Where the next address of a list starts. One right after any of these marks is part of the address before it: a
# redirect's target, or the page an archive copied.
_NEXT_ADDRESS = r"(?<![=/?&+:])https?://"
_WHOLE_ADDRESS = re.compile(rf"https?://(?:(?!{_NEXT_ADDRESS})\S)+", re.IGNORECASE)
# In a text, up to the next address, a quote, a table's bar, a bracket the address didn't open, or a backslash (a list
# written as text escapes with one).
_IN_ADDRESS = r"[^\s\"'`|<>()\[\]\\]"
_ADDRESS_IN_TEXT = re.compile(
    rf"https?://(?:(?!{_NEXT_ADDRESS})(?:{_IN_ADDRESS}|\({_IN_ADDRESS}*\)|\[{_IN_ADDRESS}*\]|(?<=\w)'(?=\w)))+",
    re.IGNORECASE,
)
_PARTS = re.compile(
    r"(?P<scheme>https?)://(?:www\.)?(?P<host>[^/?#]*)(?P<path>[^?#]*)(?:\?(?P<query>[^#]*))?", re.IGNORECASE
)
_DEFAULT_PORT = {"http": ":80", "https": ":443"}
# What a run adds to a question's text (``Prompt.asked_text``).
_ASKED_AS_OF = re.compile(r"\s*\(Asked as of \d{4}-\d{2}-\d{2}\.\)\s*$", re.IGNORECASE)
# Chinese, Japanese, Thai, Lao, Burmese and Khmer: scripts that put no space between words.
_UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0003ffff"
)
# A name keeps its symbols, so that C++ and C# are two words, not one word they share and a symbol.
_WORD = re.compile(rf"(?P<unspaced>[{_UNSPACED}]+)|[^\s{_UNSPACED}]+(?: [+#](?= |$))*")
# With every currency sign, the symbols that change what a question asks: C++ or C#, 5 or 5%, over or under 50.
_SYMBOLS = frozenset("+#%\u2030\u00b0=<>\u2264\u2265\u2260\u00b1\u00d7\u00f7")
# Markdown's heading, quote or list mark, which is none of those.
_LINE_MARK = re.compile(r"^\s*[#>+]+\s", re.MULTILINE)

# What a mailing, an ad or a share adds to a page's address.
_TRACKING = re.compile(r"(utm_\w+|gclid|fbclid|msclkid|mc_[ce]id|igshid|ref_src)(=|$)", re.IGNORECASE)

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Question(BaseModel):
    """The fields of a question's row the register reads. Any other, an expected answer among them, is dropped."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    query: str
    instructions: str | None = None
    task: str | None = None
    """With ``instructions``: what a job asks, in a ``query`` that also holds instructions many jobs share. Without
    them it may be a mere label."""
    split: str | None = None
    # where a row names the pages the question was written from, as an address or a list or table of them
    source_url: object = None
    linked_urls: object = None  # the generator's other pages of a question joined from several
    url: object = None
    source_urls: object = None
    sources: object = None
    required_sources: object = None

    @field_validator("query")
    @classmethod
    def _asks_something(cls, query: str) -> str:
        """Every question without a word would have the same wording."""
        if not any(c.isalnum() for c in _normalized(query)):
            raise ValueError("it holds no word")
        return query


_PAGE_FIELDS = frozenset({"source_url", "linked_urls", "url", "source_urls", "sources", "required_sources"})


class RegisteredQuestion(Record):
    id: str
    wording_sha256: tuple[Sha256, ...] = Field(min_length=1)
    """Of the whole question and, for a job, of its task alone."""
    words: tuple[str, ...]
    """Of the whole question."""
    task_words: tuple[str, ...] = ()
    """Of a job's task alone, whose instructions many jobs share. Empty when the row doesn't keep the two apart."""
    page_sha256: tuple[Sha256, ...]
    """Empty when the question's row names no page: then nothing can be said about a shared one."""


class QuestionUse(Record):
    schema_version: Literal[1] = 1
    use: Use
    subjects: tuple[str, ...] = Field(min_length=1)
    """What the questions built, tested or were read for; for a closed set, its name."""
    on: date
    questions: tuple[RegisteredQuestion, ...] = ()
    none_because: str | None = Field(default=None, min_length=1)
    note: str | None = None

    @model_validator(mode="after")
    def _says_which_questions(self) -> Self:
        if bool(self.questions) == bool(self.none_because):
            raise ValueError("a use lists its questions, or says in none_because why there are none")
        return self


def _normalized(text: str) -> str:
    """What two wordings share when they differ in letter case, spacing, ordinary punctuation or the date asked alone.
    A symbol with a meaning stands as a word of its own, so the spacing around it doesn't count either."""
    # NFKC: an accent can be one character or two, and Japanese writes Q1 at two widths.
    folded = unicodedata.normalize("NFKC", _LINE_MARK.sub("", _ASKED_AS_OF.sub("", text))).lower()
    return " ".join("".join(map(_kept, folded)).split())


def _kept(character: str) -> str:
    category = unicodedata.category(character)
    if character in _SYMBOLS or category == "Sc":
        return f" {character} "
    # A mark is no letter to ``isalnum``, but Thai and Hindi write vowels as marks.
    return character if character.isalnum() or category[0] == "M" else " "


def _word_hashes(wording: str) -> tuple[str, ...]:
    """The hash of every word of a normalized wording, however short. Where a script puts no space between words, of
    each pair of neighbouring characters instead."""
    words: set[str] = set()
    for run in _WORD.finditer(wording):
        text = run.group()
        words |= {text[i : i + 2] for i in range(len(text) - 1)} if run["unspaced"] and len(text) > 1 else {text}
    return tuple(sorted({sha256_hex(word.encode())[:WORD_HASH_CHARS] for word in words}))


def _addresses(named: object) -> Iterator[str]:
    """Every address in what a page field holds, at any depth, and every address inside one: a link to a page, or an
    archive's copy of it, names that page too. One that is a whole text is taken with every bracket and quote in it:
    cut there, two pages would count as one."""
    if isinstance(named, dict):
        named = [*named, *named.values()]
    if isinstance(named, list):
        for part in named:
            yield from _addresses(part)
    elif isinstance(named, str):
        whole = _WHOLE_ADDRESS.fullmatch(named.strip())
        for address in [whole.group()] if whole else _ADDRESS_IN_TEXT.findall(named):
            yield from _address_and_targets(address)


def _address_and_targets(address: str) -> Iterator[str]:
    """An address and the page addresses nested inside it.

    Query strings are split before looking for targets, so a redirect's own flags do not become part of the target
    page: ``?q=https://example.org/a&sa=D`` names ``https://example.org/a``, not ``https://example.org/a&sa=D``.
    """
    yield address
    parts = _PARTS.match(address)
    if parts is None:
        return
    for start in _ADDRESS_START.finditer(parts["path"]):
        yield from _addresses(parts["path"][start.start() :])
    for item in (parts["query"] or "").split("&"):
        value = item.split("=", 1)[-1]
        if value:
            yield from _addresses(unquote(value.replace("+", " ")))


def page_sha256(address: str) -> str:
    """The hash two addresses share when they differ in scheme, ``www.``, the host's letter case, a default port,
    percent-encoding, tracking tags, fragment or a last slash alone. The rest of the query counts: it can be all that
    tells one item of a site from the next."""
    parts = _PARTS.match(address)
    assert parts is not None  # ``_addresses`` finds only what starts with a scheme
    host = parts["host"].lower().removesuffix(_DEFAULT_PORT[parts["scheme"].lower()])
    path = "/".join(map(_one_encoding, parts["path"].rstrip("/").split("/")))
    # In a query, unlike in a path, "+" is a space.
    query = (parts["query"] or "").replace("+", " ")
    kept = sorted(
        "=".join(map(_one_encoding, part.split("=", 1)))
        for part in query.split("&")
        if part and not _TRACKING.match(part)
    )
    return sha256_hex("?".join([host + path, *(["&".join(kept)] if kept else [])]).encode())


def _one_encoding(part: str) -> str:
    """A piece of an address with everything percent-encoded that can be, however it was written. As bytes: an older
    site's letters may not be UTF-8."""
    return quote(unquote_to_bytes(part), safe="")


def registered(question: Question) -> RegisteredQuestion:
    whole, task = _normalized(question.query), _normalized(question.task or "")
    is_job = bool(question.instructions and task and task in whole)
    named = question.model_dump(mode="json", include=set(_PAGE_FIELDS))
    pages = {page_sha256(address.rstrip(".,;:!*")) for address in _addresses(named)}
    return RegisteredQuestion(
        id=question.id,
        wording_sha256=tuple(sorted({sha256_hex(wording.encode()) for wording in (whole, task if is_job else whole)})),
        words=_word_hashes(whole),
        task_words=_word_hashes(task) if is_job else (),
        page_sha256=tuple(sorted(pages)),
    )


class Register(Record):
    sha256: Sha256
    uses: tuple[QuestionUse, ...]


def read_register(path: Path) -> Register:
    """Every use in the register, in the order recorded, and the sha256 of the bytes they were read from.
    RegisterMissing when there is no file, and CorruptRecord when it holds no use or its last one was cut short: a
    check would pass the questions it never compared."""
    if not path.is_file():
        raise RegisterMissing(f"{path}: no question register there; fix --register, or record a first use")
    data = path.read_bytes()
    if not (uses := parse_jsonl(data, QuestionUse, where=path, appended=False)):
        raise CorruptRecord(f"{path}: the register holds no use")
    return Register(sha256=sha256_hex(data), uses=tuple(uses))
