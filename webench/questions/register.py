"""The question register: a JSONL file, one line per use of a list of questions, kept outside this repo.

A question is held as its id and as hashes: of its wording, of each word in it (which close wording is found by) and
of the pages it was written from. A closed set can so be registered, and checked against, without showing a question
to whoever reads the register. The hashes don't stop someone who guesses words: keep a register of closed questions
as private as the questions.
"""

import json
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from webench.errors import CorruptRecord, RegisterMissing
from webench.hashing import sha256_hex
from webench.models import Record
from webench.store.files import read_jsonl

Use = Literal["built", "tested", "read", "closed"]
"""What was done with the questions: they ``built`` a part of WebRouter or the judge (chose, fitted or tuned it),
``tested`` one, or their results were ``read``; or they are ``closed``: nobody may ask, count or tune on them."""
WORD_HASH_CHARS = 8  # 32 bits: two of a hundred thousand different words share a hash about once
# Up to the next address, or a backslash: JSON writes a line break or a quote with one.
_ADDRESS = re.compile(r"https?://(?:(?!https?://)[^\s\"'<>)\]\\])+")
_WORD = re.compile(r"\w{3,}")

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Question(BaseModel):
    """The fields of a question's row the register reads. Any other, an expected answer among them, is dropped."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    query: str = Field(pattern=r"\w")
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


class RegisteredQuestion(Record):
    id: str
    wording_sha256: tuple[Sha256, ...] = Field(min_length=1)
    """Of the whole question and, for a job, of its task alone."""
    words: tuple[str, ...]
    page_sha256: tuple[Sha256, ...]
    """Two for an address with a query. Empty when the question's row names no page: then nothing can be said about a
    shared one."""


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
    """What two wordings share when they differ in letter case, spacing or punctuation alone."""
    # NFC: an accent can be one character or two, and the second would split its word.
    return re.sub(r"\W+", " ", unicodedata.normalize("NFC", text).lower()).strip()


def page_sha256(address: str) -> set[str]:
    """The hash two addresses share when they differ in scheme, ``www.``, query, fragment or a last slash alone; and
    one with the query, which can be all that tells one item of a site from the next."""
    whole = re.sub(r"^https?://(www\.)?|#.*$", "", address.lower())
    page, _, query = whole.partition("?")
    page = page.rstrip("/")
    return {sha256_hex(name.encode()) for name in ((page, f"{page}?{query}") if query else (page,))}


def registered(question: Question) -> RegisteredQuestion:
    whole, task = _normalized(question.query), _normalized(question.task or "")
    asks = task if question.instructions and task and task in whole else whole
    row = json.dumps(
        question.model_dump(mode="json", exclude={"id", "query", "instructions", "task", "split"}), ensure_ascii=False
    )
    pages = {sha for address in _ADDRESS.findall(row) for sha in page_sha256(address.rstrip(".,;"))}
    words = {sha256_hex(word.encode())[:WORD_HASH_CHARS] for word in _WORD.findall(asks)}
    return RegisteredQuestion(
        id=question.id,
        wording_sha256=tuple(sorted({sha256_hex(wording.encode()) for wording in (whole, asks)})),
        words=tuple(sorted(words)),
        page_sha256=tuple(sorted(pages)),
    )


def read_register(path: Path) -> list[QuestionUse]:
    """Every use in the register, in the order recorded. RegisterMissing when there is no file, and CorruptRecord when
    it holds no use or its last one was cut short: a check would pass the questions it never compared."""
    if not path.is_file():
        raise RegisterMissing(f"{path}: no question register there; fix --register, or record a first use")
    if not (uses := read_jsonl(path, QuestionUse, appended=False)):
        raise CorruptRecord(f"{path}: the register holds no use")
    return uses
