"""Which questions built a candidate (``built_from.json``), and the check that none of them tests it.

A question that chose a router file says nothing about how good that file is. The file lists, for each candidate file
that isn't the release's own, the questions behind it: ids and hashes, never a question's text.
"""

import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from webench.errors import InvalidBuiltFrom, QuestionListMissing, SuiteBuiltTheCandidate
from webench.hashing import sha256_hex
from webench.models import Prompt, Record

BUILT_FROM_FILE = "built_from.json"  # in a candidate folder, unless --built-from names another
CHECKOUT = "checkout"
"""The entry of a WebRouter checkout: everything in it that isn't the baseline release's, code included."""
SHOWN_IDS = 5
PAGE_FIELDS = ("source_url", "url", "source_urls", "sources", "required_sources")  # where a question names its pages
ADDRESS = re.compile(r"https?://[^\s\"'<>)\]]+")


def wording_sha256(text: str) -> str:
    """The hash two questions share when they differ in letter case, spacing or punctuation alone."""
    return sha256_hex(re.sub(r"\W+", " ", text.lower()).strip().encode())


def page_sha256(address: str) -> str:
    """The hash two addresses share when they differ in scheme, ``www.``, query, fragment or a last slash alone."""
    return sha256_hex(re.sub(r"^https?://(www\.)?|/*([#?].*)?$", "", address.lower()).encode())


def _pages(question: Prompt) -> set[str]:
    """The hashes of the pages ``question`` was written from: none when its file doesn't name them."""
    named = json.dumps([(question.model_extra or {}).get(field) for field in PAGE_FIELDS])
    return {page_sha256(address) for address in ADDRESS.findall(named)}


Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class BuiltQuestion(Record):
    """``page_sha256`` has no default: a question written from no known page says so with an empty list. A page many
    unrelated questions share, such as a news front page, is left out by whoever writes the list."""

    id: str
    wording_sha256: Sha256
    page_sha256: tuple[Sha256, ...]


class BuiltFile(Record):
    """What built one candidate file. No question at all needs saying so, in ``none_because``."""

    sha256: str | None = None  # the file's own, once it is built: then the list holds for those bytes alone
    questions: tuple[BuiltQuestion, ...] = ()
    none_because: str | None = Field(default=None, min_length=1)


class BuiltFrom(Record):
    schema_version: Literal[1]
    files: dict[str, BuiltFile]


def read_built_from(path: Path) -> BuiltFrom:
    """QuestionListMissing when there is no file; InvalidBuiltFrom when it can't be read as one."""
    try:
        return BuiltFrom.model_validate_json(path.read_bytes())
    except OSError as error:
        raise QuestionListMissing(
            f"no {path}: list the questions that built the candidate, by id and by hashes of wording and pages, "
            "or say why none did"
        ) from error
    except ValidationError as error:
        raise InvalidBuiltFrom(f"{path}: {error}") from error


def refuse_overlap(path: Path, built: Mapping[str, str | None], questions: Iterable[Prompt]) -> list[str]:
    """``built``: the candidate files these questions judge that aren't the release's own, with the sha256 of each
    (None for a checkout, which its commit pins). QuestionListMissing when ``path`` doesn't say what built one of them;
    SuiteBuiltTheCandidate when one of ``questions`` did, by its id, its wording or a page it was written from.
    Returns what couldn't be checked, a line each, for the run to print."""
    if not built:
        return []
    lists = read_built_from(path)
    asked = list(questions)
    behind_all: list[BuiltQuestion] = []
    for name, sha256 in sorted(built.items()):
        behind = lists.files.get(name)
        if behind is None or not (behind.questions or behind.none_because):
            raise QuestionListMissing(f"{path} doesn't say which questions built {name}, nor why none did")
        if behind.sha256 not in (None, sha256):
            raise QuestionListMissing(f"{path} lists what built another {name}: its sha256 isn't this file's")
        _refuse_shared(name, behind.questions, asked)
        behind_all += behind.questions
    return _not_checked(behind_all, asked) if behind_all else []


def _not_checked(behind: Collection[BuiltQuestion], asked: Sequence[Prompt]) -> list[str]:
    found = ["overlap: close wording not checked, only the same words"]
    if no_page := sum(not _pages(q) for q in asked):
        found.append(f"overlap: page not checked for {no_page} of the {len(asked)} questions asked: none is named")
    if unlisted := {q.id for q in behind if not q.page_sha256}:
        found.append(
            f"overlap: page not checked for {len(unlisted)} questions that built the candidate: none is listed"
        )
    return found


def _refuse_shared(name: str, behind: Collection[BuiltQuestion], asked: Sequence[Prompt]) -> None:
    ids, wordings = {q.id for q in behind}, {q.wording_sha256 for q in behind}
    pages = {page for q in behind for page in q.page_sha256}
    shared = [
        q.id for q in asked if q.id in ids or wording_sha256(q.text) in wordings or not pages.isdisjoint(_pages(q))
    ]
    if shared:
        shown = ", ".join(shared[:SHOWN_IDS]) + (", ..." if len(shared) > SHOWN_IDS else "")
        raise SuiteBuiltTheCandidate(
            f"{len(shared)} of the {len(asked)} questions built {name} or share a page with one that did "
            f"({shown}), so they can't test it: "
            "ask questions that didn't"
        )
