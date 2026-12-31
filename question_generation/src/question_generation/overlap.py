"""Overlap between a new question set and earlier ones: by id, normalised text, source page and FR document.

A new set must share nothing with any earlier set. Federal Register documents are matched by document number, because
older runs stored federalregister.gov URLs and newer ones the same document on govinfo.gov.
"""

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from question_generation.records import Json
from question_generation.selection import norm, read_jsonl

AS_OF = "\n\n(Asked as of"
"""The suffix a run appends to a question's text; never part of what is compared."""
FR_HOSTS = ("federalregister.gov", "govinfo.gov")
FR_DOCUMENT = re.compile(r"(?<!\d)\d{4}-\d{5}(?!\d)")
"""A document number, not five digits out of a longer run."""
SET_FILE_WORDS = ("kept", "questions")
STAGING_PREFIX = ".merge-"
"""A merge writes its set in a folder with this prefix beside the output until it is complete."""
"""A file in an earlier-set folder is read when its name has one of these words (not events or candidates)."""
KINDS = ("id", "text", "source_url", "fr_document")
INTERNAL_KINDS = ("id", "text", "fr_document")
"""Inside one set, two questions on one source page are allowed, as in the source."""


@dataclass(frozen=True)
class Overlap:
    """One new row that matches an earlier one, by which key."""

    id: str
    kind: str
    key: str


@dataclass
class Index:
    """The keys of every earlier question, by kind."""

    by_kind: dict[str, set[str]] = field(default_factory=lambda: {k: set() for k in KINDS})

    @property
    def ids(self) -> set[str]:
        return self.by_kind["id"]

    @property
    def texts(self) -> set[str]:
        return self.by_kind["text"]

    def add(self, row: Json) -> None:
        """Add one row's keys."""
        for kind, found in keys(row).items():
            self.by_kind[kind].update(found)

    def match(self, row: Json, kinds: tuple[str, ...] = KINDS) -> Overlap | None:
        """The row's first key of these kinds, in order, that is already here."""
        k = keys(row)
        shared = ((kind, key) for kind in kinds for key in k.get(kind, []) if key in self.by_kind[kind])
        hit = next(shared, None)
        return Overlap(str(row.get("id")), *hit) if hit else None


def normalise(query: str) -> str:
    """The question's words, lowercased, without punctuation or the as-of suffix."""
    return norm(query.split(AS_OF)[0])


def host(url: str) -> str:
    """The URL's host, lowercased; empty when it has none or is not a URL."""
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


def fr_document(url: str) -> str | None:
    """The Federal Register document number in a URL on federalregister.gov or govinfo.gov (or a subdomain)."""
    at = host(url)
    if not any(at == official or at.endswith("." + official) for official in FR_HOSTS):
        return None
    m = FR_DOCUMENT.search(url)
    return m.group(0) if m else None


def text_of(row: Json) -> str:
    """The question text: `query` in question sets, `question` in some older files."""
    return str(row.get("query") or row.get("question") or "")


def keys(row: Json) -> dict[str, list[str]]:
    """The row's non-empty keys by kind. A question joined from several pages has a key for each of them."""
    urls = [str(url) for url in (row.get("source_url"), *(row.get("linked_urls") or [])) if url]
    found = {
        "id": [str(row.get("id") or "")],
        "text": [normalise(text_of(row))],
        "source_url": urls,
        "fr_document": [fr_document(url) or "" for url in urls],
    }
    kept = {kind: [key for key in of_kind if key] for kind, of_kind in found.items()}
    return {kind: of_kind for kind, of_kind in kept.items() if of_kind}


def index(rows: Iterable[Json]) -> Index:
    """The keys of every row."""
    idx = Index()
    for r in rows:
        idx.add(r)
    return idx


def find(earlier: Index, rows: Iterable[Json]) -> list[Overlap]:
    """Every row that overlaps, once each: by its first key shared with an earlier set, or else as a repeat.

    A repeat is a row that shares an id, a text or an FR document with a row before it in `rows`.
    """
    seen = Index()
    found = []
    for r in rows:
        if o := earlier.match(r) or seen.match(r, INTERNAL_KINDS):
            found.append(o)
        seen.add(r)
    return found


class NoQuestionRows(ValueError):
    """An earlier set holds no row with an id, a text or a source page, so nothing would be checked against it."""


def read_set(path: Path) -> list[Json]:
    """One earlier set's question rows: a JSON Lines or JSON file, or a folder searched for question files.

    A set none of whose rows has an id, a text or a source page is refused rather than silently not checked.
    """
    files = sorted(question_files(path)) if path.is_dir() else [path]
    return checked_rows(path, [r for f in files for r in read_rows(f)])


def checked_rows(path: Path, rows: list[Json]) -> list[Json]:
    """Require at least one question with an overlap key."""
    if not any(keys(r) for r in rows):
        raise NoQuestionRows(
            f"{path} has no question rows: a folder is searched for JSON (Lines) files named *kept* or *questions*, "
            "a JSON file must be a list or hold `questions`, and a row needs an id, a text or a source page"
        )
    return rows


def question_files(folder: Path) -> Iterator[Path]:
    """The folder's question files, at any depth (see SET_FILE_WORDS), outside merge staging folders.

    Only STAGING_PREFIX folders are skipped, so a set still being written is not read early; other hidden folders are.
    """
    return (
        f
        for f in folder.rglob("*")
        if f.suffix in (".jsonl", ".json")
        and any(w in f.name for w in SET_FILE_WORDS)
        and not any(part.startswith(STAGING_PREFIX) for part in f.relative_to(folder).parts[:-1])
    )


def read_rows(path: Path) -> list[Json]:
    """A file's question rows: JSON Lines, a JSON list, or a JSON object holding `questions`."""
    if path.suffix == ".jsonl":
        return [r for r in read_jsonl(path) if isinstance(r, dict)]
    data = json.loads(path.read_text())
    rows = data.get("questions", []) if isinstance(data, dict) else data
    return [r for r in rows if isinstance(r, dict)]
