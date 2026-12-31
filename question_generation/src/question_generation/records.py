"""The records that move between the steps: events, candidates and model replies."""

from typing import Any, NotRequired, TypedDict

type Json = dict[str, Any]
type Cell = tuple[str, str]
"""A quota cell: (tool, category)."""


class Event(TypedDict):
    """A dated change found in a feed; `page_text` is set when the feed record is itself the page."""

    category: str
    feed: str
    title: str
    url: str
    event_date: str | None
    summary: str
    page_text: NotRequired[str]
    read_on: NotRequired[str]
    """The day the feed gave it."""
    recipe: NotRequired[str]
    """Set by a feed made for one recipe, whose pages are read far past their opening."""
    linked_urls: NotRequired[list[str]]
    """The other pages a joined question needs."""


class FeedStat(TypedDict):
    """How many distinct events one feed had, how many were taken, and why it failed if it did."""

    available: int
    taken: int
    error: str | None


class Candidate(TypedDict):
    """One planned question and, once built, how far it got through writing and checking."""

    cid: str
    tool: str
    category: str
    freshness: str
    difficulty: str
    writer_family: str
    method: str
    style_source: str | None
    reference_date: str
    event: Event
    effort_design: bool
    round: str
    recipe: str | None
    stage: NotRequired[str | None]
    drop: NotRequired[str | None]
    style_exemplar_ids: NotRequired[list[str]]
    write: NotRequired[Json]
    noweb_answer: NotRequired[str]
    check: NotRequired[Json]
