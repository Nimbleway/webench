"""Invented rows on which the table and the depth model disagree, and what reads a gain back from the report.

The tool table reads a request's opening words, so it routes every "What ..." question alike; the depth model reads all
the words, so it can tell two such questions apart, or learn a word that only marks its source."""

import signal
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from tests.router_curve_fakes import Row, one_of_each
from tests.router_fakes import row, write_release
from webench.api import RouterCurveRequest
from webench.router.curve import CurveGain, RouterCurve

FOUR_ALIKE = (
    one_of_each("north", "marmot otter lynx")
    + one_of_each("east", "heron badger gull")
    + one_of_each("south", "newt toad perch")
    + one_of_each("west", "trout puffin swift")
)
"""Any one family teaches both routers every wording."""


def causes(source: str, nouns: str) -> list[Row]:
    """Research questions the table can't tell from ``prices``: "explains" is all that marks them."""
    return [row(source, "research", f"What explains the usual price of {noun}?") for noun in nouns.split()]


def clicks(source: str, label: str, nouns: str) -> list[Row]:
    """Requests to click, one per noun, labelled ``label``."""
    return [row(source, label, f"Click the {noun} button on https://example.org/item") for noun in nouns.split()]


HARBOR = "harbor pier quay dock"
MOUNTAIN = "mountain ridge peak slope"


def topic_question(source: str, label: str, nouns: str) -> list[Row]:
    """Questions about harbors, one per noun: only their topic words tell them from ``prices``."""
    return [row(source, label, f"What is {HARBOR} {noun}?") for noun in nouns.split()]


def _speaks_of(source: str, nouns: str, *, search: str, research: str) -> list[Row]:
    first, second, third, fourth, fifth, sixth = nouns.split()
    return [
        *(row(source, "search", f"What is {search} {noun}?") for noun in (first, second, third)),
        *(row(source, "research", f"Discuss {research} {noun}") for noun in (fourth, fifth)),
        row(source, "research", f"What {research} {sixth}?"),
    ]


WORDS_OF_THE_SOURCE = _speaks_of(
    "coast", "marmot otter lynx heron badger gull", search=HARBOR, research=MOUNTAIN
) + _speaks_of("alps", "newt toad perch trout puffin swift", search=MOUNTAIN, research=HARBOR)
"""Each family's topic words mark the other label in the other family, so a depth model that saw one family gets every
"What" question of the other wrong. The table gets all but the "What" research question right, wherever it trained."""


def gain(curve: RouterCurve, test: str, setting: float | None = None) -> CurveGain:
    found = [g for g in curve.gains if (g.test, g.setting) == (test, setting)]
    assert len(found) == 1, f"{len(found)} gains for {test} {setting}; gains: {curve.gains}"
    return found[0]


def exclude_from_the_depth_model(request: RouterCurveRequest, source: str) -> RouterCurveRequest:
    """``source`` still trains the tool table: only ``[stage2]`` excludes it."""
    tool_table, stage2 = request.release.read_text().split("[stage2]")
    excluded = 'excluded_sources = ["licensed_out"]'
    assert excluded in stage2
    stage2 = stage2.replace(excluded, f'excluded_sources = ["licensed_out", "{source}"]')
    write_release(request.release, f"{tool_table}[stage2]{stage2}")
    return request


@contextmanager
def fails_after(seconds: int) -> Iterator[None]:
    """A loop inside that never ends fails its test, not hangs the run."""

    def stop(*_: object) -> None:
        pytest.fail(f"still running after {seconds} s")

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)
