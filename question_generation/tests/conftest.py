"""Shared offline fixtures: a fixed date, fixture files, and a fake model client."""

import datetime as dt
from pathlib import Path

import pytest

from question_generation import feeds
from question_generation.records import Candidate, Event

FIXTURES = Path(__file__).parent / "fixtures"
TODAY = dt.date(2026, 11, 24)


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch: pytest.MonkeyPatch) -> None:
    """Feed windows measured from a fixed date, so fixture dates stay inside or outside them."""
    monkeypatch.setattr(feeds, "TODAY", TODAY)


@pytest.fixture(autouse=True)
def no_sec_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """No SEC contact, so SEC feeds are skipped as they are for anyone without one."""
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)


def fixture_bytes(name: str) -> bytes:
    """A fixture file's raw bytes."""
    return (FIXTURES / name).read_bytes()


def make_event(category: str = "people", url: str = "https://example.com/a", **kw: str) -> Event:
    """An event with plausible defaults."""
    ev: Event = {
        "category": category,
        "feed": "example_feed",
        "title": "Example Corp appoints new CEO",
        "url": url,
        "event_date": "2026-11-20",
        "summary": "",
    }
    ev.update(kw)  # type: ignore[typeddict-item]
    return ev


def make_candidate(**kw: object) -> Candidate:
    """A planned candidate with plausible defaults."""
    cand: Candidate = {
        "cid": "search:people:0",
        "tool": "search",
        "category": "people",
        "freshness": "fresh",
        "difficulty": "hard",
        "writer_family": "anthropic",
        "method": "answer_to_question",
        "style_source": None,
        "reference_date": "2026-11-24",
        "event": make_event(),
        "effort_design": False,
        "round": "pilot",
        "recipe": None,
    }
    cand.update(kw)  # type: ignore[typeddict-item]
    return cand


class FakeLLM:
    """Answers each stage with a canned reply and records every call."""

    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls: list[tuple[str, str, str, str, int]] = []

    async def ask(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        """The canned reply for this stage; raises when the reply is an exception's message."""
        self.calls.append((family, model, prompt, stage, max_tokens))
        reply = self.replies[stage]
        if reply == "RAISE":
            raise RuntimeError("API down")
        return reply
