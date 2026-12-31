"""The plan: candidate counts, the freshness and difficulty mix, writer alternation and balance."""

import random
from collections import Counter

from conftest import make_event

from question_generation import planning
from question_generation.modes import CATEGORIES
from question_generation.records import Candidate, Cell, Event
from question_generation.selection import TARGETS

EVENTS = [make_event(cat, f"https://example.com/{i}/{k}") for i, cat in enumerate(CATEGORIES) for k in range(3)]


def run(mode: str, tgt: dict[Cell, int], events: list[Event] = EVENTS, seed: int = 7) -> list[Candidate]:
    return planning.plan(events, tgt, mode, random.Random(seed), "2026-11-24")


def test_smoke_writes_one_per_cell_and_alternates_writers() -> None:
    cands = run("smoke", TARGETS["smoke"]())
    assert len(cands) == 30
    assert [c["writer_family"] for c in cands[:4]] == ["anthropic", "openai", "anthropic", "openai"]
    assert all(c["effort_design"] is False and c["recipe"] is None for c in cands)


def test_pilot_oversamples_and_matches_the_written_count() -> None:
    cands = run("pilot", TARGETS["pilot"]())
    assert len(cands) == 857  # DATASHEET: "336 kept of 341 target from 857 written"
    weather = [c for c in cands if c["tool"] == "search" and c["category"] == "weather"]
    assert len(weather) == 45
    assert sum(c["freshness"] == "fresh" for c in weather) == round(45 * 0.9)
    assert Counter(c["method"] for c in weather) == {"answer_to_question": 23, "benchmark_style": 22}


def test_cells_without_events_are_skipped() -> None:
    cands = run("smoke", TARGETS["smoke"](), events=[make_event("news")])
    assert {c["category"] for c in cands} == {"news"}


def test_round1_is_all_fresh_and_hard() -> None:
    cands = run("round1", TARGETS["round1"]())
    assert {(c["freshness"], c["difficulty"], c["recipe"]) for c in cands} == {("fresh", "hard", "effort")}
    assert {c["style_source"] for c in cands if c["tool"] == "search"} == {None, "freshqa", "browsecomp"}


def test_balanced_mode_balances_writers_and_recipes() -> None:
    cands = run("search_e2e", {("search", "weather"): 4})
    assert len(cands) == 10
    assert Counter(c["writer_family"] for c in cands) == {"anthropic": 5, "openai": 5}
    assert Counter(c["recipe"] for c in cands) == {"longtail": 5, "linked": 5}
    assert all(c["effort_design"] for c in cands)


def test_probe_modes_are_hard_with_their_recipe() -> None:
    depth = run("research_v22", {("research", "people"): 2})
    assert {(c["difficulty"], c["recipe"]) for c in depth} == {("hard", "depth")}
    assert {c["style_source"] for c in depth} <= {"widesearch", "deepsearchqa"}


def test_an_event_made_for_a_recipe_keeps_it() -> None:
    events = [make_event("gov/legal", "https://example.com/rule"), make_event("gov/legal", recipe="joined")]
    cands = run("search_deep", {("search", "gov/legal"): 2}, events)
    assert {(c["event"]["url"], c["recipe"]) for c in cands} == {
        ("https://example.com/rule", "full_text"),
        ("https://example.com/a", "joined"),
    }
    assert {(c["difficulty"], c["style_source"]) for c in cands} == {("hard", None)}


def test_plan_is_deterministic_for_a_seed() -> None:
    assert run("round3", TARGETS["round3"]()) == run("round3", TARGETS["round3"]())
    assert run("round3", TARGETS["round3"]()) != run("round3", TARGETS["round3"](), seed=8)
