"""build_one end to end with fake model clients: what is called, with what, and where a candidate stops."""

import asyncio
import json
from pathlib import Path

import pytest
from conftest import FakeLLM, make_candidate, make_event

from question_generation.checking import NOWEB_MODEL
from question_generation.feeds import event
from question_generation.pipeline import Options, build_one, usable_events
from question_generation.records import Candidate
from question_generation.writing import Exemplars

PAGE = "Example Corp named Dana Example as chief financial officer on 20 November 2026. " * 4
WRITE = json.dumps({"query": "Who now leads finance at Example Corp?", "freshness": "fresh", "difficulty": "hard"})
GOOD_CHECK = json.dumps(
    {"grounded": True, "gives_away": False, "makes_sense": True, "category": "people", "real_person": True, "smart": 4}
)


def build(replies: dict[str, str], cand: Candidate | None = None, examples: Exemplars | None = None) -> Candidate:
    llm = FakeLLM(replies)
    out = asyncio.run(build_one(llm, cand or make_candidate(), PAGE, examples or {}))
    out["calls"] = llm.calls  # type: ignore[typeddict-unknown-key]
    return out


def test_kept_question_goes_through_writer_noweb_and_other_family_checker() -> None:
    out = build({"write": WRITE, "noweb": "I don't know", "check": GOOD_CHECK})
    assert (out["stage"], out["drop"]) == ("kept", None)
    assert out["noweb_answer"] == "I don't know"
    calls = [(f, m, s, t) for f, m, _, s, t in out["calls"]]  # type: ignore[typeddict-item]
    assert calls == [
        ("anthropic", "claude-sonnet-5-5", "write", 1500),
        ("openai", NOWEB_MODEL, "noweb", 400),
        ("openai", "gpt-6.1-sol", "check", 1500),
    ]
    assert list(out)[-5:] == ["drop", "write", "noweb_answer", "check", "calls"]


def test_short_page_is_dropped_before_any_call() -> None:
    llm = FakeLLM({})
    out = asyncio.run(build_one(llm, make_candidate(), "too short", {}))
    assert (out["stage"], out["drop"], llm.calls) == ("fetch", "page_too_short", [])


def test_writer_skip_and_error() -> None:
    skipped = build({"write": '{"skip": true}'})
    assert (skipped["stage"], skipped["drop"]) == ("write", "writer_skipped")
    failed = build({"write": "RAISE"})
    assert (failed["stage"], failed["drop"]) == ("write", "error: API down")


def test_check_gates() -> None:
    memorised = json.loads(GOOD_CHECK) | {"noweb_correct": True}
    out = build({"write": WRITE, "noweb": "Dana Example", "check": json.dumps(memorised)})
    assert (out["stage"], out["drop"]) == ("check", "memorised")
    wrong = json.loads(GOOD_CHECK) | {"category": "companies", "smart": 2}
    out = build({"write": WRITE, "noweb": "?", "check": json.dumps(wrong)})
    assert out["drop"] == "wrong_category"
    out = build({"write": WRITE, "noweb": "?", "check": "RAISE"})
    assert (out["stage"], out["drop"]) == ("check", "error: API down")


@pytest.mark.parametrize(
    ("settled", "buried", "drop"), [(True, True, None), (False, True, "not_settled"), (True, False, "not_buried")]
)
def test_a_deep_question_needs_its_whole_answer_in_the_body(settled: bool, buried: bool, drop: str | None) -> None:
    check = json.dumps(json.loads(GOOD_CHECK) | {"settled": settled, "buried": buried})
    cand = make_candidate(recipe="full_text", effort_design=True)
    out = build({"write": WRITE, "noweb": "?", "check": check}, cand)
    assert out["drop"] == drop
    written, _, checked = (call[2] for call in out["calls"])  # type: ignore[typeddict-item]
    assert "Deep-document design" in written and "- settled:" in checked


def test_other_questions_are_not_asked_whether_the_page_settles_them() -> None:
    out = build({"write": WRITE, "noweb": "?", "check": GOOD_CHECK})
    assert out["drop"] is None
    assert "settled" not in out["calls"][2][2]  # type: ignore[typeddict-item]


def test_style_exemplars_and_recipe_reach_the_writer() -> None:
    cand = make_candidate(
        style_source="freshqa", method="benchmark_style", effort_design=True, recipe="longtail", writer_family="openai"
    )
    examples = {"freshqa": [("e1", "Who is the current example?"), ("e2", "Which example is newest?")]}
    out = build({"write": WRITE, "noweb": "?", "check": GOOD_CHECK}, cand, examples)
    assert sorted(out["style_exemplar_ids"]) == ["e1", "e2"]
    prompt = out["calls"][0][2]  # type: ignore[typeddict-item]
    assert "FreshQA:" in prompt and "- Who is the current example?" in prompt
    assert "less-indexed source" in prompt
    assert out["calls"][2][:2] == ("anthropic", "claude-sonnet-5-5")  # type: ignore[typeddict-item]


def test_a_federal_register_document_an_earlier_run_used_on_the_other_host_is_left_out(tmp_path: Path) -> None:
    (tmp_path / "kept.jsonl").write_text(
        json.dumps({"source_url": "https://www.federalregister.gov/documents/2026/12/07/2026-12345/an-invented-rule"})
        + "\n"
    )
    events = [
        event("gov/legal", "fr", "Used", "https://www.govinfo.gov/content/pkg/FR-2026-12-07/html/2026-12345.htm", None),
        event("gov/legal", "fr", "New", "https://www.govinfo.gov/content/pkg/FR-2026-12-08/html/2026-54321.htm", None),
    ]
    left = usable_events(events, Options(mode="smoke", out=tmp_path, exclude_runs=[tmp_path]))
    assert [e["title"] for e in left] == ["New"]


def test_an_event_is_left_out_when_any_page_it_joins_was_used(tmp_path: Path) -> None:
    earlier = {"source_url": "https://u/a", "linked_urls": ["https://u/b"]}
    (tmp_path / "kept.jsonl").write_text(json.dumps(earlier) + "\n")
    again, new = make_event(url="https://u/c", title="Again"), make_event(url="https://u/d", title="New")
    again["linked_urls"], new["linked_urls"] = ["https://u/b"], ["https://u/e"]
    left = usable_events([again, new], Options(mode="search_deep", out=tmp_path, exclude_runs=[tmp_path]))
    assert [e["title"] for e in left] == ["New"]
