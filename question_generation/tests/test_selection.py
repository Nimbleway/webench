"""Normalising, trigrams, jaccard, dedupe, quotas, the kept record and V1 inputs."""

import json
from pathlib import Path

import pytest
from conftest import make_candidate

from question_generation import selection
from question_generation.modes import CATEGORIES, MODES
from question_generation.records import Candidate


def passing(cid: str, query: str, smart: int = 4, **kw: object) -> Candidate:
    """A candidate that passed every check."""
    c = make_candidate(cid=cid, **kw)
    c["stage"], c["drop"] = "kept", None
    c["write"] = {"query": query, "freshness": "fresh", "difficulty": "hard"}
    c["check"] = {"smart": smart, "noweb_correct": False}
    return c


def test_norm() -> None:
    assert selection.norm("  Who's the CEO, now?! ") == "who s the ceo now"


def test_trigrams() -> None:
    assert selection.trigrams("a b c d") == {("a", "b", "c"), ("b", "c", "d")}
    assert selection.trigrams("Hi there") == {("hi", "there")}
    assert selection.trigrams("") == {()}


def test_jaccard() -> None:
    a, b = selection.trigrams("a b c d"), selection.trigrams("b c d e")
    assert selection.jaccard(a, b) == pytest.approx(1 / 3)
    assert selection.jaccard(a, set()) == 0.0


def test_duplicate_of() -> None:
    tri = selection.trigrams("who leads finance at example corp")
    same = selection.trigrams("Who leads finance at Example Corp?")
    assert selection.duplicate_of(tri, [same], []) == "near_duplicate"
    assert selection.duplicate_of(tri, [], [same]) == "v1_benchmark_overlap"
    assert selection.duplicate_of(tri, [selection.trigrams("something else entirely here")], []) is None


@pytest.mark.parametrize(
    ("mode", "cells", "total"),
    [
        ("smoke", 30, 30),
        ("pilot", 30, 341),
        ("round1", 20, 40),
        ("round2", 30, 120),
        ("round3", 30, 180),
        ("research_e2e", 10, 600),
        ("search_e2e", 7, 420),
        ("research_v21", 7, 56),
        ("research_v22", 7, 56),
        ("search_v21", 7, 56),
        ("search_deep", 2, 16),
        ("research_deep", 1, 8),
    ],
)
def test_targets(mode: str, cells: int, total: int) -> None:
    tgt = selection.TARGETS[mode]()
    assert (len(tgt), sum(tgt.values())) == (cells, total)
    assert {c for _, c in tgt} <= set(CATEGORIES)


def test_every_mode_has_targets() -> None:
    assert set(selection.TARGETS) == set(MODES)


def test_select_dedupes_then_fills_quota_best_first() -> None:
    done = [
        passing("search:people:0", "who leads finance at example corp now", smart=3),
        passing("search:people:1", "who leads finance at example corp today", smart=5),
        passing("search:people:2", "what did example corp report for revenue", smart=4),
        passing("search:people:3", "which city hosts the example summit", smart=4),
        passing("search:people:4", "when was the example bridge opened", smart=2),
    ]
    done[4]["stage"], done[4]["drop"] = "check", "not_smart"
    v1 = [selection.trigrams("which city hosts the example summit")]
    kept = selection.select(done, {("search", "people"): 1}, v1)
    assert [r["query"] for r in kept] == ["who leads finance at example corp today"]
    assert [(c["stage"], c["drop"]) for c in done] == [
        ("dedupe", "near_duplicate"),
        ("kept", None),
        ("over_quota", "over_quota"),
        ("dedupe", "v1_benchmark_overlap"),
        ("check", "not_smart"),
    ]


def test_fill_order_round_robins_recipes() -> None:
    a = passing("a", "q a", smart=5, recipe="effort")
    b = passing("b", "q b", smart=4, recipe="effort")
    c = passing("c", "q c", smart=3, recipe="longtail")
    assert [x["cid"] for x in selection.fill_order([a, b, c])] == ["a", "c", "b"]


def test_row_id_matches_the_source_script() -> None:
    rec = selection.row(passing("search:people:0", "who leads finance at example corp now"))
    assert rec["id"] == "v2:search:b728c73699f1"  # what the original script gave this candidate
    assert (rec["split"], rec["writer_model"]) == ("pilot", "claude-sonnet-5-5")


def test_a_kept_question_says_who_checked_what_and_when() -> None:
    """`webench questions ready` reads this very file, so what one writes the other can't misread unseen."""
    sample = Path(__file__).parents[2] / "tests/data/generated_question.jsonl"
    kept = selection.row(passing("search:people:0", "who leads finance at example corp now"))
    assert json.dumps(kept) + "\n" == sample.read_text()
    assert (kept["writer_model"], kept["checked_by"]) == ("claude-sonnet-5-5", "gpt-6.1-sol")


def test_a_joined_question_lists_the_other_pages_it_needs() -> None:
    c = passing("search:gov/legal:0", "final duty rates invented widgets freedonia sylvania")
    assert "linked_urls" not in selection.row(c)
    c["event"]["linked_urls"] = ["https://example.com/b"]
    assert selection.row(c)["linked_urls"] == ["https://example.com/b"]


def test_v1_inputs(tmp_path: Path) -> None:
    rows = [
        {"id": "t1", "vertical": "search", "source": "freshqa", "query": "Who is the current example?"},
        {"id": "t2", "vertical": "research", "source": "widesearch", "query": "List every example."},
        {"id": "t3", "vertical": "search", "source": "other", "query": "Not a style source."},
    ]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "test.jsonl").write_text("")
    (tmp_path / "extra.jsonl").write_text(json.dumps({"id": "x", "query": "extra query here"}) + "\n")
    assert selection.exemplars(tmp_path) == {
        "freshqa": [("t1", "Who is the current example?")],
        "widesearch": [("t2", "List every example.")],
    }
    assert len(selection.v1_queries(tmp_path)) == 4
